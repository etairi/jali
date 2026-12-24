//! The linear constraints of a round as tables over $`\hat w`$, and their multilinear
//! extensions.
//!
//! A [`Gadget`] states $`\sum_xa(x)\hat w_x=t`$ for a table $`a`$ that is a sum of [`Term`]s.
//! A term lives on one component of the layout: at the component's index
//! $`u=p\,\ell+e`$ (plane $`p`$ of `plane_len` $`=\ell`$ elements, element $`e`$) its value is
//! $`\mathit{coef}\cdot2^{bp}\cdot\mathit{factor}(e)`$, which is how a recomposed digit vector
//! meets a structured vector. The prover expands every term into one dense table
//! ([`table`]); the verifier evaluates the multilinear extension of the same terms at the
//! sumcheck's point ([`evaluate`]) in time polylogarithmic in $`|\hat w|`$ apart from the dense
//! factors, which are short.
//!
//! Indices are little-endian in the sumcheck's variables: variable $`k`$ is bit $`k`$ of the
//! index into $`\hat w`$, and a block of length $`2^l`$ at an aligned start fixes the bits from
//! $`l`$ on.
use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
    sync::Arc,
};

use super::{
    commit::{Keys, ProverKeys},
    field::{F2, embedded, mul_embedded},
    layout::{Layout, Part},
    ring::{D, add, add_assign, mul_slots, pow, scale_assign, sub, sub_assign},
};

/// A ring element in slots.
pub(crate) type R = [u64; D];

/// The ring element 1.
pub(crate) fn one() -> R {
    embedded(F2::ONE)
}

/// $`a b`$.
pub(crate) fn rmul(a: &R, b: &R) -> R {
    let mut out = [0u64; D];
    mul_slots(a, b, &mut out);
    out
}

/// $`a+b`$.
pub(crate) fn radd(a: &R, b: &R) -> R {
    let mut out = *a;
    add_assign(&mut out, b);
    out
}

/// $`a-b`$.
pub(crate) fn rsub(a: &R, b: &R) -> R {
    let mut out = *a;
    sub_assign(&mut out, b);
    out
}

/// $`1-a`$.
pub(crate) fn one_minus(a: &R) -> R {
    rsub(&one(), a)
}

/// $`af`$ for $`f\in\mathbb F`$.
pub(crate) fn rmul_f(a: &R, f: F2) -> R {
    let mut out = [0u64; D];
    mul_embedded(a, f, &mut out);
    out
}

/// $`(1-a)(1-r)+ar`$, the factor of a tensor layer $`a`$ at the variable $`r\in\mathbb F`$.
pub(crate) fn eq_layer(a: &R, r: F2) -> R {
    // (1 - a) + r (2a - 1), with 1 the element whose slots are all 1: words 0..64 of 1 are 1,
    // words 64..128 are 0.
    let h = D / 2;
    let mut t = [0u64; D];
    for (j, (x, &y)) in t.iter_mut().zip(a).enumerate() {
        *x = sub(add(y, y), u64::from(j < h));
    }
    let mut out = [0u64; D];
    mul_embedded(&t, r, &mut out);
    for (j, (x, &y)) in out.iter_mut().zip(a).enumerate() {
        *x = add(*x, sub(u64::from(j < h), y));
    }
    out
}

/// $`\prod_k(b_k?r_k:1-r_k)`$ for the bits $`b_k`$ of `x`, over $`\mathbb F`$.
pub(crate) fn eq_bits(x: usize, r: &[F2]) -> F2 {
    r.iter().enumerate().fold(F2::ONE, |acc, (k, &rk)| {
        acc * if (x >> k) & 1 == 1 {
            rk
        } else {
            rk.one_minus()
        }
    })
}

/// A structured vector over $`[0,2^m)`$.
#[derive(Clone, Debug)]
pub(crate) enum Factor {
    /// Row `row` of the commitment key for length $`2^m`$.
    Key { m: usize, row: usize },
    /// $`\bigotimes_t(1-a_t,a_t)`$, the first layer indexing the most significant bit.
    Tensor(Arc<Vec<R>>),
    /// $`\bigotimes_t(1-a_t,a_t)`$ for $`a_t\in\mathbb F`$.
    TensorF(Arc<Vec<F2>>),
    /// Explicit values.
    Dense(Arc<Vec<R>>),
    /// Explicit values in $`\mathbb F`$.
    DenseF(Arc<Vec<F2>>),
    /// $`e\mapsto\mathit{hi}(e\gg l)\cdot\mathit{lo}(e\bmod2^l)`$ for `lo_bits` $`=l`$.
    Kron {
        hi: Box<Factor>,
        lo: Box<Factor>,
        lo_bits: u32,
    },
    /// 1 at `index`, 0 elsewhere.
    OneHot(usize),
    /// $`e\mapsto\mathit{inner}(\mathit{offset}+e)`$.
    Shift { inner: Box<Factor>, offset: usize },
}

/// Multilinear extensions of the leaf factors already evaluated, by (factor, start, offset of the
/// variables in the point, number of variables); for tensors also the products over their low
/// layers, under the start `usize::MAX`.
#[derive(Default)]
pub(crate) struct Memo(HashMap<(usize, usize, usize, usize), R, BuildHasherDefault<Mix>>);

/// A multiplicative hash of the memo's keys, which are addresses and small integers chosen by
/// the verifier's own code.
#[derive(Default)]
pub(crate) struct Mix(u64);

impl Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

impl Factor {
    /// An identity of a leaf factor's data for [`Memo`]: its address, or its key row.
    fn id(&self) -> Option<usize> {
        match self {
            Factor::Key { m, row } => Some(usize::MAX - ((m << 16) | row)),
            Factor::Tensor(v) => Some(Arc::as_ptr(v) as usize),
            Factor::TensorF(v) => Some(Arc::as_ptr(v) as usize),
            Factor::Dense(v) => Some(Arc::as_ptr(v) as usize),
            Factor::DenseF(v) => Some(Arc::as_ptr(v) as usize),
            _ => None,
        }
    }

    /// The value at `e`.
    pub(crate) fn value(&self, keys: &Keys, e: usize) -> R {
        match self {
            Factor::Key { m, row } => tensor_value(keys.layers(*row, *m), *m, e),
            Factor::Tensor(layers) => tensor_value(layers.iter().map(|a| &a[..]), layers.len(), e),
            Factor::TensorF(layers) => {
                let m = layers.len();
                let v = layers.iter().enumerate().fold(F2::ONE, |acc, (t, &a)| {
                    acc * if (e >> (m - 1 - t)) & 1 == 1 {
                        a
                    } else {
                        a.one_minus()
                    }
                });
                embedded(v)
            }
            Factor::Dense(v) => v[e],
            Factor::DenseF(v) => embedded(v[e]),
            Factor::Kron { hi, lo, lo_bits } => {
                let mask = (1usize << lo_bits) - 1;
                rmul(&hi.value(keys, e >> lo_bits), &lo.value(keys, e & mask))
            }
            Factor::OneHot(i) => {
                if e == *i {
                    one()
                } else {
                    [0u64; D]
                }
            }
            Factor::Shift { inner, offset } => inner.value(keys, offset + e),
        }
    }

    /// The values at `e0..e0 + len` (the prover's expansion).
    pub(crate) fn values(&self, pk: &ProverKeys, e0: usize, len: usize) -> Vec<R> {
        match self {
            Factor::Key { m, row } => pk.row(1 << m, *row)[e0 * D..(e0 + len) * D]
                .as_chunks::<D>()
                .0
                .to_vec(),
            Factor::Tensor(layers) => {
                let m = layers.len();
                let l = len.trailing_zeros() as usize;
                debug_assert!(len.is_power_of_two() && e0.is_multiple_of(len));
                // The high layers are fixed by e0, the low ones expand.
                let mut scale = one();
                for (t, a) in layers.iter().enumerate().take(m - l) {
                    let f = if (e0 >> (m - 1 - t)) & 1 == 1 {
                        *a
                    } else {
                        one_minus(a)
                    };
                    scale = rmul(&scale, &f);
                }
                let mut v = vec![scale];
                for a in &layers[m - l..] {
                    let om = one_minus(a);
                    v = v.iter().flat_map(|x| [rmul(x, &om), rmul(x, a)]).collect();
                }
                v
            }
            Factor::TensorF(layers) => {
                let m = layers.len();
                let l = len.trailing_zeros() as usize;
                let mut scale = F2::ONE;
                for (t, &a) in layers.iter().enumerate().take(m - l) {
                    scale *= if (e0 >> (m - 1 - t)) & 1 == 1 {
                        a
                    } else {
                        a.one_minus()
                    };
                }
                let mut v = vec![scale];
                for &a in &layers[m - l..] {
                    let om = a.one_minus();
                    v = v.iter().flat_map(|&x| [x * om, x * a]).collect();
                }
                v.into_iter().map(embedded).collect()
            }
            Factor::Dense(v) => v[e0..e0 + len].to_vec(),
            Factor::DenseF(v) => v[e0..e0 + len].iter().map(|&f| embedded(f)).collect(),
            Factor::Kron { hi, lo, lo_bits } => {
                let lb = 1usize << lo_bits;
                let mut out = Vec::with_capacity(len);
                if len >= lb {
                    let hv = hi.values(pk, e0 >> lo_bits, len >> lo_bits);
                    let lv = lo.values(pk, 0, lb);
                    for h in &hv {
                        for l in &lv {
                            out.push(rmul(h, l));
                        }
                    }
                } else {
                    let h = hi.values(pk, e0 >> lo_bits, 1)[0];
                    for l in lo.values(pk, e0 & (lb - 1), len) {
                        out.push(rmul(&h, &l));
                    }
                }
                out
            }
            Factor::OneHot(i) => (e0..e0 + len)
                .map(|e| if e == *i { one() } else { [0u64; D] })
                .collect(),
            Factor::Shift { inner, offset } => inner.values(pk, offset + e0, len),
        }
    }

    /// $`\sum_{u<2^l}\mathit{factor}(e_0+u)\,\mathrm{eq}(u,r)`$ for `r` of length $`l`$, `e0`
    /// a multiple of $`2^l`$ (the verifier's evaluation).
    /// `r` are the variables `off..off + r.len()` of the point.
    pub(crate) fn slice_mle(
        &self,
        keys: &Keys,
        e0: usize,
        r: &[F2],
        off: usize,
        memo: &mut Memo,
    ) -> R {
        let l = r.len();
        let id = self.id();
        if let Some(id) = id
            && let Some(v) = memo.0.get(&(id, e0, off, l))
        {
            return *v;
        }
        let v = self.slice_mle_uncached(keys, e0, r, off, memo);
        if let Some(id) = id {
            memo.0.insert((id, e0, off, l), v);
        }
        v
    }

    fn slice_mle_uncached(
        &self,
        keys: &Keys,
        e0: usize,
        r: &[F2],
        off: usize,
        memo: &mut Memo,
    ) -> R {
        let l = r.len();
        match self {
            Factor::Key { m, row } => {
                let layers: Vec<&[u64]> = keys.layers(*row, *m).collect();
                // The last layers of a key row do not depend on its length, so their products
                // are shared by every length (`m` = 63 marks them, no key is that long).
                let low = usize::MAX - ((63 << 16) | row);
                tensor_slice_mle(&layers, e0, r, (low, off), memo)
            }
            Factor::Tensor(layers) => {
                let layers: Vec<&[u64]> = layers.iter().map(|a| &a[..]).collect();
                tensor_slice_mle(&layers, e0, r, (self.id().expect("leaf"), off), memo)
            }
            Factor::TensorF(layers) => {
                let m = layers.len();
                let mut v = F2::ONE;
                for (t, &a) in layers.iter().enumerate() {
                    let bit = m - 1 - t;
                    v *= if bit >= l {
                        if (e0 >> bit) & 1 == 1 {
                            a
                        } else {
                            a.one_minus()
                        }
                    } else {
                        // (1 - a)(1 - r) + a r
                        a.one_minus() * r[bit].one_minus() + a * r[bit]
                    };
                }
                embedded(v)
            }
            Factor::Dense(v) => {
                // Folded in place, one variable at a time (the sumcheck's fold).
                let mut t: Vec<u64> = v[e0..e0 + (1 << l)].concat();
                let mut len = 1usize << l;
                for &rk in r {
                    len /= 2;
                    super::sumcheck::fold_in_place(&mut t, len, rk);
                }
                t[..D].try_into().expect("D words")
            }
            Factor::DenseF(v) => {
                let mut t: Vec<F2> = v[e0..e0 + (1 << l)].to_vec();
                let mut len = t.len();
                for &rk in r {
                    len /= 2;
                    for i in 0..len {
                        t[i] = t[2 * i] + rk * (t[2 * i + 1] - t[2 * i]);
                    }
                }
                embedded(t[0])
            }
            Factor::Kron { hi, lo, lo_bits } => {
                let lb = *lo_bits as usize;
                if l >= lb {
                    let h = hi.slice_mle(keys, e0 >> lb, &r[lb..], off + lb, memo);
                    let lo_v = lo.slice_mle(keys, 0, &r[..lb], off, memo);
                    rmul(&h, &lo_v)
                } else {
                    let h = hi.value(keys, e0 >> lb);
                    rmul(&h, &lo.slice_mle(keys, e0 & ((1 << lb) - 1), r, off, memo))
                }
            }
            Factor::OneHot(i) => {
                if *i >= e0 && *i < e0 + (1 << l) {
                    embedded(eq_bits(i - e0, r))
                } else {
                    [0u64; D]
                }
            }
            Factor::Shift { inner, offset } => inner.slice_mle(keys, offset + e0, r, off, memo),
        }
    }
}

fn tensor_value<'a>(layers: impl Iterator<Item = &'a [u64]>, m: usize, e: usize) -> R {
    let mut v = one();
    for (t, a) in layers.enumerate() {
        let a: &R = a.try_into().expect("D words");
        let f = if (e >> (m - 1 - t)) & 1 == 1 {
            *a
        } else {
            one_minus(a)
        };
        v = rmul(&v, &f);
    }
    v
}

/// The slice's high layers are fixed by `e0`, the low ones meet the point. The product over the
/// last `l` layers depends only on them and on the variables, memoized under the start
/// `usize::MAX` by `low` (the layers' identity) and computed from the product over `l - 1`.
fn tensor_slice_mle(
    layers: &[&[u64]],
    e0: usize,
    r: &[F2],
    (low, off): (usize, usize),
    memo: &mut Memo,
) -> R {
    let m = layers.len();
    let l = r.len();
    let mut v = low_product(layers, r, low, off, memo);
    for (t, a) in layers.iter().enumerate().take(m - l) {
        let a: &R = (*a).try_into().expect("D words");
        let bit = m - 1 - t;
        let f = if (e0 >> bit) & 1 == 1 {
            *a
        } else {
            one_minus(a)
        };
        v = rmul(&v, &f);
    }
    v
}

/// $`\prod_{t<l}\mathrm{eq}(a_{m-1-t},r_t)`$ over the last `l = r.len()` layers.
fn low_product(layers: &[&[u64]], r: &[F2], low: usize, off: usize, memo: &mut Memo) -> R {
    let (m, l) = (layers.len(), r.len());
    if l == 0 {
        return one();
    }
    if let Some(v) = memo.0.get(&(low, usize::MAX, off, l)) {
        return *v;
    }
    let prev = low_product(layers, &r[..l - 1], low, off, memo);
    let a: &R = layers[m - l].try_into().expect("D words");
    let v = rmul(&prev, &eq_layer(a, r[l - 1]));
    memo.0.insert((low, usize::MAX, off, l), v);
    v
}

/// A term of a gadget: on component `part`, index $`u=p\,\ell+e`$ has the value
/// $`\mathit{coef}\cdot2^{bp}\cdot\mathit{factor}(e)`$, $`\ell`$ = `plane_len` a power of two.
#[derive(Clone, Debug)]
pub(crate) struct Term {
    pub(crate) part: Part,
    pub(crate) plane_len: usize,
    pub(crate) base_log: u32,
    pub(crate) coef: R,
    pub(crate) factor: Factor,
}

/// A linear constraint $`\sum_xa(x)\hat w_x=\mathit{claim}`$, $`a`$ the sum of `terms`.
#[derive(Clone, Debug)]
pub(crate) struct Gadget {
    pub(crate) terms: Vec<Term>,
    pub(crate) claim: R,
}

/// $`2^{bp}\bmod q`$.
fn weight(base_log: u32, p: usize) -> u64 {
    pow(2, u64::from(base_log) * p as u64)
}

/// Terms with the same component, planes and weights, and their weighted factors.
type Group<'a> = (Part, usize, u32, Vec<(R, &'a Factor)>);

/// The prover's table $`\sum_g\gamma_ga_g`$, of length $`2^n`$, in slots.
pub(crate) fn table(
    gadgets: &[Gadget],
    gammas: &[R],
    layout: &Layout,
    pk: &ProverKeys,
) -> Vec<u64> {
    let mut a = vec![0u64; layout.len() * D];
    // Terms with the same component, planes and weights share their factor sum.
    let mut groups: Vec<Group<'_>> = Vec::new();
    for (g, gamma) in gadgets.iter().zip(gammas) {
        for t in &g.terms {
            let c = rmul(gamma, &t.coef);
            match groups
                .iter_mut()
                .find(|(p, l, b, _)| *p == t.part && *l == t.plane_len && *b == t.base_log)
            {
                Some(e) => e.3.push((c, &t.factor)),
                None => groups.push((t.part, t.plane_len, t.base_log, vec![(c, &t.factor)])),
            }
        }
    }
    for (part, pl, b, list) in groups {
        let placed = layout.part(part);
        let size = placed.size;
        // The factor sum over the elements that the component uses.
        let elems = pl.min(size.next_power_of_two());
        let mut sum = vec![[0u64; D]; elems];
        for (c, f) in &list {
            for (s, v) in sum.iter_mut().zip(f.values(pk, 0, elems)) {
                let p = rmul(c, &v);
                add_assign(s, &p);
            }
        }
        for blk in &placed.blocks {
            for u in blk.local..blk.local + blk.len {
                let (p, e) = (u / pl, u % pl);
                let mut v = sum[e];
                if p > 0 {
                    scale_assign(&mut v, weight(b, p));
                }
                let x = blk.start + (u - blk.local);
                add_assign(&mut a[x * D..(x + 1) * D], &v);
            }
        }
    }
    a
}

/// $`\sum_g\gamma_g\,\widetilde{a_g}(r)`$ at the point `r` (variable $`k`$ = bit $`k`$).
pub(crate) fn evaluate(
    gadgets: &[Gadget],
    gammas: &[R],
    layout: &Layout,
    keys: &Keys,
    r: &[F2],
) -> R {
    let n = layout.n as usize;
    debug_assert_eq!(r.len(), n);
    let mut memo = Memo::default();
    let mut total = [0u64; D];
    for (g, gamma) in gadgets.iter().zip(gammas) {
        let mut gv = [0u64; D];
        for t in &g.terms {
            let placed = layout.part(t.part);
            let pl = t.plane_len;
            let lpl = pl.trailing_zeros() as usize;
            let mut tv = [0u64; D];
            for blk in &placed.blocks {
                let l = blk.len.trailing_zeros() as usize;
                // eq of the block's prefix bits.
                let sel = r[l..n].iter().enumerate().fold(F2::ONE, |acc, (k, &rk)| {
                    acc * if (blk.start >> (l + k)) & 1 == 1 {
                        rk
                    } else {
                        rk.one_minus()
                    }
                });
                let inner = if blk.len >= pl {
                    // Whole planes p0.. with element factor over the low bits.
                    let p0 = blk.local / pl;
                    let planes = blk.len / pl;
                    let mut w = F2::ZERO;
                    for pr in 0..planes {
                        w += F2::from_base(weight(t.base_log, p0 + pr)) * eq_bits(pr, &r[lpl..l]);
                    }
                    let f = t.factor.slice_mle(keys, 0, &r[..lpl], 0, &mut memo);
                    rmul_f(&f, w)
                } else {
                    let p = blk.local / pl;
                    let e0 = blk.local % pl;
                    let mut f = t.factor.slice_mle(keys, e0, &r[..l], 0, &mut memo);
                    scale_assign(&mut f, weight(t.base_log, p));
                    f
                };
                let mut v = rmul_f(&inner, sel);
                let c = t.coef;
                v = rmul(&v, &c);
                add_assign(&mut tv, &v);
            }
            add_assign(&mut gv, &tv);
        }
        let p = rmul(&gv, gamma);
        add_assign(&mut total, &p);
    }
    total
}

/// $`\sum_g\gamma_g\,\mathit{claim}_g`$.
pub(crate) fn claims(gadgets: &[Gadget], gammas: &[R]) -> R {
    let mut out = [0u64; D];
    for (g, gamma) in gadgets.iter().zip(gammas) {
        let p = rmul(&g.claim, gamma);
        add_assign(&mut out, &p);
    }
    out
}

/// $`-a`$.
pub(crate) fn rneg(a: &R) -> R {
    let mut out = [0u64; D];
    for (o, &x) in out.iter_mut().zip(a) {
        *o = sub(0, x);
    }
    out
}

/// The scalar $`s\in\mathbb Z_q`$ as a ring element.
pub(crate) fn rconst(s: u64) -> R {
    embedded(F2::from_base(s))
}

#[cfg(test)]
mod tests {
    use super::super::{
        commit::Keys,
        layout::{Block, Placed, TreeId},
        ring::tests::TestRng,
    };
    use super::*;

    fn random_r(rng: &mut TestRng) -> R {
        let mut v = [0u64; D];
        for x in v.iter_mut() {
            *x = rng.residue();
        }
        v
    }

    fn random_f(rng: &mut TestRng) -> F2 {
        F2::new(rng.residue(), rng.residue())
    }

    /// The MLE of a dense table at `r`, by folding.
    fn dense_mle(t: &[u64], r: &[F2]) -> R {
        let mut v: Vec<R> = t.as_chunks::<D>().0.to_vec();
        for &rk in r {
            v = v
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| radd(&p[0], &rmul_f(&rsub(&p[1], &p[0]), rk)))
                .collect();
        }
        v[0]
    }

    #[test]
    fn verifier_evaluation_matches_the_prover_table() {
        let mut rng = TestRng(40);
        let keys = Keys::new(&[4u8; 32]).unwrap();
        let mut pk = ProverKeys::new(keys.clone());
        // A layout by hand: n = 6, a folded component of 2 planes of 8 at 0, a tree row of 22
        // (blocks 16, 4, 2) and a row of 12 (8, 4).
        let folded = Placed {
            part: Part::Folded,
            size: 16,
            blocks: vec![Block {
                local: 0,
                len: 16,
                start: 16,
            }],
        };
        let row = Placed {
            part: Part::Tree {
                tree: TreeId::Commitment,
                level: 1,
                row: 0,
            },
            size: 22,
            blocks: vec![
                Block {
                    local: 0,
                    len: 16,
                    start: 32,
                },
                Block {
                    local: 16,
                    len: 4,
                    start: 4,
                },
                Block {
                    local: 20,
                    len: 2,
                    start: 2,
                },
            ],
        };
        let row2 = Placed {
            part: Part::Tree {
                tree: TreeId::Opening,
                level: 0,
                row: 0,
            },
            size: 12,
            blocks: vec![
                Block {
                    local: 0,
                    len: 8,
                    start: 48,
                },
                Block {
                    local: 8,
                    len: 4,
                    start: 8,
                },
            ],
        };
        let layout = Layout {
            n: 6,
            total: 50,
            top: 64,
            parts: vec![folded, row, row2],
        };
        pk.prepare(8, 2);
        pk.prepare(32, 1);
        let dense: Vec<R> = (0..8).map(|_| random_r(&mut rng)).collect();
        let densef: Vec<F2> = (0..4).map(|_| random_f(&mut rng)).collect();
        let tensor: Vec<R> = (0..3).map(|_| random_r(&mut rng)).collect();
        let gadgets = vec![
            Gadget {
                terms: vec![
                    Term {
                        part: Part::Folded,
                        plane_len: 8,
                        base_log: 7,
                        coef: random_r(&mut rng),
                        factor: Factor::Key { m: 3, row: 1 },
                    },
                    Term {
                        part: Part::Tree {
                            tree: TreeId::Opening,
                            level: 0,
                            row: 0,
                        },
                        plane_len: 4,
                        base_log: 5,
                        coef: random_r(&mut rng),
                        factor: Factor::Kron {
                            hi: Box::new(Factor::OneHot(1)),
                            lo: Box::new(Factor::TensorF(Arc::new(vec![
                                random_f(&mut rng),
                                random_f(&mut rng),
                            ]))),
                            lo_bits: 1,
                        },
                    },
                ],
                claim: [0; D],
            },
            Gadget {
                terms: vec![
                    Term {
                        part: Part::Tree {
                            tree: TreeId::Commitment,
                            level: 1,
                            row: 0,
                        },
                        plane_len: 32,
                        base_log: 0,
                        coef: one(),
                        factor: Factor::Shift {
                            inner: Box::new(Factor::Key { m: 5, row: 0 }),
                            offset: 0,
                        },
                    },
                    Term {
                        part: Part::Folded,
                        plane_len: 8,
                        base_log: 3,
                        coef: random_r(&mut rng),
                        factor: Factor::Kron {
                            hi: Box::new(Factor::DenseF(Arc::new(densef[..2].to_vec()))),
                            lo: Box::new(Factor::Dense(Arc::new(dense[..4].to_vec()))),
                            lo_bits: 2,
                        },
                    },
                    Term {
                        part: Part::Tree {
                            tree: TreeId::Opening,
                            level: 0,
                            row: 0,
                        },
                        plane_len: 4,
                        base_log: 2,
                        coef: random_r(&mut rng),
                        factor: Factor::Tensor(Arc::new(tensor[..2].to_vec())),
                    },
                ],
                claim: [0; D],
            },
        ];
        // One dense factor shared by a direct term and by the high part of a product, which
        // evaluates it at other variables of the point (the memo must tell them apart).
        let shared = Arc::new(dense[..2].to_vec());
        let mut gadgets = gadgets;
        gadgets.push(Gadget {
            terms: vec![
                Term {
                    part: Part::Tree {
                        tree: TreeId::Opening,
                        level: 0,
                        row: 0,
                    },
                    plane_len: 2,
                    base_log: 1,
                    coef: one(),
                    factor: Factor::Dense(shared.clone()),
                },
                Term {
                    part: Part::Folded,
                    plane_len: 8,
                    base_log: 0,
                    coef: one(),
                    factor: Factor::Kron {
                        hi: Box::new(Factor::Dense(shared.clone())),
                        lo: Box::new(Factor::Tensor(Arc::new(tensor[..2].to_vec()))),
                        lo_bits: 2,
                    },
                },
            ],
            claim: [0; D],
        });
        let gammas = vec![random_r(&mut rng), random_r(&mut rng), random_r(&mut rng)];
        let t = table(&gadgets, &gammas, &layout, &pk);
        for _ in 0..3 {
            let r: Vec<F2> = (0..6).map(|_| random_f(&mut rng)).collect();
            assert_eq!(
                evaluate(&gadgets, &gammas, &layout, &keys, &r),
                dense_mle(&t, &r)
            );
        }
    }
}
