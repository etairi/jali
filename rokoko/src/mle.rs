//! Multilinear extensions over $`\mathbb F`$ and the sumchecks of the constraint-system front
//! end ([`super::ccs_proof`]).
//!
//! A table $`t`$ of $`2^k`$ elements is indexed by bits, bit 0 least significant, and a point
//! $`r\in\mathbb F^k`$ gives coordinate $`r_b`$ to bit $`b`$:
//! $`\widetilde t(r)=\sum_i\mathrm{eq}(r,i)\,t_i`$ with
//! $`\mathrm{eq}(r,i)=\prod_b\bigl(r_b\text{ if bit }b\text{ of }i\text{ is set, else }1-r_b\bigr)`$.
//! A sumcheck binds the most significant bit first, so that a fold keeps the first half of a
//! table: $`t_i\leftarrow t_i+r(t_{i+h}-t_i)`$ for $`i<h`$. A round polynomial $`g`$ of degree
//! $`d`$ is sent as $`g(0),g(2),\dots,g(d)`$: the verifier knows $`g(0)+g(1)`$.
use super::field::F2;
use super::ring::{inv, lift_any, mul};

/// The table of $`\mathrm{eq}(r,i)`$ for $`i<2^{|r|}`$.
pub(crate) fn eq_table(r: &[F2]) -> Vec<F2> {
    let mut t = Vec::with_capacity(1 << r.len());
    t.push(F2::ONE);
    for &rb in r {
        let n = t.len();
        t.resize(2 * n, F2::ZERO);
        for i in 0..n {
            let hi = t[i] * rb;
            t[i + n] = hi;
            t[i] -= hi;
        }
    }
    t
}

/// $`\mathrm{eq}(a,b)=\prod_k\bigl(a_kb_k+(1-a_k)(1-b_k)\bigr)`$.
pub(crate) fn eq_eval(a: &[F2], b: &[F2]) -> F2 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(F2::ONE, |acc, (&x, &y)| {
        acc * (x * y + x.one_minus() * y.one_minus())
    })
}

/// $`\mathrm{eq}(r,i)`$ from two tables of half the bits each, so that a point of $`k`$
/// coordinates takes about $`2^{k/2+1}`$ elements.
pub(crate) struct SplitEq {
    lo: Vec<F2>,
    hi: Vec<F2>,
    bits: u32,
}

impl SplitEq {
    pub(crate) fn new(r: &[F2]) -> Self {
        let s = r.len() / 2;
        Self {
            lo: eq_table(&r[..s]),
            hi: eq_table(&r[s..]),
            bits: s as u32,
        }
    }

    /// $`\mathrm{eq}(r,i)`$ for $`i<2^{|r|}`$.
    #[inline(always)]
    pub(crate) fn get(&self, i: usize) -> F2 {
        self.lo[i & ((1 << self.bits) - 1)] * self.hi[i >> self.bits]
    }
}

/// Bind the most significant bit of `t` to `r`.
pub(crate) fn fold(t: &mut Vec<F2>, r: F2) {
    let h = t.len() / 2;
    let (lo, hi) = t.split_at_mut(h);
    for (a, &b) in lo.iter_mut().zip(hi.iter()) {
        *a += r * (b - *a);
    }
    t.truncate(h);
}

/// $`\widetilde t(r)`$.
#[cfg(test)]
pub(crate) fn evaluate(t: &[F2], r: &[F2]) -> F2 {
    debug_assert_eq!(t.len(), 1 << r.len());
    eq_table(r)
        .iter()
        .zip(t)
        .fold(F2::ZERO, |s, (&e, &x)| s + e * x)
}

/// The value at `x` of the polynomial of degree below `values.len()` that takes `values[k]` at
/// $`k`$, by Lagrange's formula.
pub(crate) fn interpolate(values: &[F2], x: F2) -> F2 {
    let n = values.len();
    let mut sum = F2::ZERO;
    for (k, &v) in values.iter().enumerate() {
        let mut num = F2::ONE;
        let mut den = 1u64;
        for l in 0..n {
            if l != k {
                num *= x - F2::from_base(l as u64);
                den = mul(den, lift_any(k as i64 - l as i64));
            }
        }
        sum += v * num.mul_base(inv(den));
    }
    sum
}

/// The claim after a round: the round polynomial, from `claim` and the values `sent` at
/// $`0,2,\dots,d`$, at the challenge `r`.
pub(crate) fn next_claim(claim: F2, sent: &[F2], r: F2) -> F2 {
    let mut values = Vec::with_capacity(sent.len() + 1);
    values.push(sent[0]);
    values.push(claim - sent[0]);
    values.extend_from_slice(&sent[1..]);
    interpolate(&values, r)
}

/// The tables of [`ProductSum`]: residues until the first fold, which halves them into field
/// elements of the same total size.
pub(crate) enum Tables {
    Residues(Vec<Vec<u64>>),
    Fields(Vec<Vec<F2>>),
}

impl Tables {
    fn len(&self) -> usize {
        match self {
            Self::Residues(v) => v.first().map_or(0, Vec::len),
            Self::Fields(v) => v.first().map_or(0, Vec::len),
        }
    }

    fn count(&self) -> usize {
        match self {
            Self::Residues(v) => v.len(),
            Self::Fields(v) => v.len(),
        }
    }

    #[inline(always)]
    fn get(&self, j: usize, i: usize) -> F2 {
        match self {
            Self::Residues(v) => F2::from_base(v[j][i]),
            Self::Fields(v) => v[j][i],
        }
    }
}

/// The prover of $`\sum_x\mathrm{eq}(\tau,x)\sum_ic_i\prod_{j\in S_i}v_j(x)`$: the round
/// polynomials have degree $`1+\max_i|S_i|`$. No table of $`\mathrm{eq}(\tau,\cdot)`$ is kept:
/// the round that binds bit $`b`$, after the bits above it took the values $`r`$, sends
/// $`s\,\mathrm{eq}(\tau_b,X)\sum_{x'}\mathrm{eq}(\tau_{<b},x')\,G(X,x')`$ with
/// $`s=\prod\mathrm{eq}(\tau_{b'},r_{b'})`$ over the bound bits, the same polynomial as with the table.
pub(crate) struct ProductSum {
    tau: Vec<F2>,
    scale: F2,
    v: Tables,
    terms: Vec<(F2, Vec<usize>)>,
    degree: usize,
}

impl ProductSum {
    /// The tables `v` have $`2^{|\tau|}`$ entries each.
    pub(crate) fn new(tau: Vec<F2>, v: Tables, terms: Vec<(F2, Vec<usize>)>) -> Self {
        debug_assert!(v.count() == 0 || v.len() == 1 << tau.len());
        let degree = 1 + terms.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
        Self {
            tau,
            scale: F2::ONE,
            v,
            terms,
            degree,
        }
    }

    /// The degree of the round polynomials.
    #[cfg(test)]
    pub(crate) fn degree(&self) -> usize {
        self.degree
    }

    fn terms_at(&self, x: &[F2]) -> F2 {
        self.terms.iter().fold(F2::ZERO, |s, (c, set)| {
            s + set.iter().fold(*c, |p, &j| p * x[j])
        })
    }

    /// The number of bits not bound yet.
    fn bits(&self) -> usize {
        self.v.len().trailing_zeros() as usize
    }

    /// The round polynomial at $`0,2,\dots,d`$.
    pub(crate) fn round(&self) -> Vec<F2> {
        let k = self.bits();
        let h = 1usize << (k - 1);
        let low = SplitEq::new(&self.tau[..k - 1]);
        let tb = self.tau[k - 1];
        let d = self.degree;
        let t = self.v.count();
        // The sum over x' at X = 0, 2, ..., d.
        let mut acc = vec![F2::ZERO; d];
        let mut x = vec![F2::ZERO; t];
        let mut dx = vec![F2::ZERO; t];
        for i in 0..h {
            let e = low.get(i);
            for j in 0..t {
                x[j] = self.v.get(j, i);
                dx[j] = self.v.get(j, i + h) - x[j];
            }
            acc[0] += e * self.terms_at(&x);
            // Step to 1, then accumulate 2..=d.
            for j in 0..t {
                x[j] += dx[j];
            }
            for a in acc.iter_mut().skip(1) {
                for j in 0..t {
                    x[j] += dx[j];
                }
                *a += e * self.terms_at(&x);
            }
        }
        // Times s eq(tau_b, X).
        let at = |point: u64| {
            let x = F2::from_base(point);
            self.scale * (tb * x + tb.one_minus() * x.one_minus())
        };
        std::iter::once(0)
            .chain(2..=d as u64)
            .zip(acc)
            .map(|(point, a)| at(point) * a)
            .collect()
    }

    pub(crate) fn fold(&mut self, r: F2) {
        let tb = self.tau[self.bits() - 1];
        self.scale *= tb * r + tb.one_minus() * r.one_minus();
        self.v = match std::mem::replace(&mut self.v, Tables::Fields(Vec::new())) {
            // One table at a time, so that only one residue table and its half coexist.
            Tables::Residues(v) => Tables::Fields(
                v.into_iter()
                    .map(|t| {
                        let h = t.len() / 2;
                        (0..h)
                            .map(|i| {
                                let a = F2::from_base(t[i]);
                                a + r * (F2::from_base(t[i + h]) - a)
                            })
                            .collect()
                    })
                    .collect(),
            ),
            Tables::Fields(mut v) => {
                for t in &mut v {
                    fold(t, r);
                }
                Tables::Fields(v)
            }
        };
    }

    /// The tables' single values once every bit is bound.
    pub(crate) fn finals(&self) -> Vec<F2> {
        (0..self.v.count()).map(|j| self.v.get(j, 0)).collect()
    }
}

/// The prover of $`\sum_xa(x)b(x)`$: degree 2.
pub(crate) struct InnerProduct {
    pub(crate) a: Vec<F2>,
    pub(crate) b: Vec<F2>,
}

impl InnerProduct {
    /// The round polynomial at 0 and 2.
    pub(crate) fn round(&self) -> [F2; 2] {
        let h = self.a.len() / 2;
        let (mut g0, mut g2) = (F2::ZERO, F2::ZERO);
        for i in 0..h {
            let (a0, a1, b0, b1) = (self.a[i], self.a[i + h], self.b[i], self.b[i + h]);
            g0 += a0 * b0;
            g2 += (a1 + a1 - a0) * (b1 + b1 - b0);
        }
        [g0, g2]
    }

    pub(crate) fn fold(&mut self, r: F2) {
        fold(&mut self.a, r);
        fold(&mut self.b, r);
    }
}

#[cfg(test)]
mod tests {
    use super::super::ring::{Q, tests::TestRng};
    use super::*;

    fn field(rng: &mut TestRng) -> F2 {
        F2::new(rng.residue(), rng.residue())
    }

    /// The tables agree with the product formula, the split table with the full one, and a
    /// fold binds the most significant bit.
    #[test]
    fn eq_tables_and_folds() {
        let mut rng = TestRng(5);
        let r: Vec<F2> = (0..7).map(|_| field(&mut rng)).collect();
        let t = eq_table(&r);
        let split = SplitEq::new(&r);
        for (i, &ti) in t.iter().enumerate() {
            let bits: Vec<F2> = (0..7).map(|b| F2::from_base((i >> b) as u64 & 1)).collect();
            assert_eq!(ti, eq_eval(&r, &bits));
            assert_eq!(split.get(i), ti);
        }
        let table: Vec<F2> = (0..1 << 7).map(|_| field(&mut rng)).collect();
        let mut folded = table.clone();
        for b in (0..7).rev() {
            fold(&mut folded, r[b]);
        }
        assert_eq!(folded[0], evaluate(&table, &r));
    }

    /// Interpolation recovers polynomials of degree up to 17 (terms of 16 matrices) from their
    /// values at 0..=d.
    #[test]
    fn interpolation_recovers_polynomials() {
        let mut rng = TestRng(9);
        for d in 0..=17usize {
            let c: Vec<F2> = (0..=d).map(|_| field(&mut rng)).collect();
            let eval = |x: F2| c.iter().rev().fold(F2::ZERO, |s, &a| s * x + a);
            let values: Vec<F2> = (0..=d).map(|k| eval(F2::from_base(k as u64))).collect();
            let x = field(&mut rng);
            assert_eq!(interpolate(&values, x), eval(x));
        }
        // A value at a node is the node's value.
        assert_eq!(
            interpolate(&[F2::ONE, F2::from_base(Q - 1)], F2::ONE),
            F2::from_base(Q - 1)
        );
    }

    /// Both provers' rounds pass the verifier's checks and end at the tables' extensions, from
    /// residue tables and from field tables alike.
    #[test]
    fn sumchecks_reduce_to_evaluations() {
        let mut rng = TestRng(11);
        let k = 6;
        let n = 1 << k;
        let tau: Vec<F2> = (0..k).map(|_| field(&mut rng)).collect();
        let e = eq_table(&tau);
        let residues: Vec<Vec<u64>> = (0..3)
            .map(|_| (0..n).map(|_| rng.residue()).collect())
            .collect();
        let fields: Vec<Vec<F2>> = (0..3)
            .map(|_| (0..n).map(|_| field(&mut rng)).collect())
            .collect();
        let terms = vec![
            (field(&mut rng), vec![0, 1, 1]),
            (field(&mut rng), vec![2]),
            (F2::ONE, vec![]),
        ];
        for tables in [Tables::Residues(residues), Tables::Fields(fields)] {
            let v: Vec<Vec<F2>> = (0..3)
                .map(|j| (0..n).map(|i| tables.get(j, i)).collect())
                .collect();
            let mut ps = ProductSum::new(tau.clone(), tables, terms.clone());
            let mut claim = (0..n).fold(F2::ZERO, |s, i| {
                let x: Vec<F2> = v.iter().map(|t| t[i]).collect();
                s + e[i] * ps.terms_at(&x)
            });
            let mut point = vec![F2::ZERO; k];
            for round in 0..k {
                let sent = ps.round();
                assert_eq!(sent.len(), ps.degree());
                let r = field(&mut rng);
                claim = next_claim(claim, &sent, r);
                ps.fold(r);
                point[k - 1 - round] = r;
            }
            let finals = ps.finals();
            for (j, t) in v.iter().enumerate() {
                assert_eq!(finals[j], evaluate(t, &point));
            }
            assert_eq!(claim, eq_eval(&tau, &point) * ps.terms_at(&finals));
        }

        let mut point = vec![F2::ZERO; k];
        let (a, b): (Vec<F2>, Vec<F2>) = (0..n).map(|_| (field(&mut rng), field(&mut rng))).unzip();
        let mut claim = a.iter().zip(&b).fold(F2::ZERO, |s, (&x, &y)| s + x * y);
        let mut ip = InnerProduct {
            a: a.clone(),
            b: b.clone(),
        };
        for round in 0..k {
            let sent = ip.round();
            let r = field(&mut rng);
            claim = next_claim(claim, &sent, r);
            ip.fold(r);
            point[k - 1 - round] = r;
        }
        assert_eq!(claim, evaluate(&a, &point) * evaluate(&b, &point));
    }
}
