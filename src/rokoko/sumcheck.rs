//! The sumcheck of a round over $`\hat w\in\mathcal R_q^{2^n}`$: the batched claim
//! $`\Phi\bigl(\sum_xA(x)\hat w_x+(1+\gamma_{mi}S(x))\hat w_x\sigma(\hat w_x)\bigr)=\Phi(c)`$,
//! with $`A`$ the table of the linear gadgets, $`S`$ the indicator of the innermost levels
//! (the norm claims, the one of the whole witness with coefficient 1), and
//! $`\Phi(x)=\sum_j\delta_jx_j`$ the $`\mathbb F`$-linear map through the slots (the paper's
//! $`\delta^T\circ\theta`$).
//!
//! Variable $`k`$ is bit $`k`$ of the index (least significant first). Round $`k`$'s polynomial
//! $`g_k`$ has degree at most 3, and the prover sends its coefficients $`c_0,c_2,c_3`$: the
//! verifier knows $`g_k(0)+g_k(1)=2c_0+c_1+c_2+c_3`$, which gives $`c_1`$. Challenges are
//! elements of $`\mathbb F`$, embedded in every slot.
//!
//! The challenges are fixed by $`\sigma`$, so folding commutes with $`\sigma`$: the folded
//! table of $`\sigma(\hat w)`$ is $`\sigma`$ of the folded table of $`\hat w`$, and the prover
//! keeps neither. It keeps $`A'=A+\sigma(\hat w)`$, whose product with $`\hat w`$ is the dense
//! part (degree 2, two products per pair), and the product with $`S`$ on its support only.
use std::borrow::Cow;

use super::{
    commit::Acc,
    field::{F2, mul_embedded_assign, slot},
    gadgets::R,
    ring::{D, SLOTS, add_assign, conj_slots, sub},
};

/// $`\Phi(x)=\sum_j\delta_jx_j`$.
pub(crate) fn phi(delta: &[F2], x: &[u64]) -> F2 {
    let mut s = F2::ZERO;
    for (j, &d) in delta.iter().enumerate().take(SLOTS) {
        s += d * slot(x, j);
    }
    s
}

/// The value at `x` of the polynomial with coefficients `c`.
pub(crate) fn eval_poly(c: &[F2; 4], x: F2) -> F2 {
    ((c[3] * x + c[2]) * x + c[1]) * x + c[0]
}

/// $`b-a`$ for slot vectors, into `out`.
#[inline(always)]
fn diff(a: &[u64], b: &[u64], out: &mut [u64]) {
    for k in 0..D {
        out[k] = sub(b[k], a[k]);
    }
}

/// The prover's tables.
pub(crate) struct Prover<'a> {
    /// $`A'=A+\sigma(\hat w)`$, folded.
    a: Vec<u64>,
    /// $`\hat w`$, folded: borrowed until the first fold.
    w: Cow<'a, [u64]>,
    /// $`\gamma_{mi}S`$ on its support, (index, value) by increasing index, folded.
    sparse: Vec<(usize, R)>,
    delta: Vec<F2>,
    len: usize,
}

impl<'a> Prover<'a> {
    /// The tables from $`A`$ (consumed), $`\hat w`$, the weighted indicator and $`\Phi`$.
    pub(crate) fn new(
        mut a: Vec<u64>,
        w: Cow<'a, [u64]>,
        sparse: Vec<(usize, R)>,
        delta: Vec<F2>,
    ) -> Self {
        let len = w.len() / D;
        debug_assert!(len.is_power_of_two() && a.len() == w.len());
        let mut c = [0u64; D];
        for (ax, wx) in a
            .as_chunks_mut::<D>()
            .0
            .iter_mut()
            .zip(w.as_chunks::<D>().0)
        {
            conj_slots(wx, &mut c);
            add_assign(ax, &c);
        }
        Self {
            a,
            w,
            sparse,
            delta,
            len,
        }
    }

    /// The coefficients $`c_0,c_2,c_3`$ of this round's polynomial, after $`\Phi`$.
    pub(crate) fn round(&self) -> [F2; 3] {
        let half = self.len / 2;
        let (mut c0, mut c2, mut c3) = (Acc::new(), Acc::new(), Acc::new());
        let (mut ad, mut wd) = ([0u64; D], [0u64; D]);
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let done = crate::simd::rokoko_round_sums(&self.a, &self.w, half, &mut c0.0, &mut c2.0);
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let done = false;
        for p in (0..half).filter(|_| !done) {
            let a0 = &self.a[2 * p * D..(2 * p + 1) * D];
            let a1 = &self.a[(2 * p + 1) * D..(2 * p + 2) * D];
            let w0 = &self.w[2 * p * D..(2 * p + 1) * D];
            let w1 = &self.w[(2 * p + 1) * D..(2 * p + 2) * D];
            diff(a0, a1, &mut ad);
            diff(w0, w1, &mut wd);
            c0.mac(a0, w0);
            c2.mac(&ad, &wd);
        }
        // The innermost part: (S0 + X Sd)(W0 + X Wd)(C0 + X Cd) with C = σ(W).
        let mut i = 0;
        while i < self.sparse.len() {
            let p = self.sparse[i].0 / 2;
            let mut s = [[0u64; D]; 2];
            while i < self.sparse.len() && self.sparse[i].0 / 2 == p {
                s[self.sparse[i].0 % 2] = self.sparse[i].1;
                i += 1;
            }
            let w0 = &self.w[2 * p * D..(2 * p + 1) * D];
            let w1 = &self.w[(2 * p + 1) * D..(2 * p + 2) * D];
            diff(w0, w1, &mut wd);
            let (mut cw0, mut cwd) = ([0u64; D], [0u64; D]);
            conj_slots(w0, &mut cw0);
            conj_slots(&wd, &mut cwd);
            let mut sd = [0u64; D];
            diff(&s[0], &s[1], &mut sd);
            // P = W C = p0 + p1 X + p2 X^2.
            let (mut p0, mut p1, mut p2) = ([0u64; D], [0u64; D], [0u64; D]);
            {
                let mut t = Acc::new();
                t.mac(w0, &cw0);
                t.reduce_into(&mut p0);
                let mut t = Acc::new();
                t.mac(w0, &cwd);
                t.mac(&wd, &cw0);
                t.reduce_into(&mut p1);
                let mut t = Acc::new();
                t.mac(&wd, &cwd);
                t.reduce_into(&mut p2);
            }
            c0.mac(&s[0], &p0);
            c2.mac(&s[0], &p2);
            c2.mac(&sd, &p1);
            c3.mac(&sd, &p2);
        }
        let mut out = [F2::ZERO; 3];
        for (o, a) in out.iter_mut().zip([&c0, &c2, &c3]) {
            let mut r = [0u64; D];
            a.reduce_into(&mut r);
            *o = phi(&self.delta, &r);
        }
        out
    }

    /// Fix the current variable to `f`.
    pub(crate) fn fold(&mut self, f: F2) {
        let half = self.len / 2;
        if let Cow::Borrowed(w) = self.w {
            // The first fold writes a new table: x_p = w_2p + f (w_2p+1 - w_2p).
            let mut v = vec![0u64; half * D];
            let mut d = [0u64; D];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            let done = crate::simd::rokoko_fold_into(w, &mut v, half, f.c0, f.c1);
            #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
            let done = false;
            for (p, o) in v
                .as_chunks_mut::<D>()
                .0
                .iter_mut()
                .enumerate()
                .filter(|_| !done)
            {
                let (x0, x1) = (
                    &w[2 * p * D..(2 * p + 1) * D],
                    &w[(2 * p + 1) * D..(2 * p + 2) * D],
                );
                diff(x0, x1, &mut d);
                mul_embedded_assign(&mut d, f);
                o.copy_from_slice(x0);
                add_assign(o, &d);
            }
            self.w = Cow::Owned(v);
        } else if let Cow::Owned(w) = &mut self.w {
            fold_in_place(w, half, f);
        }
        fold_in_place(&mut self.a, half, f);
        let mut next: Vec<(usize, R)> = Vec::with_capacity(self.sparse.len());

        let mut i = 0;
        while i < self.sparse.len() {
            let p = self.sparse[i].0 / 2;
            let mut s = [[0u64; D]; 2];
            while i < self.sparse.len() && self.sparse[i].0 / 2 == p {
                s[self.sparse[i].0 % 2] = self.sparse[i].1;
                i += 1;
            }
            let mut d = [0u64; D];
            diff(&s[0], &s[1], &mut d);
            mul_embedded_assign(&mut d, f);
            let mut v = s[0];
            add_assign(&mut v, &d);
            next.push((p, v));
        }
        self.sparse = next;
        self.len = half;
    }

    /// $`\hat w`$ at the point, after the last round.
    pub(crate) fn z0(&self) -> [u64; D] {
        debug_assert_eq!(self.len, 1);
        let mut z0 = [0u64; D];
        z0.copy_from_slice(&self.w[..D]);
        z0
    }
}

/// Fix the first variable of the table `t` (`2 half` elements) to `f`, in place.
pub(crate) fn fold_in_place(t: &mut Vec<u64>, half: usize, f: F2) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::rokoko_fold(t, half, f.c0, f.c1) {
        t.truncate(half * D);
        return;
    }
    let mut d = [0u64; D];
    for p in 0..half {
        let (lo, hi) = t.split_at_mut((2 * p + 1) * D);
        let x0 = &lo[2 * p * D..];
        diff(x0, &hi[..D], &mut d);
        mul_embedded_assign(&mut d, f);
        let mut v = [0u64; D];
        v.copy_from_slice(x0);
        add_assign(&mut v, &d);
        t[p * D..(p + 1) * D].copy_from_slice(&v);
    }
    t.truncate(half * D);
}

/// $`c_1`$ from $`g(0)+g(1)=s`$: $`c_1=s-2c_0-c_2-c_3`$.
pub(crate) fn complete(sent: [F2; 3], s: F2) -> [F2; 4] {
    let [c0, c2, c3] = sent;
    [c0, s - c0 - c0 - c2 - c3, c2, c3]
}

#[cfg(test)]
mod tests {
    use super::super::{
        gadgets::{radd, rmul, rmul_f, rsub},
        ring::tests::TestRng,
    };
    use super::*;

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
    fn sumcheck_reduces_to_the_final_evaluations() {
        let mut rng = TestRng(50);
        let n = 6;
        let len = 1usize << n;
        let rand_vec =
            |rng: &mut TestRng| -> Vec<u64> { (0..len * D).map(|_| rng.residue()).collect() };
        let a = rand_vec(&mut rng);
        let w = rand_vec(&mut rng);
        let gmi: R = core::array::from_fn(|_| rng.residue());
        // The innermost indicator: blocks [8, 12) and [33, 34) and [62, 64).
        let support: Vec<usize> = (8..12).chain(33..34).chain(62..64).collect();
        let sparse: Vec<(usize, R)> = support.iter().map(|&x| (x, gmi)).collect();
        let delta: Vec<F2> = (0..SLOTS)
            .map(|_| F2::new(rng.residue(), rng.residue()))
            .collect();
        let mut s_dense = vec![0u64; len * D];
        for &x in &support {
            s_dense[x * D..(x + 1) * D].copy_from_slice(&super::super::gadgets::one());
        }
        // The claim, directly.
        let at = |t: &[u64], x: usize| -> R { t[x * D..(x + 1) * D].try_into().unwrap() };
        let mut sum = [0u64; D];
        for x in 0..len {
            let wx = at(&w, x);
            let mut cx = [0u64; D];
            conj_slots(&wx, &mut cx);
            let b = radd(&super::super::gadgets::one(), &rmul(&gmi, &at(&s_dense, x)));
            sum = radd(
                &sum,
                &radd(&rmul(&at(&a, x), &wx), &rmul(&rmul(&b, &wx), &cx)),
            );
        }
        let mut claim = phi(&delta, &sum);
        let mut prover = Prover::new(
            a.clone(),
            std::borrow::Cow::Borrowed(&w[..]),
            sparse,
            delta.clone(),
        );
        let mut point = Vec::new();
        for _ in 0..n {
            let sent = prover.round();
            let full = complete(sent, claim);
            let f = F2::new(rng.residue(), rng.residue());
            claim = eval_poly(&full, f);
            prover.fold(f);
            point.push(f);
        }
        let z0 = prover.z0();
        assert_eq!(z0, dense_mle(&w, &point));
        let mut z1 = [0u64; D];
        conj_slots(&z0, &mut z1);
        let ar = dense_mle(&a, &point);
        let sr = dense_mle(&s_dense, &point);
        let b = radd(&super::super::gadgets::one(), &rmul(&gmi, &sr));
        let fin = radd(&rmul(&ar, &z0), &rmul(&rmul(&b, &z0), &z1));
        assert_eq!(phi(&delta, &fin), claim);
    }
}
