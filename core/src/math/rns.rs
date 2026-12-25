use super::{
    Lanes, Poly, Ring,
    ntt::{add_mod, sub_mod},
    poly::Coeffs,
    ring::{Domain, RingCrt, Words},
};
#[cfg(test)]
use super::{
    ntt::mul_mod,
    ring::{Basis, Crt},
};
use crate::{Error, math::int, math::moduli::NADDS};
#[cfg(test)]
use crypto_bigint::{U64, U256, Uint};
use std::sync::Arc;
use zeroize::Zeroize;

/// Residues in a transform domain, prime after prime, wiped on drop as `Poly` wipes its
/// coefficients: each word once with a volatile write, then any spare capacity. `Vec::zeroize`
/// would wipe every word a second time, bytewise.
#[derive(Clone)]
struct Residues(Vec<u64>);
impl Drop for Residues {
    fn drop(&mut self) {
        if !crate::wipe::ENABLED {
            return;
        }
        self.0.as_mut_slice().zeroize();
        self.0.spare_capacity_mut().zeroize();
    }
}

/// Refuses transforms of different rings. Those of equal rings are over the same primes, as
/// every ring outside the tests tries the same backends ([`Ring::over`]).
#[inline]
fn same_ring(a: &Arc<Ring>, b: &Arc<Ring>) -> Result<(), Error> {
    if a != b {
        return Err(Error::RingMismatch);
    }
    debug_assert_eq!(
        a.domain.backend(),
        b.domain.backend(),
        "transforms do not mix"
    );
    Ok(())
}

/// NTT representation of a reduced polynomial. Products have a separate type.
///
/// The residues are in the form and the order of the ring's transform domain: over primes in
/// words in Montgomery form, times $`2^{64}`$ modulo each prime (see
/// [`NttPlan`](super::ntt::NttPlan)). No method exposes them, and [`PolyNtt::to_poly`] and
/// [`RnsProduct::reduce`] return exactly the coefficients of the exact transforms.
#[derive(Clone)]
pub struct PolyNtt {
    ring: Arc<Ring>,
    residues: Residues,
}
impl core::fmt::Debug for PolyNtt {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PolyNtt").finish_non_exhaustive()
    }
}
impl PolyNtt {
    /// Residues of the centred representatives, so that accumulated products stay below
    /// $`P/2`$ in absolute value.
    #[doc(hidden)]
    pub fn from_poly(a: &Poly) -> Self {
        let ring = &a.ring;
        let mut residues;
        match &ring.domain {
            Domain::Lanes(lanes) => {
                residues = vec![0; lanes.hat_len()];
                match a.coeffs() {
                    Coeffs::Word(a) => lanes.forward(a, &mut residues),
                    Coeffs::Double(a) => lanes.forward_double(a, &mut residues),
                    Coeffs::Wide(_) => unreachable!("lanes serve moduli below 2^126"),
                }
            }
            Domain::Words(words) => {
                residues = vec![0; words.plans.len() * ring.d];
                for (i, x) in residues.chunks_exact_mut(ring.d).enumerate() {
                    centred_residues(ring, words, a.coeffs(), i, x);
                    words.forward(i, x);
                }
            }
        }
        Self {
            ring: a.ring.clone(),
            residues: Residues(residues),
        }
    }
    /// Recover reduced coefficients using exact integer CRT.
    pub fn to_poly(&self) -> Result<Poly, Error> {
        match &self.ring.domain {
            // The product with one, whose transform is one in every place.
            Domain::Lanes(_) => {
                let one = Poly::constant(self.ring.clone(), 1);
                self.product(&Self::from_poly(&one))?.reduce()
            }
            Domain::Words(words) => reconstruct(&self.ring, words, self.residues.clone()),
        }
    }
    /// Pointwise product, ready for at most 128-product accumulation.
    pub fn product(&self, rhs: &Self) -> Result<RnsProduct, Error> {
        same_ring(&self.ring, &rhs.ring)?;
        let (a, b) = (&self.residues.0, &rhs.residues.0);
        let residues = match &self.ring.domain {
            Domain::Lanes(lanes) => {
                let mut sums = vec![0; 2 * a.len()];
                lanes.mac(&mut sums, a, b);
                sums
            }
            Domain::Words(words) => {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                if !words.ifma.is_empty() {
                    let mut out = vec![0; a.len()];
                    let d = self.ring.d;
                    let blocks = a.chunks_exact(d).zip(b.chunks_exact(d));
                    for ((t, out), (a, b)) in
                        words.ifma.iter().zip(out.chunks_exact_mut(d)).zip(blocks)
                    {
                        crate::simd::ifma_mac(t, out, a, b);
                    }
                    return Ok(self.with_product(out));
                }
                let mut out = Vec::with_capacity(a.len());
                let d = self.ring.d;
                for ((plan, a), b) in words
                    .plans
                    .iter()
                    .zip(a.chunks_exact(d))
                    .zip(b.chunks_exact(d))
                {
                    out.extend(a.iter().zip(b).map(|(a, b)| plan.mont_mul(*a, *b)));
                }
                out
            }
        };
        Ok(self.with_product(residues))
    }
    fn with_product(&self, residues: Vec<u64>) -> RnsProduct {
        RnsProduct {
            ring: self.ring.clone(),
            residues: Residues(residues),
            count: 1,
        }
    }
}

/// A sum of at most [`NADDS`] products. The bound is checked in release builds too.
pub struct RnsProduct {
    ring: Arc<Ring>,
    /// Residues, or in 32-bit lanes the sums of products of residues in 64 bits, counting as at
    /// most `Lanes::REDUCED` products.
    residues: Residues,
    count: usize,
}
impl core::fmt::Debug for RnsProduct {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RnsProduct")
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}
impl RnsProduct {
    /// Test only: the empty sum, of no products, over primes in words.
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub fn zero(ring: &Arc<Ring>) -> Self {
        let words = ring.words();
        Self {
            ring: ring.clone(),
            residues: Residues(vec![0; words.plans.len() * ring.d]),
            count: 0,
        }
    }
    /// Test only, the oracle of [`LazySum`] over primes in words: `self += a * b` without an
    /// intermediate product, the value of `add_assign` with `a.product(b)`, refusing a product
    /// past [`NADDS`] without modifying `self`.
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub fn mac(&mut self, a: &PolyNtt, b: &PolyNtt) -> Result<(), Error> {
        same_ring(&self.ring, &a.ring)?;
        same_ring(&self.ring, &b.ring)?;
        if self.count >= NADDS {
            return Err(Error::Overflow);
        }
        let d = self.ring.d;
        for (i, ((acc, x), y)) in self
            .residues
            .0
            .chunks_exact_mut(d)
            .zip(a.residues.0.chunks_exact(d))
            .zip(b.residues.0.chunks_exact(d))
            .enumerate()
        {
            self.ring.words().mont_mac(i, acc, x, y);
        }
        self.count += 1;
        Ok(())
    }
    /// Test only: the number of products in the sum.
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub fn count(&self) -> usize {
        self.count
    }
    /// Add a product accumulator, rejecting excess capacity without modifying `self`.
    pub fn add_assign(&mut self, rhs: &Self) -> Result<(), Error> {
        same_ring(&self.ring, &rhs.ring)?;
        if self.count + rhs.count > NADDS {
            return Err(Error::Overflow);
        }
        let (sums, others) = (&mut self.residues.0, &rhs.residues.0);
        match &self.ring.domain {
            Domain::Lanes(lanes) => {
                // The addition is the same in signed and in unsigned lanes, and `reduce` takes
                // the sum of two reduced sums.
                for (a, b) in sums.iter_mut().zip(others) {
                    *a = a.wrapping_add(*b);
                }
                lanes.reduce(sums);
            }
            Domain::Words(words) => {
                let d = self.ring.d;
                for ((a, b), plan) in sums
                    .chunks_exact_mut(d)
                    .zip(others.chunks_exact(d))
                    .zip(&words.plans)
                {
                    let p = plan.modulus();
                    for (a, b) in a.iter_mut().zip(b) {
                        *a = add_mod(*a, *b, p);
                    }
                }
            }
        }
        self.count += rhs.count;
        Ok(())
    }
    /// Reconstruct the exact centred integer product, then reduce modulo $`q`$.
    pub fn reduce(&self) -> Result<Poly, Error> {
        let residues = self.residues.clone();
        match &self.ring.domain {
            Domain::Lanes(lanes) => Ok(finish(&self.ring, lanes, residues)),
            Domain::Words(words) => reconstruct(&self.ring, words, residues),
        }
    }
}
/// Products added before a reduction: a sum reduced below $`p<2^{62}`$ plus 15 products of
/// residues below $`p`$ stays below $`p+15(p-1)^2<2^{128}`$.
const LAZY: u32 = 15;

/// A sum of at most [`NADDS`] products of transforms, added without a reduction of each.
///
/// Over primes in words, each residue of a transform is the Montgomery form
/// $`\tilde x=xR\bmod p`$, below $`p`$, and [`RnsProduct::mac`] adds
/// $`\mathrm{REDC}(\tilde a\tilde b)=\tilde a\tilde bR^{-1}\bmod p`$ for each product. Here the
/// sums $`\sum_k\tilde a_k\tilde b_k`$ are kept exactly in 128 bits, reduced modulo $`p`$
/// (Barrett) whenever [`LAZY`] products are pending, and $`R^{-1}`$ is applied once at the end
/// (`mont_mul` by 1), so the residues are those of [`RnsProduct::mac`] over the same products:
/// both are $`R^{-1}\sum_k\tilde a_k\tilde b_k\bmod p`$. In 32-bit lanes the sums take 64 bits and
/// a reduction after [`Lanes::LIMIT`] products.
#[doc(hidden)]
pub struct LazySum {
    ring: Arc<Ring>,
    sums: Sums,
    /// The products as which the sums count since their last reduction.
    pending: u32,
    count: usize,
}
/// The sums of a [`LazySum`], prime after prime, `d` each.
enum Sums {
    Lanes(Vec<u64>),
    Words(Vec<u128>),
}
impl LazySum {
    /// The empty sum, of no products.
    #[doc(hidden)]
    pub fn new(ring: &Arc<Ring>) -> Self {
        Self {
            ring: ring.clone(),
            sums: match &ring.domain {
                Domain::Lanes(lanes) => Sums::Lanes(vec![0; 2 * lanes.hat_len()]),
                Domain::Words(words) => Sums::Words(vec![0; words.plans.len() * ring.d]),
            },
            pending: 0,
            count: 0,
        }
    }
    /// The number of products in the sum.
    #[doc(hidden)]
    pub fn count(&self) -> usize {
        self.count
    }
    /// `self += a * b`, refusing a product past [`NADDS`] without modifying `self`.
    #[doc(hidden)]
    pub fn mac(&mut self, a: &PolyNtt, b: &PolyNtt) -> Result<(), Error> {
        same_ring(&self.ring, &a.ring)?;
        same_ring(&self.ring, &b.ring)?;
        if self.count >= NADDS {
            return Err(Error::Overflow);
        }
        let (a, b) = (&a.residues.0, &b.residues.0);
        match (&self.ring.domain, &mut self.sums) {
            (Domain::Lanes(lanes), Sums::Lanes(sums)) => {
                if self.pending == Lanes::LIMIT {
                    lanes.reduce(sums);
                    self.pending = Lanes::REDUCED;
                }
                lanes.mac(sums, a, b);
            }
            (Domain::Words(words), Sums::Words(sums)) => {
                if self.pending == LAZY {
                    words.reduce(sums);
                    self.pending = 0;
                }
                mac_wide(sums, a, b);
            }
            _ => unreachable!("sums of the ring's domain"),
        }
        self.pending += 1;
        self.count += 1;
        Ok(())
    }
    /// Reconstruct the exact centred integer sum, then reduce modulo $`q`$: what
    /// [`RnsProduct::reduce`] returns for the same products.
    #[doc(hidden)]
    pub fn reduce(mut self) -> Result<Poly, Error> {
        match (&self.ring.domain, &mut self.sums) {
            (Domain::Lanes(lanes), Sums::Lanes(sums)) => {
                Ok(finish(&self.ring, lanes, Residues(core::mem::take(sums))))
            }
            (Domain::Words(words), Sums::Words(sums)) => {
                reconstruct(&self.ring, words, words.residues(sums))
            }
            _ => unreachable!("sums of the ring's domain"),
        }
    }
}
impl Drop for LazySum {
    fn drop(&mut self) {
        if !crate::wipe::ENABLED {
            return;
        }
        match &mut self.sums {
            Sums::Lanes(sums) => sums.as_mut_slice().zeroize(),
            Sums::Words(sums) => sums.as_mut_slice().zeroize(),
        }
    }
}
/// `sums += a ⊙ b` as 128-bit integers.
fn mac_wide(sums: &mut [u128], a: &[u64], b: &[u64]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::lazy_mac(sums, a, b) {
        return;
    }
    for ((s, x), y) in sums.iter_mut().zip(a).zip(b) {
        *s += u128::from(*x) * u128::from(*y);
    }
}
/// The polynomial of sums in 32-bit lanes.
fn finish(ring: &Arc<Ring>, lanes: &Lanes, mut sums: Residues) -> Poly {
    let coeffs = if ring.word.is_some() {
        let mut out = vec![0; ring.d];
        lanes.finish(&mut sums.0, &mut out);
        Coeffs::Word(out)
    } else {
        let mut out = vec![0; ring.d];
        lanes.finish_double(&mut sums.0, &mut out);
        Coeffs::Double(out)
    };
    Poly::from_coeffs(ring.clone(), coeffs)
}

impl Words {
    /// The forward transform of prime `i`: by its IFMA plan over the primes of those, by the
    /// plan otherwise, each in its own Montgomery form ($`R=2^{52}`$ or $`2^{64}`$), which
    /// [`Words::residues`] and [`Words::inverse`] share.
    fn forward(&self, i: usize, x: &mut [u64]) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if let Some(t) = self.ifma.get(i) {
            crate::simd::ifma_forward(t, x);
            return;
        }
        self.plans[i].forward_mont(x);
    }
    /// The inverse of [`Words::forward`].
    fn inverse(&self, i: usize, x: &mut [u64]) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if let Some(t) = self.ifma.get(i) {
            crate::simd::ifma_inverse(t, x);
            return;
        }
        self.plans[i].inverse_mont(x);
    }
    /// The sums of a [`LazySum`] reduced modulo each prime.
    fn reduce(&self, sums: &mut [u128]) {
        let d = sums.len() / self.plans.len();
        for (sums, plan) in sums.chunks_exact_mut(d).zip(&self.plans) {
            for s in sums {
                *s = u128::from(plan.reduce_wide(*s));
            }
        }
    }
    /// The residues of the sums of a [`LazySum`], in Montgomery form below each prime: each sum
    /// reduced, then multiplied by $`R^{-1}`$ (the Montgomery product with one, by the IFMA
    /// kernel over the primes of those).
    fn residues(&self, sums: &[u128]) -> Residues {
        let d = sums.len() / self.plans.len();
        let mut out = Residues(Vec::with_capacity(sums.len()));
        for (i, (sums, plan)) in sums.chunks_exact(d).zip(&self.plans).enumerate() {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if let Some(t) = self.ifma.get(i) {
                let reduced = Residues(sums.iter().map(|s| plan.reduce_wide(*s)).collect());
                out.0.resize((i + 1) * d, 0);
                crate::simd::ifma_mac(t, &mut out.0[i * d..], &reduced.0, &vec![1; d]);
                continue;
            }
            let _ = i;
            out.0
                .extend(sums.iter().map(|s| plan.mont_mul(plan.reduce_wide(*s), 1)));
        }
        out
    }
    /// `acc += a ⊙ b` modulo prime `i`, each product $`abR^{-1}`$ in the Montgomery form of
    /// [`Words::forward`]: the oracle sum of the tests.
    #[cfg(any(test, feature = "test-helpers"))]
    fn mont_mac(&self, i: usize, acc: &mut [u64], a: &[u64], b: &[u64]) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if let Some(t) = self.ifma.get(i) {
            crate::simd::ifma_mac(t, acc, a, b);
            return;
        }
        let plan = &self.plans[i];
        let p = plan.modulus();
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if crate::simd::mont_mac(acc, a, b, p, plan.neg_inv()) {
            return;
        }
        for ((s, x), y) in acc.iter_mut().zip(a).zip(b) {
            *s = add_mod(*s, plan.mont_mul(*x, *y), p);
        }
    }
}

/// The residues modulo prime $`i`$ of the centred representatives of canonical coefficients,
/// into `out`.
fn centred_residues(ring: &Ring, words: &Words, coeffs: &Coeffs, i: usize, out: &mut [u64]) {
    let p = words.plans[i].modulus();
    let q = words.q_mod_p[i];
    // Below 2^128, the sign test and the remainder in words: as q > p from 2^63 on, no value
    // is its own residue there.
    let reducer = words.reducers[i];
    let narrow = move |v: u128, half: u128| {
        let r = reducer.reduce(v);
        crate::ct::select(v > half, sub_mod(r, q, p), r)
    };
    match coeffs {
        // q < 2^63: a canonical value is a word, and its residue is native.
        Coeffs::Word(values) => {
            let half = ring.word.expect("one-word coefficients") / 2;
            // A 51-bit prime of IFMA_PRIMES below values of 4p and more: their reduction.
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if let Some(t) = words.ifma.get(i)
                && 2 * u128::from(half) >= 4 * u128::from(p)
            {
                crate::simd::ifma_centred(t, values, half, q, out);
                return;
            }
            // Below 4p (every prime of NTT_PRIMES exceeds 2^61): at most three subtractions.
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if crate::simd::centred_word(values, half, p, q, out) {
                return;
            }
            for (out, &v) in out.iter_mut().zip(values) {
                // v < 2^63 < 4p, as every prime exceeds 2^61: two conditional subtractions,
                // whatever v is.
                debug_assert!(u128::from(v) < 4 * u128::from(p));
                let r = crate::ct::csub(crate::ct::csub(v, 2 * p), p);
                *out = crate::ct::select(v > half, sub_mod(r, q, p), r);
            }
        }
        Coeffs::Double(values) => {
            let half = ring.narrow.expect("two-word coefficients") >> 1;
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if crate::simd::centred_wide(values, half, &reducer.constants(q), out) {
                return;
            }
            for (out, &v) in out.iter_mut().zip(values) {
                *out = narrow(v, half);
            }
        }
        Coeffs::Wide(values) => match ring.narrow {
            Some(modulus) => {
                for (out, x) in out.iter_mut().zip(values) {
                    *out = narrow(int::low_u128(x), modulus >> 1);
                }
            }
            None => {
                for (out, x) in out.iter_mut().zip(values) {
                    let r = words.residue(x, i);
                    *out = crate::ct::select(ring.is_negative(x), sub_mod(r, q, p), r);
                }
            }
        },
    }
}
/// The polynomial of residues over primes in words, transformed back in place.
fn reconstruct(ring: &Arc<Ring>, words: &Words, mut coeffs: Residues) -> Result<Poly, Error> {
    for (i, values) in coeffs.0.chunks_exact_mut(ring.d).enumerate() {
        words.inverse(i, values);
    }
    let coeffs: Vec<&[u64]> = coeffs.0.chunks_exact(ring.d).collect();
    // Each CRT writes the words that the ring's polynomials keep.
    let out = match &words.crt {
        RingCrt::Small(small) => {
            let mut out = vec![0; ring.d];
            small.reconstruct_into(&coeffs, &mut out);
            Coeffs::Word(out)
        }
        RingCrt::Wide(wide) if ring.wide.is_some() => {
            Coeffs::Double(wide.reconstruct_all_u128(&coeffs, &ring.nonzero, ring.small.as_ref()))
        }
        RingCrt::Wide(wide) => {
            Coeffs::Wide(wide.reconstruct_all(&coeffs, &ring.nonzero, ring.small.as_ref()))
        }
    };
    Ok(Poly::from_coeffs(ring.clone(), out))
}
/// Mixed-radix CRT of each coefficient in a `C`-limb accumulator, then the canonical
/// representative modulo $`q`$ of the centred integer: the reference reconstruction, kept as
/// the oracle of `crt_tests`.
#[cfg(test)]
fn reconstruct_with<const C: usize>(
    ring: &Ring,
    basis: &Basis<C>,
    coeffs: &[Vec<u64>],
) -> Vec<U256> {
    let words = ring.words();
    (0..ring.d)
        .map(|j| {
            let mut x = Uint::<C>::ZERO;
            for (i, plan) in words.plans.iter().enumerate() {
                let p = plan.modulus();
                let residue = words.divisors[i].rem(&x);
                let digit = mul_mod((coeffs[i][j] + p - residue) % p, words.inverses[i], p);
                x = x.wrapping_add(&basis.prefixes[i].wrapping_mul(&U64::from_u64(digit)));
            }
            let negative = x > basis.half;
            let magnitude = if negative {
                basis.product.wrapping_sub(&x)
            } else {
                x
            };
            let r = match &ring.small {
                Some(q) => U256::from_u64(q.rem(&magnitude)),
                None => magnitude.rem_vartime(&ring.nonzero),
            };
            if negative && r != U256::ZERO {
                ring.q.wrapping_sub(&r)
            } else {
                r
            }
        })
        .collect()
}

#[cfg(test)]
mod crt_tests;
#[cfg(test)]
mod domain_tests;
#[cfg(test)]
mod lazy_tests;
