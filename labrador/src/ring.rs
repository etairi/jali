//! Arithmetic in $`\mathcal R_q=\mathbb Z_q[X]/(X^d+1)`$ for a prime $`q\equiv5\pmod8`$ below
//! $`2^{62}`$, the single-precision setting of LaBRADOR (BS23 §2, §6.1).
//!
//! Coefficients are canonical `u64` residues in $`[0,q)`$. Products of centred operands go
//! through negacyclic transforms over the integers modulo a few primes and back through an exact
//! CRT, so that a coefficient does not depend on the primes. There are three transform domains
//! ([`Backend`]): the 62-bit primes of [`NTT_PRIMES`] with the transforms of
//! [`crate::math::ntt`] everywhere, and with the feature `simd` the 51-bit primes of the AVX-512
//! IFMA kernels and the primes below $`2^{31}/3`$ of the AVX2 and NEON kernels, where the
//! processor has them. A ring takes the first that runs, over as few primes as let a sum hold
//! [`MIN_CAPACITY`] products, and a sum of more is split ([`HatSums`]). Where both IFMA and the
//! 32-bit lanes run, it takes the lanes unless they need more than 5/3 as many primes. This
//! arithmetic is separate from the 256-bit arithmetic of the LNP22 proofs, which it does not
//! change.
use crate::{
    Error,
    math::moduli::NTT_PRIMES,
    math::{
        Backend, Lanes, SmallCrt, U256,
        int::is_prime,
        ntt::{NttPlan, add_mod, mul_mod, pow_mod, shoup, shoup_mul, sub_mod},
    },
    wipe::Secret,
};
use std::sync::Arc;

mod sums;

pub(crate) use sums::HatSums;

/// Moduli must exceed $`2^{16}`$.
pub const MIN_MODULUS: u64 = 1 << 16;
/// Moduli must be below $`2^{62}`$: centred residues and their differences stay within `i64`,
/// and Shoup products within `u64`.
pub const MAX_MODULUS_BITS: u32 = 62;

/// The products that a sum in the transform domain must hold at least, by which a ring takes its
/// primes. A sum that is full moves its value out ([`HatSums`]), at the cost of an inverse
/// transform for each prime and a CRT, little against 64 products, and one prime fewer makes
/// every transform cheaper.
const MIN_CAPACITY: u32 = 64;

/// How many products of two centred polynomials a sum may hold over `primes`, rounded down to a
/// power of two, at most $`2^{31}`$, zero if not even one: a coefficient of $`n`$ products is an
/// integer of at most $`nd((q-1)/2)^2`$ in magnitude, and the CRT takes integers up to
/// $`\frac{49}{100}P`$ for the product $`P`$ of the primes.
fn capacity(q: u64, d: usize, primes: &[u64]) -> u32 {
    let limit = primes.iter().fold(U256::from_u64(49), |acc, p| {
        acc.wrapping_mul(&U256::from_u64(*p))
    });
    let half = u128::from(q / 2);
    let one = U256::from_u128(half * half).wrapping_mul(&U256::from_u64(100 * d as u64));
    let doublings = (0..32).take_while(|c| one.shl_vartime(*c) <= limit).count();
    if doublings == 0 {
        0
    } else {
        1 << (doublings - 1)
    }
}

/// The least number of the primes `primes`, in order, over which a sum holds at least
/// [`MIN_CAPACITY`] products, and how many it holds.
fn fewest(q: u64, d: usize, primes: &[u64]) -> Option<(usize, u32)> {
    (1..=primes.len())
        .map(|k| (k, capacity(q, d, &primes[..k])))
        .find(|(_, capacity)| *capacity >= MIN_CAPACITY)
}

/// The plans, constants and CRT of a ring's [`Backend`].
#[derive(Debug)]
enum Domain {
    /// Residues in words, in Montgomery form with $`R=2^{52}`$, and $`q\bmod p`$ for each prime
    /// $`p`$.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Ifma {
        plans: Vec<crate::simd::IfmaPlan>,
        q_mod_p: Vec<u64>,
        crt: SmallCrt,
    },
    Lanes(Lanes),
    /// Residues in words, in Montgomery form with $`R=2^{64}`$.
    Words {
        plans: Vec<NttPlan>,
        crt: SmallCrt,
    },
}

/// The plans of degree `d` for the first `k` of `primes`, given with primitive 2048-th roots.
fn plans(primes: &[(u64, u64)], k: usize, d: usize) -> Result<Vec<NttPlan>, Error> {
    primes[..k]
        .iter()
        .map(|(p, root)| NttPlan::new(*p, d, pow_mod(*root, (1024 / d) as u64, *p)))
        .collect()
}

impl Domain {
    /// The domain of `backend` with the products that a sum holds there, `None` where the
    /// backend does not run.
    fn new(q: u64, d: usize, backend: Backend) -> Result<Option<(Self, u32)>, Error> {
        let of = |primes: &[(u64, u64)]| {
            let primes: Vec<u64> = primes.iter().map(|(p, _)| *p).collect();
            fewest(q, d, &primes).map(|(k, capacity)| (k, capacity, SmallCrt::new(q, &primes[..k])))
        };
        Ok(match backend {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Backend::Ifma => {
                use crate::simd::{IFMA_PRIMES, IfmaPlan};
                let Some((k, capacity, crt)) = of(&IFMA_PRIMES).filter(|_| crate::simd::ifma())
                else {
                    return Ok(None);
                };
                let plans = plans(&IFMA_PRIMES, k, d)?;
                let domain = Self::Ifma {
                    q_mod_p: plans.iter().map(|t| q % t.modulus()).collect(),
                    plans: plans.into_iter().map(IfmaPlan::new).collect(),
                    crt,
                };
                Some((domain, capacity))
            }
            Backend::Lanes => fewest(q, d, &Lanes::primes()).and_then(|(k, capacity)| {
                Lanes::new(q, d, k).map(|lanes| (Self::Lanes(lanes), capacity))
            }),
            Backend::Words => match of(&NTT_PRIMES) {
                Some((k, capacity, crt)) => {
                    let plans = plans(&NTT_PRIMES, k, d)?;
                    Some((Self::Words { plans, crt }, capacity))
                }
                None => None,
            },
        })
    }
}

/// The ring $`\mathbb Z_q[X]/(X^d+1)`$ with its transform domain.
#[derive(Debug)]
pub struct Rq {
    q: u64,
    d: usize,
    domain: Domain,
    /// The products that a sum in the transform domain may hold ([`capacity`]).
    capacity: u32,
    /// The Shoup constant of the multiplier one: remainders of one word without a division.
    one_shoup: u64,
    /// $`2^{64}\bmod q`$ with its Shoup constant: remainders of two words without a division.
    wrap: (u64, u64),
    /// The residues of $`2`$ and $`-2`$ with their Shoup constants, for the challenge terms
    /// beyond $`\pm1`$.
    twos: [(u64, u64); 2],
}

/// A sparse polynomial with small integer coefficients, such as a challenge: the nonzero
/// coefficients as (position, value).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Sparse {
    pub(crate) terms: Vec<(usize, i64)>,
}

impl Rq {
    /// The ring of degree `d` (64, 128 or 256) modulo `q`, a prime with $`q\equiv5\pmod8`$ and
    /// $`2^{16}<q<2^{62}`$. Then $`X^d+1`$ splits into two irreducible factors modulo $`q`$,
    /// the setting of BS23 §2.
    pub fn new(q: u64, d: usize) -> Result<Arc<Self>, Error> {
        // Where both run, the 32-bit lanes cost less than IFMA per product unless they need more
        // than 5/3 as many primes, two to a word: measured on an Intel Xeon Platinum 8581C for
        // moduli from 2^17 to 2^61, in the mix of transforms, products and inverses of a proof.
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if let Some(ifma) = Self::on(q, d, Backend::Ifma)? {
            return Ok(match Self::on(q, d, Backend::Lanes)? {
                Some(lanes) if 6 * lanes.hat_len() <= 5 * ifma.hat_len() => lanes,
                _ => ifma,
            });
        }
        for backend in Backend::ALL {
            if let Some(ring) = Self::on(q, d, *backend)? {
                return Ok(ring);
            }
        }
        Err(Error::Parameter("LaBRADOR modulus"))
    }

    /// The ring of [`Rq::new`] on `backend`, if that runs here.
    pub(crate) fn on(q: u64, d: usize, backend: Backend) -> Result<Option<Arc<Self>>, Error> {
        if !matches!(d, 64 | 128 | 256) {
            return Err(Error::Parameter("LaBRADOR ring degree"));
        }
        if q <= MIN_MODULUS || q >= 1 << MAX_MODULUS_BITS || q % 8 != 5 || !is_prime(q) {
            return Err(Error::Parameter("LaBRADOR modulus"));
        }
        let Some((domain, capacity)) = Domain::new(q, d, backend)? else {
            return Ok(None);
        };
        let wrap = ((1u128 << 64) % u128::from(q)) as u64;
        Ok(Some(Arc::new(Self {
            q,
            d,
            domain,
            capacity,
            one_shoup: shoup(1, q),
            wrap: (wrap, shoup(wrap, q)),
            twos: [(2, shoup(2, q)), (q - 2, shoup(q - 2, q))],
        })))
    }

    /// The modulus $`q`$.
    pub fn modulus(&self) -> u64 {
        self.q
    }

    /// Whether `other` has the modulus, the degree and the transform domain of this ring, so
    /// that the transforms of one are those of the other: rings of one modulus and degree on
    /// one backend take the same primes.
    pub(crate) fn same_domain(&self, other: &Rq) -> bool {
        self.q == other.q
            && self.d == other.d
            && self.hat_len() == other.hat_len()
            && core::mem::discriminant(&self.domain) == core::mem::discriminant(&other.domain)
    }

    /// The degree $`d`$.
    pub fn degree(&self) -> usize {
        self.d
    }

    /// The words of a polynomial in the transform domain: $`kd`$ over $`k`$ primes, half as many
    /// in 32-bit lanes.
    pub(crate) fn hat_len(&self) -> usize {
        match &self.domain {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Domain::Ifma { plans, .. } => plans.len() * self.d,
            Domain::Lanes(lanes) => lanes.hat_len(),
            Domain::Words { plans, .. } => plans.len() * self.d,
        }
    }

    /// The centred representative in $`[-(q-1)/2,(q-1)/2]`$ of a canonical residue.
    #[inline(always)]
    pub(crate) fn center(&self, x: u64) -> i64 {
        if x > self.q / 2 {
            x as i64 - self.q as i64
        } else {
            x as i64
        }
    }

    /// The canonical residue of any integer: one addition for $`|x|<q`$, the case of every
    /// digit and short coefficient, a division otherwise.
    #[inline(always)]
    pub(crate) fn lift(&self, x: i64) -> u64 {
        let q = self.q as i64;
        if (0..q).contains(&x) {
            x as u64
        } else if (-q..0).contains(&x) {
            (x + q) as u64
        } else {
            x.rem_euclid(q) as u64
        }
    }

    /// The canonical residue of any `i128`, as [`Rq::lift`].
    #[inline(always)]
    pub(crate) fn lift_i128(&self, x: i128) -> u64 {
        let q = i128::from(self.q);
        if (0..q).contains(&x) {
            x as u64
        } else if (-q..0).contains(&x) {
            (x + q) as u64
        } else {
            x.rem_euclid(q) as u64
        }
    }

    /// $`x\bmod q`$ for any $`x<2^{64}`$, by one Shoup product.
    #[inline(always)]
    pub(crate) fn reduce_word(&self, x: u64) -> u64 {
        shoup_mul(x, 1, self.one_shoup, self.q)
    }

    /// $`x\bmod q`$ for any $`x<2^{128}`$: $`x_12^{64}+x_0\equiv x_1(2^{64}\bmod q)+x_0`$, by
    /// two Shoup products.
    #[inline(always)]
    pub(crate) fn reduce_wide(&self, x: u128) -> u64 {
        let (wrap, wrap_shoup) = self.wrap;
        let high = shoup_mul((x >> 64) as u64, wrap, wrap_shoup, self.q);
        add_mod(high, self.reduce_word(x as u64), self.q)
    }

    /// $`a+b\bmod q`$.
    #[inline(always)]
    pub(crate) fn add(&self, a: u64, b: u64) -> u64 {
        add_mod(a, b, self.q)
    }

    /// $`a-b\bmod q`$.
    #[inline(always)]
    pub(crate) fn sub(&self, a: u64, b: u64) -> u64 {
        sub_mod(a, b, self.q)
    }

    /// $`ab\bmod q`$.
    #[inline(always)]
    pub(crate) fn mul(&self, a: u64, b: u64) -> u64 {
        mul_mod(a, b, self.q)
    }

    /// $`-a\bmod q`$.
    #[inline(always)]
    pub(crate) fn neg(&self, a: u64) -> u64 {
        if a == 0 { 0 } else { self.q - a }
    }

    /// `a += b` coefficientwise, for slices of equal length.
    pub(crate) fn add_assign(&self, a: &mut [u64], b: &[u64]) {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if crate::simd::add_mod(a, b, self.q) {
            return;
        }
        for (x, y) in a.iter_mut().zip(b) {
            *x = add_mod(*x, *y, self.q);
        }
    }

    /// `a -= b` coefficientwise, for slices of equal length.
    pub(crate) fn sub_assign(&self, a: &mut [u64], b: &[u64]) {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if crate::simd::sub_mod(a, b, self.q) {
            return;
        }
        for (x, y) in a.iter_mut().zip(b) {
            *x = sub_mod(*x, *y, self.q);
        }
    }

    /// `a += s * b` coefficientwise for a scalar $`s\in[0,q)`$, with one Shoup constant for
    /// all the products.
    pub(crate) fn add_scaled_assign(&self, a: &mut [u64], b: &[u64], s: u64) {
        debug_assert_eq!(a.len(), b.len());
        if s == 0 {
            return;
        }
        let s_shoup = shoup(s, self.q);
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if crate::simd::add_scaled(a, b, s, s_shoup, self.q) {
            return;
        }
        for (x, y) in a.iter_mut().zip(b) {
            *x = add_mod(*x, shoup_mul(*y, s, s_shoup, self.q), self.q);
        }
    }

    /// `a *= s` coefficientwise for a scalar $`s\in[0,q)`$, with one Shoup constant.
    pub(crate) fn scale_assign(&self, a: &mut [u64], s: u64) {
        let s_shoup = shoup(s, self.q);
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if crate::simd::scale(a, s, s_shoup, self.q) {
            return;
        }
        for x in a.iter_mut() {
            *x = shoup_mul(*x, s, s_shoup, self.q);
        }
    }

    /// $`\sigma_{-1}(a)`$, $`X\mapsto X^{-1}`$: coefficients $`(a_0,-a_{d-1},\dots,-a_1)`$. Then
    /// $`\mathrm{ct}(\sigma_{-1}(a)b)=\sum_ia_ib_i`$ (BS23 §2).
    #[cfg(test)]
    pub(crate) fn sigma_minus_one(&self, a: &[u64], out: &mut [u64]) {
        debug_assert!(a.len() == self.d && out.len() == self.d);
        out[0] = a[0];
        for i in 1..self.d {
            out[i] = self.neg(a[self.d - i]);
        }
    }

    /// The transform of the centred representative of one polynomial into `out`, of
    /// [`Rq::hat_len`] words, prime after prime.
    pub(crate) fn ntt_into(&self, a: &[u64], out: &mut [u64]) {
        debug_assert!(a.len() == self.d && out.len() == self.hat_len());
        match &self.domain {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Domain::Ifma { plans, q_mod_p, .. } => {
                for ((t, q_mod_p), block) in
                    plans.iter().zip(q_mod_p).zip(out.chunks_exact_mut(self.d))
                {
                    let p = t.plan.modulus();
                    // Centred values reach q/2, beyond p from q = 2p on.
                    if self.q / 2 >= p {
                        crate::simd::ifma_centred(t, a, self.q / 2, *q_mod_p, block);
                    } else if !crate::simd::centred(a, self.q, p, block) {
                        self.centre_into(a, p, block);
                    }
                    crate::simd::ifma_forward(t, block);
                }
            }
            Domain::Lanes(lanes) => lanes.forward(a, out),
            Domain::Words { plans, .. } => {
                for (plan, block) in plans.iter().zip(out.chunks_exact_mut(self.d)) {
                    let p = plan.modulus();
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if crate::simd::centred(a, self.q, p, block) {
                        plan.forward_mont(block);
                        continue;
                    }
                    self.centre_into(a, p, block);
                    plan.forward_mont(block);
                }
            }
        }
    }

    /// The residues modulo $`p`$ of the centred representatives of `a`, into `block`: their
    /// magnitudes are below $`p`$, as $`q<2p`$.
    fn centre_into(&self, a: &[u64], p: u64, block: &mut [u64]) {
        debug_assert!(self.q / 2 < p);
        for (y, x) in block.iter_mut().zip(a) {
            let c = self.center(*x);
            *y = if c >= 0 {
                c as u64
            } else {
                p - c.unsigned_abs()
            };
        }
    }

    /// The transform of one polynomial.
    pub(crate) fn ntt(&self, a: &[u64]) -> Vec<u64> {
        let mut out = vec![0; self.hat_len()];
        self.ntt_into(a, &mut out);
        out
    }

    /// The transforms of consecutive polynomials ($`|a|/d`$ of them), concatenated.
    pub(crate) fn ntt_many(&self, a: &[u64]) -> Vec<u64> {
        debug_assert_eq!(a.len() % self.d, 0);
        let mut out = vec![0; a.len() / self.d * self.hat_len()];
        for (x, y) in a
            .chunks_exact(self.d)
            .zip(out.chunks_exact_mut(self.hat_len()))
        {
            self.ntt_into(x, y);
        }
        out
    }

    /// $`ab`$ in $`\mathcal R_q`$.
    pub(crate) fn poly_mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        self.inner_hat(&self.ntt(a), &self.ntt(b))
    }

    /// $`\sum_ja_jb_j`$ over transformed polynomial vectors of equal length.
    pub(crate) fn inner_hat(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        debug_assert_eq!(a.len(), b.len());
        let k = self.hat_len();
        let mut sum = Secret::new(self.sums(1));
        for (x, y) in a.chunks_exact(k).zip(b.chunks_exact(k)) {
            self.mac(&mut sum, 0, x, y);
        }
        let mut out = vec![0; self.d];
        self.finish_into(&mut sum, 0, &mut out);
        out
    }

    /// `out += c·a` for a sparse polynomial `c` with small coefficients.
    pub(crate) fn mul_sparse_add(&self, c: &Sparse, a: &[u64], out: &mut [u64]) {
        debug_assert!(a.len() == self.d && out.len() == self.d);
        let (d, q) = (self.d, self.q);
        for &(pos, value) in &c.terms {
            debug_assert!(pos < d);
            // X^pos a: coefficient j moves to j + pos, with a sign change past X^d. The first
            // d - pos coefficients land on out[pos..], the others, negated, on out[..pos].
            let (head, tail) = a.split_at(d - pos);
            let (low, high) = out.split_at_mut(pos);
            match value {
                1 => {
                    self.add_assign(high, head);
                    self.sub_assign(low, tail);
                }
                -1 => {
                    self.sub_assign(high, head);
                    self.add_assign(low, tail);
                }
                _ => {
                    // One Shoup constant per term, so no product divides. Challenges have
                    // coefficients up to 2 in magnitude, whose constants the ring keeps.
                    let (v, v_shoup) = match value {
                        2 => self.twos[0],
                        -2 => self.twos[1],
                        _ => {
                            let v = self.lift(value);
                            (v, shoup(v, q))
                        }
                    };
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    let (high_done, low_done) = (
                        crate::simd::add_scaled(high, head, v, v_shoup, q),
                        crate::simd::sub_scaled(low, tail, v, v_shoup, q),
                    );
                    #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                    let (high_done, low_done) = (false, false);
                    if !high_done {
                        for (o, x) in high.iter_mut().zip(head) {
                            *o = add_mod(*o, shoup_mul(*x, v, v_shoup, q), q);
                        }
                    }
                    if !low_done {
                        for (o, x) in low.iter_mut().zip(tail) {
                            *o = sub_mod(*o, shoup_mul(*x, v, v_shoup, q), q);
                        }
                    }
                }
            }
        }
    }

    /// The squared Euclidean norm of the centred coefficients, saturating at `u128::MAX`: a
    /// square is below $`2^{122}`$ for $`q<2^{62}`$, so sums of more than 64 of them could wrap,
    /// and a saturated norm is above every bound.
    pub(crate) fn norm_sq(&self, a: &[u64]) -> u128 {
        a.iter().fold(0u128, |acc, x| {
            let c = u128::from(self.center(*x).unsigned_abs());
            acc.saturating_add(c * c)
        })
    }

    /// The largest centred coefficient magnitude.
    pub(crate) fn linf(&self, a: &[u64]) -> u64 {
        a.iter()
            .map(|x| self.center(*x).unsigned_abs())
            .max()
            .unwrap_or(0)
    }
}

impl Sparse {
    /// The canonical dense coefficients modulo $`q`$.
    pub(crate) fn dense(&self, ring: &Rq) -> Vec<u64> {
        let mut out = vec![0; ring.degree()];
        for &(pos, value) in &self.terms {
            out[pos] = ring.add(out[pos], ring.lift(value));
        }
        out
    }
}

#[cfg(test)]
mod tests;
