use super::{
    Lanes,
    int::{self, Divisor64},
    mod128::{Mod128, add_mod128, shoup_mul128, sub_mod128},
    ntt::{NttPlan, add_mod, pow_mod, shoup, shoup_mul, sub_mod},
};
use crate::{
    Error,
    math::moduli::{NADDS, NTT_PRIMES},
};
#[cfg(any(test, feature = "test-helpers"))]
use crypto_bigint::Uint;
use crypto_bigint::{I256, NonZero, U64, U192, U256, U384, U576};
use std::sync::Arc;

/// Mixed-radix CRT constants in an accumulator of `C` limbs: the reference reconstruction,
/// kept as a test oracle (`rns::reconstruct_with`).
#[cfg(any(test, feature = "test-helpers"))]
#[derive(Debug)]
#[doc(hidden)]
pub struct Basis<const C: usize> {
    /// Product $`P`$ of the selected primes.
    #[doc(hidden)]
    pub product: Uint<C>,
    /// $`\lfloor P/2\rfloor`$: larger integers stand for negative values.
    #[doc(hidden)]
    pub half: Uint<C>,
    /// Products of the primes before each prime.
    #[doc(hidden)]
    pub prefixes: Vec<Uint<C>>,
}

/// The accumulator width: 256 bits for up to four primes, 384 for up to six, 576 for nine.
#[cfg(any(test, feature = "test-helpers"))]
#[derive(Debug)]
#[doc(hidden)]
pub enum Crt {
    Four(Basis<{ U256::LIMBS }>),
    Six(Basis<{ U384::LIMBS }>),
    Nine(Basis<{ U576::LIMBS }>),
}

/// Garner's mixed-radix digits and their sign, in native arithmetic.
///
/// With $`M_j=p_0\cdots p_{j-1}`$ and $`P=M_k`$, every $`X\in[0,P)`$ is $`\sum_jv_jM_j`$ with
/// mixed-radix digits $`v_j\in[0,p_j)`$, and $`v_i=(r_i-\sum_{j<i}v_jM_j)M_i^{-1}\bmod p_i`$
/// from its residues $`r_i`$. Digit vectors compare as the integers do, most significant
/// first, which decides whether $`X>\lfloor P/2\rfloor`$, that is whether the centred value
/// $`X-P`$ is meant. Every product is a Shoup product, so no step divides.
#[derive(Debug)]
#[doc(hidden)]
pub struct Garner {
    primes: Vec<u64>,
    /// For each prime $`p_i`$: $`M_j\bmod p_i`$ for $`j<i`$, with Shoup constants.
    prefixes: Vec<Vec<(u64, u64)>>,
    /// $`M_i^{-1}\bmod p_i`$, with Shoup constants.
    inverses: Vec<(u64, u64)>,
    /// The mixed-radix digits of $`\lfloor P/2\rfloor`$.
    half: Vec<u64>,
}
impl Garner {
    /// The constants for at most nine distinct primes $`p_i<2^{62}`$, with the products
    /// $`M_j`$ and $`P`$.
    fn new(primes: &[u64]) -> (Self, Vec<U576>, U576) {
        assert!((1..=9).contains(&primes.len()));
        let mut prefixes = vec![U576::ONE];
        for p in &primes[..primes.len() - 1] {
            let last = prefixes[prefixes.len() - 1];
            prefixes.push(last.wrapping_mul(&U64::from_u64(*p)));
        }
        let product =
            prefixes[primes.len() - 1].wrapping_mul(&U64::from_u64(primes[primes.len() - 1]));
        let modulo = |x: &U576, m: u64| Divisor64::new(m).rem(x);
        let half = product.shr_vartime(1);
        let garner = Self {
            primes: primes.to_vec(),
            prefixes: primes
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    prefixes[..i]
                        .iter()
                        .map(|m| (modulo(m, *p), shoup(modulo(m, *p), *p)))
                        .collect()
                })
                .collect(),
            inverses: primes
                .iter()
                .zip(&prefixes)
                .map(|(p, m)| {
                    let inverse = pow_mod(modulo(m, *p), p - 2, *p);
                    (inverse, shoup(inverse, *p))
                })
                .collect(),
            half: primes
                .iter()
                .zip(&prefixes)
                .map(|(p, m)| {
                    let quotient = half.div_rem_vartime(&NonZero::new(*m).expect("nonzero")).0;
                    modulo(&quotient, *p)
                })
                .collect(),
        };
        (garner, prefixes, product)
    }
    /// The digits of the integer $`X\in[0,P)`$ whose residues are `residues[i][j]`, each in
    /// $`[0,p_i)`$, and whether $`X>\lfloor P/2\rfloor`$.
    #[inline(always)]
    fn digits<R: AsRef<[u64]>>(&self, residues: &[R], j: usize, digits: &mut [u64; 9]) -> bool {
        for (i, p) in self.primes.iter().enumerate() {
            let mut sum = 0;
            for (v, (w, w_shoup)) in digits[..i].iter().zip(&self.prefixes[i]) {
                sum = add_mod(sum, shoup_mul(*v, *w, *w_shoup, *p), *p);
            }
            let (w, w_shoup) = self.inverses[i];
            digits[i] = shoup_mul(sub_mod(residues[i].as_ref()[j], sum, *p), w, w_shoup, *p);
        }
        crate::ct::digits_above(&digits[..self.primes.len()], &self.half)
    }
}

/// [`Garner`]'s constants for exactly `K` primes in arrays, for the loops of one reconstruction.
struct FixedGarner<const K: usize> {
    primes: [u64; K],
    prefixes: [[(u64, u64); K]; K],
    inverses: [(u64, u64); K],
    half: [u64; K],
}
impl Garner {
    fn fixed<const K: usize>(&self) -> FixedGarner<K> {
        debug_assert_eq!(self.primes.len(), K);
        FixedGarner {
            primes: core::array::from_fn(|i| self.primes[i]),
            prefixes: core::array::from_fn(|i| {
                core::array::from_fn(|t| self.prefixes[i].get(t).copied().unwrap_or((0, 0)))
            }),
            inverses: core::array::from_fn(|i| self.inverses[i]),
            half: core::array::from_fn(|i| self.half[i]),
        }
    }
}
impl<const K: usize> FixedGarner<K> {
    /// [`Garner::digits`] of coefficient `j`.
    #[inline(always)]
    fn digits(&self, residues: &[&[u64]; K], j: usize) -> ([u64; K], bool) {
        let mut digits = [0u64; K];
        for i in 0..K {
            let p = self.primes[i];
            let mut sum = 0;
            for (&d, &(w, w_shoup)) in digits[..i].iter().zip(&self.prefixes[i]) {
                sum = add_mod(sum, shoup_mul(d, w, w_shoup, p), p);
            }
            let (w, w_shoup) = self.inverses[i];
            digits[i] = shoup_mul(sub_mod(residues[i][j], sum, p), w, w_shoup, p);
        }
        let negative = crate::ct::digits_above(&digits, &self.half);
        (digits, negative)
    }
}
/// The residues of every coefficient, prime by prime, as `K` slices of one length.
fn columns<const K: usize>(residues: &[impl AsRef<[u64]>]) -> [&[u64]; K] {
    let d = residues[0].as_ref().len();
    core::array::from_fn(|i| &residues[i].as_ref()[..d])
}

/// $`vw\bmod q`$ for a digit $`v<2^{64}`$: `shoup_mul128` of $`v`$, with two word products for
/// the quotient instead of four (the quotient is the same, so is the result).
#[inline(always)]
fn shoup_mul128_word(v: u64, w: u128, w_shoup: u128, q: u128) -> u128 {
    let v = u128::from(v);
    let low = v * (w_shoup & u128::from(u64::MAX));
    let high = v * (w_shoup >> 64);
    // The top 128 bits of v w_shoup; no overflow, as high <= (2^64 - 1)^2.
    let k = (high + (low >> 64)) >> 64;
    let r = v.wrapping_mul(w).wrapping_sub(k.wrapping_mul(q));
    crate::ct::csub(r, q)
}

/// The CRT for moduli $`q<2^{63}`$: [`Garner`]'s digits, then
/// $`X\bmod q=\sum_jv_j(M_j\bmod q)\bmod q`$ by Shoup products modulo $`q`$ (which need
/// $`q<2^{63}`$), less $`P\bmod q`$ for a centred value below zero. The result equals that of
/// the multi-limb reference reconstruction for every input.
#[derive(Debug)]
#[doc(hidden)]
pub struct SmallCrt {
    garner: Garner,
    q: u64,
    /// $`M_j\bmod q`$, with Shoup constants modulo $`q`$.
    prefixes_q: Vec<(u64, u64)>,
    /// $`P\bmod q`$.
    product_q: u64,
}
impl SmallCrt {
    /// The constants for $`2\le q<2^{63}`$ and at most nine distinct primes $`p_i<2^{62}`$.
    #[doc(hidden)]
    pub fn new(q: u64, primes: &[u64]) -> Self {
        assert!((2..1 << 63).contains(&q));
        let (garner, prefixes, product) = Garner::new(primes);
        let modulo = |x: &U576| Divisor64::new(q).rem(x);
        Self {
            garner,
            q,
            prefixes_q: prefixes
                .iter()
                .map(|m| (modulo(m), shoup(modulo(m), q)))
                .collect(),
            product_q: modulo(&product),
        }
    }
    /// [`SmallCrt::reconstruct`] of every coefficient, with the constants of one to four
    /// primes in arrays, as 256-bit values (the oracle of the batched CRT tests).
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub fn reconstruct_all<R: AsRef<[u64]>>(&self, residues: &[R]) -> Vec<U256> {
        let mut out = vec![0; residues[0].as_ref().len()];
        self.reconstruct_into(residues, &mut out);
        out.into_iter().map(U256::from_u64).collect()
    }
    /// [`SmallCrt::reconstruct`] of the first `out.len()` coefficients, into `out`.
    #[doc(hidden)]
    pub fn reconstruct_into<R: AsRef<[u64]>>(&self, residues: &[R], out: &mut [u64]) {
        match self.garner.primes.len() {
            1 => self.reconstruct_fixed::<1>(residues, out),
            2 => self.reconstruct_fixed::<2>(residues, out),
            3 => self.reconstruct_fixed::<3>(residues, out),
            4 => self.reconstruct_fixed::<4>(residues, out),
            _ => {
                for (j, x) in out.iter_mut().enumerate() {
                    *x = self.reconstruct(residues, j);
                }
            }
        }
    }
    fn reconstruct_fixed<const K: usize>(&self, residues: &[impl AsRef<[u64]>], out: &mut [u64]) {
        let garner = self.garner.fixed::<K>();
        let columns = columns::<K>(residues);
        let prefixes: [(u64, u64); K] = core::array::from_fn(|i| self.prefixes_q[i]);
        let q = self.q;
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let done = crate::simd::small_crt(
            &columns,
            &crate::simd::CrtConstants {
                primes: garner.primes,
                prefixes: garner.prefixes,
                inverses: garner.inverses,
                half: garner.half,
                prefixes_q: prefixes,
                product_q: self.product_q,
                q,
            },
            out,
        );
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let done = 0;
        for (j, out) in out.iter_mut().enumerate().skip(done) {
            let (digits, negative) = garner.digits(&columns, j);
            let mut x = 0;
            for (v, (w, w_shoup)) in digits.iter().zip(&prefixes) {
                x = add_mod(x, shoup_mul(*v, *w, *w_shoup, q), q);
            }
            *out = crate::ct::select(negative, sub_mod(x, self.product_q, q), x);
        }
    }
    /// The canonical representative modulo $`q`$ of the centred integer whose residues modulo
    /// the primes are `residues[i][j]`, each in $`[0,p_i)`$.
    #[inline]
    #[doc(hidden)]
    pub fn reconstruct<R: AsRef<[u64]>>(&self, residues: &[R], j: usize) -> u64 {
        let mut digits = [0u64; 9];
        let negative = self.garner.digits(residues, j, &mut digits);
        let mut x = 0;
        for (v, (w, w_shoup)) in digits.iter().zip(&self.prefixes_q) {
            x = add_mod(x, shoup_mul(*v, *w, *w_shoup, self.q), self.q);
        }
        crate::ct::select(negative, sub_mod(x, self.product_q, self.q), x)
    }
}

/// The CRT for moduli $`q\ge2^{63}`$: [`Garner`]'s digits, then
/// $`\sum_jv_j(M_j\bmod q)<k2^{62}q<2^{66}q`$ (at most $`2^{322}`$, six limbs) reduced once
/// modulo $`q`$, less $`P\bmod q`$ for a centred value below zero: what the multi-limb
/// reference reconstruction returns, from a remainder of six limbs instead of up to nine and
/// without a multi-limb remainder per digit.
#[derive(Debug)]
#[doc(hidden)]
pub struct WideCrt {
    garner: Garner,
    /// $`M_j\bmod q`$.
    prefixes_q: Vec<U256>,
    /// $`P\bmod q`$.
    product_q: U256,
    /// The same constants in words when $`2^{63}\le q<2^{126}`$.
    native: Option<NativeTail>,
}
/// The sum $`\sum_jv_j(M_j\bmod q)`$ modulo $`2^{63}\le q<2^{126}`$ by Shoup products, one per
/// digit: the canonical value that the six-limb sum reduced once modulo $`q`$ gives.
#[derive(Debug)]
struct NativeTail {
    q: u128,
    /// $`M_j\bmod q`$ with Shoup constants.
    prefixes_q: Vec<(u128, u128)>,
    /// $`P\bmod q`$.
    product_q: u128,
}
impl WideCrt {
    /// The constants for a modulus $`q`$ and at most nine distinct primes $`p_i<2^{62}`$, with
    /// the native tail when `wide` is $`q`$'s context.
    #[doc(hidden)]
    pub fn new(q: &NonZero<U256>, primes: &[u64], wide: Option<&Mod128>) -> Self {
        let (garner, prefixes, product) = Garner::new(primes);
        let prefixes_q: Vec<U256> = prefixes.iter().map(|m| m.rem_vartime(q)).collect();
        let product_q = product.rem_vartime(q);
        let native = wide.map(|m| NativeTail {
            q: m.modulus(),
            prefixes_q: prefixes_q
                .iter()
                .map(|x| {
                    let v = int::low_u128(x);
                    (v, m.shoup(v))
                })
                .collect(),
            product_q: int::low_u128(&product_q),
        });
        Self {
            garner,
            prefixes_q,
            product_q,
            native,
        }
    }
    /// [`WideCrt::reconstruct`] of every coefficient, with the constants of one to four primes
    /// in arrays when $`q`$ has the native tail.
    #[doc(hidden)]
    pub fn reconstruct_all<R: AsRef<[u64]>>(
        &self,
        residues: &[R],
        q: &NonZero<U256>,
        small: Option<&Divisor64>,
    ) -> Vec<U256> {
        match (&self.native, self.garner.primes.len()) {
            (Some(_), 1..=4) => self
                .reconstruct_all_u128(residues, q, small)
                .into_iter()
                .map(U256::from_u128)
                .collect(),
            _ => (0..residues[0].as_ref().len())
                .map(|j| self.reconstruct(residues, j, q, small))
                .collect(),
        }
    }
    /// [`WideCrt::reconstruct_all`] as `u128`, for a modulus with the native tail
    /// ($`2^{63}\le q<2^{126}`$), whose polynomials keep two-word coefficients.
    #[doc(hidden)]
    pub fn reconstruct_all_u128<R: AsRef<[u64]>>(
        &self,
        residues: &[R],
        q: &NonZero<U256>,
        small: Option<&Divisor64>,
    ) -> Vec<u128> {
        match (&self.native, self.garner.primes.len()) {
            (Some(tail), 1) => self.reconstruct_fixed::<1>(tail, residues),
            (Some(tail), 2) => self.reconstruct_fixed::<2>(tail, residues),
            (Some(tail), 3) => self.reconstruct_fixed::<3>(tail, residues),
            (Some(tail), 4) => self.reconstruct_fixed::<4>(tail, residues),
            _ => (0..residues[0].as_ref().len())
                .map(|j| int::low_u128(&self.reconstruct(residues, j, q, small)))
                .collect(),
        }
    }
    fn reconstruct_fixed<const K: usize>(
        &self,
        tail: &NativeTail,
        residues: &[impl AsRef<[u64]>],
    ) -> Vec<u128> {
        let garner = self.garner.fixed::<K>();
        let columns = columns::<K>(residues);
        let prefixes: [(u128, u128); K] = core::array::from_fn(|i| tail.prefixes_q[i]);
        let q = tail.q;
        (0..columns[0].len())
            .map(|j| {
                let (digits, negative) = garner.digits(&columns, j);
                let mut x = 0u128;
                for (v, (m, m_shoup)) in digits.iter().zip(&prefixes) {
                    x = add_mod128(x, shoup_mul128_word(*v, *m, *m_shoup, q), q);
                }
                crate::ct::select(negative, sub_mod128(x, tail.product_q, q), x)
            })
            .collect()
    }
    /// The canonical representative modulo $`q`$ of the centred integer whose residues modulo
    /// the primes are `residues[i][j]`, each in $`[0,p_i)`$; `small` is $`q`$ as a divisor
    /// when $`q<2^{64}`$.
    #[inline]
    #[doc(hidden)]
    pub fn reconstruct<R: AsRef<[u64]>>(
        &self,
        residues: &[R],
        j: usize,
        q: &NonZero<U256>,
        small: Option<&Divisor64>,
    ) -> U256 {
        let mut digits = [0u64; 9];
        let negative = self.garner.digits(residues, j, &mut digits);
        if let Some(tail) = &self.native {
            let q = tail.q;
            let mut x = 0u128;
            for (v, (m, m_shoup)) in digits.iter().zip(&tail.prefixes_q) {
                x = add_mod128(x, shoup_mul128(u128::from(*v), *m, *m_shoup, q), q);
            }
            return U256::from_u128(crate::ct::select(
                negative,
                sub_mod128(x, tail.product_q, q),
                x,
            ));
        }
        let mut sum = U384::ZERO;
        for (v, m) in digits.iter().zip(&self.prefixes_q) {
            sum = sum.wrapping_add(
                &m.resize::<{ U384::LIMBS }>()
                    .wrapping_mul(&U64::from_u64(*v)),
            );
        }
        // `rem_vartime` is variable time in the divisor only, which is public.
        let r = match small {
            Some(divisor) => U256::from_u64(divisor.rem(&sum)),
            None => sum.rem_vartime(q),
        };
        crypto_bigint::ctutils::CtSelect::ct_select(
            &r,
            &r.sub_mod(&self.product_q, q),
            crypto_bigint::ctutils::Choice::from_u8_lsb(u8::from(negative)),
        )
    }
}

/// The CRT of a ring: native below $`2^{63}`$, six limbs above.
#[derive(Debug)]
#[doc(hidden)]
pub enum RingCrt {
    Small(SmallCrt),
    Wide(WideCrt),
}

/// Remainders of two-word values modulo an NTT prime $`p<2^{62}`$, by two Shoup products:
/// $`x_12^{64}+x_0\equiv x_1(2^{64}\bmod p)+x_0`$, where `shoup_mul` reduces each term from any
/// word.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct WordReducer {
    p: u64,
    /// $`2^{64}\bmod p`$ and its Shoup constant.
    c: u64,
    c_shoup: u64,
    /// The Shoup constant $`\lfloor2^{64}/p\rfloor`$ of the multiplier one.
    one_shoup: u64,
}
impl WordReducer {
    fn new(p: u64) -> Self {
        let c = ((1u128 << 64) % u128::from(p)) as u64;
        Self {
            p,
            c,
            c_shoup: shoup(c, p),
            one_shoup: shoup(1, p),
        }
    }
    /// The constants of the AVX-512 residues: $`p`$, $`2^{64}\bmod p`$ with its Shoup
    /// constant, the Shoup constant of one, and `q_mod_p`.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[doc(hidden)]
    pub fn constants(&self, q_mod_p: u64) -> crate::simd::ResidueConstants {
        crate::simd::ResidueConstants {
            p: self.p,
            c: self.c,
            c_shoup: self.c_shoup,
            one_shoup: self.one_shoup,
            q_mod_p,
        }
    }
    /// $`x\bmod p`$ for any $`x<2^{128}`$.
    #[inline(always)]
    #[doc(hidden)]
    pub fn reduce(&self, x: u128) -> u64 {
        let high = shoup_mul((x >> 64) as u64, self.c, self.c_shoup, self.p);
        let low = shoup_mul(x as u64, 1, self.one_shoup, self.p);
        add_mod(high, low, self.p)
    }
}

/// The transform domains of products, in the order in which a ring tries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum Backend {
    /// The primes of `IFMA_PRIMES`, with AVX-512 IFMA.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    Ifma,
    /// Primes below $`2^{31}/3`$ in lanes of 32 bits, with AVX2 or NEON.
    Lanes,
    /// The primes of `NTT_PRIMES`, with AVX-512 or in scalar code.
    Words,
}
impl Backend {
    /// All of them, in order.
    #[doc(hidden)]
    pub const ALL: &[Self] = &[
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Self::Ifma,
        Self::Lanes,
        Self::Words,
    ];
}

/// The transform domain of a ring with the exact way there and back.
#[derive(Debug)]
#[doc(hidden)]
pub enum Domain {
    /// Primes in lanes of 32 bits, for $`q<2^{126}`$.
    Lanes(Lanes),
    /// Primes in words.
    Words(Box<Words>),
}
impl Domain {
    /// The backend whose primes the transforms are over.
    #[doc(hidden)]
    pub fn backend(&self) -> Backend {
        match self {
            Self::Lanes(_) => Backend::Lanes,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Self::Words(words) if !words.ifma.is_empty() => Backend::Ifma,
            Self::Words(_) => Backend::Words,
        }
    }
}

/// Transforms, residues and CRT over primes in words: the first ones of `NTT_PRIMES` in
/// Montgomery form with $`R=2^{64}`$, or as many of `IFMA_PRIMES` with $`R=2^{52}`$.
#[derive(Debug)]
#[doc(hidden)]
pub struct Words {
    #[doc(hidden)]
    pub plans: Vec<NttPlan>,
    /// The IFMA tables of the plans over `IFMA_PRIMES`, through which transforms, products and
    /// inverses then go ([`crate::math::rns`]). Empty over `NTT_PRIMES`.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[doc(hidden)]
    pub ifma: Vec<crate::simd::IfmaPlan>,
    /// Native remainders of two-word values modulo each prime.
    #[doc(hidden)]
    pub reducers: Vec<WordReducer>,
    /// The primes as divisors.
    #[doc(hidden)]
    pub divisors: Vec<Divisor64>,
    /// $`q\bmod p_i`$ for each prime.
    #[doc(hidden)]
    pub q_mod_p: Vec<u64>,
    #[doc(hidden)]
    pub crt: RingCrt,
    /// The modulus when $`q<2^{64}`$.
    small: Option<u64>,
    /// Number of 64-bit words that canonical values can occupy.
    width: usize,
    /// The multi-limb reference CRT and its digit factors
    /// $`(p_0\cdots p_{i-1})^{-1}\bmod p_i`$, kept as a test oracle.
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub multi_limb: Crt,
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub inverses: Vec<u64>,
}

/// Validated ring and exact RNS context, shared by polynomial values.
///
/// Moduli lie in $`[2,2^{256})`$; degrees are powers of two from 64 to 1024. Coefficients are
/// stored as canonical representatives in $`[0,q)`$. Proof-parameter validation imposes the
/// stronger LNP22 restrictions separately.
#[derive(Debug)]
pub struct Ring {
    #[doc(hidden)]
    pub q: U256,
    #[doc(hidden)]
    pub nonzero: NonZero<U256>,
    /// $`\lfloor q/2\rfloor`$: canonical values above it are negative when centred.
    #[doc(hidden)]
    pub half: U256,
    /// The modulus as a divisor when $`q<2^{64}`$.
    #[doc(hidden)]
    pub small: Option<Divisor64>,
    /// The modulus when $`q<2^{63}`$, for additions in one word.
    #[doc(hidden)]
    pub word: Option<u64>,
    /// The modulus when $`q<2^{128}`$, for additions and sign tests in native arithmetic.
    #[doc(hidden)]
    pub narrow: Option<u128>,
    /// Native products, multipliers and CRT when $`2^{63}\le q<2^{126}`$.
    #[doc(hidden)]
    pub wide: Option<Mod128>,
    #[doc(hidden)]
    pub d: usize,
    rns_primes: usize,
    #[doc(hidden)]
    pub domain: Domain,
}
impl PartialEq for Ring {
    fn eq(&self, rhs: &Self) -> bool {
        self.q == rhs.q && self.d == rhs.d
    }
}
impl Eq for Ring {}

#[cfg(any(test, feature = "test-helpers"))]
fn basis<const C: usize>(prefixes: &[U576], product: &U576) -> Basis<C> {
    let product = product.resize::<C>();
    Basis {
        product,
        half: product.shr_vartime(1),
        prefixes: prefixes.iter().map(|x| x.resize::<C>()).collect(),
    }
}

/// The arithmetic in 32-bit lanes over as few primes, two or more, as let a sum hold [`NADDS`]
/// products: a coefficient is an integer of at most $`128d\lfloor q/2\rfloor^2`$ in magnitude,
/// and the CRT of the lanes takes integers up to $`\frac{49}{100}P`$. `None` from $`2^{126}`$ on
/// and where the kernels do not run.
fn lanes(q: &U256, d: usize, wide: Option<&Mod128>) -> Option<Lanes> {
    let half = q.shr_vartime(1).resize::<{ U576::LIMBS }>();
    let largest = half
        .wrapping_mul(&half)
        .wrapping_mul(&U576::from_u64((100 * NADDS * d) as u64));
    let mut limit = U576::from_u64(49);
    let last = Lanes::primes().into_iter().position(|p| {
        limit = limit.wrapping_mul(&U64::from_u64(p));
        limit >= largest
    })?;
    let count = (last + 1).max(2);
    match wide {
        Some(q) => Lanes::double(q, d, count),
        None => Lanes::new(int::to_u64(q).filter(|q| *q < 1 << 63)?, d, count),
    }
}

impl Words {
    /// For the primes `chosen` with primitive 2048-th roots, whose product exceeds the bound of
    /// [`Ring::with_modulus`].
    fn new(
        q: &U256,
        d: usize,
        chosen: &[(u64, u64)],
        wide: Option<&Mod128>,
    ) -> Result<Self, Error> {
        #[cfg(any(test, feature = "test-helpers"))]
        let (mut product, mut prefixes, mut inverses) = (U576::ONE, Vec::new(), Vec::new());
        let mut plans = Vec::new();
        let mut divisors = Vec::new();
        for (p, root) in chosen {
            let divisor = Divisor64::new(*p);
            #[cfg(any(test, feature = "test-helpers"))]
            {
                prefixes.push(product);
                inverses.push(pow_mod(divisor.rem(&product), p - 2, *p));
                product = product.wrapping_mul(&U64::from_u64(*p));
            }
            // A copy of the shared plan: an `Arc` here would cost a dependent load per value in
            // the product loops (about 1.4% of a Kyber verification, measured 2026-11-16).
            plans.push(
                NttPlan::shared(*p, d, pow_mod(*root, (1024 / d) as u64, *p))?
                    .as_ref()
                    .clone(),
            );
            divisors.push(divisor);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let ifma: Vec<crate::simd::IfmaPlan> = if plans[0].modulus() < 1 << 51 {
            plans
                .iter()
                .map(|plan| crate::simd::IfmaPlan::new(plan.clone()))
                .collect()
        } else {
            Vec::new()
        };
        let primes: Vec<u64> = plans.iter().map(|plan| plan.modulus()).collect();
        let small = int::to_u64(q);
        let crt = match small.filter(|q| *q < 1 << 63) {
            Some(q) => RingCrt::Small(SmallCrt::new(q, &primes)),
            None => {
                let q = NonZero::new(*q).expect("modulus at least two");
                RingCrt::Wide(WideCrt::new(&q, &primes, wide))
            }
        };
        Ok(Self {
            plans,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            ifma,
            reducers: primes.iter().map(|p| WordReducer::new(*p)).collect(),
            q_mod_p: divisors.iter().map(|p| p.rem(q)).collect(),
            divisors,
            crt,
            small,
            width: int::bits(&(q.wrapping_sub(&U256::ONE))).div_ceil(64).max(1) as usize,
            #[cfg(any(test, feature = "test-helpers"))]
            multi_limb: match prefixes.len() {
                ..=4 => Crt::Four(basis(&prefixes, &product)),
                5..=6 => Crt::Six(basis(&prefixes, &product)),
                _ => Crt::Nine(basis(&prefixes, &product)),
            },
            #[cfg(any(test, feature = "test-helpers"))]
            inverses,
        })
    }
    /// $`x\bmod p_i`$ for a canonical value, reading only the words that $`q`$ can occupy.
    #[inline]
    #[doc(hidden)]
    pub fn residue(&self, x: &U256, i: usize) -> u64 {
        let p = &self.divisors[i];
        match self.width {
            // q <= p_i: a canonical value is its own residue. The test reads `small`, since
            // q = 2^64 also takes one word.
            1 if self.small.is_some_and(|q| q <= p.value()) => int::low_u64(x),
            1 | 2 => self.reducers[i].reduce(int::low_u128(x)),
            3 => p.rem(&x.resize::<{ U192::LIMBS }>()),
            _ => p.rem(x),
        }
    }
}

impl Ring {
    /// Construct a ring from an `i128` modulus, as [`Ring::with_modulus`].
    pub fn new(q: i128, d: usize) -> Result<Arc<Self>, Error> {
        if q < 2 {
            return Err(Error::Parameter("ring modulus"));
        }
        Self::with_modulus(U256::from_u128(q as u128), d)
    }
    /// Construct a ring, choosing enough RNS primes for 128 accumulated products.
    ///
    /// Products are exact integers before their reduction modulo $`q`$, so the coefficients do
    /// not depend on the primes. The primes of `NTT_PRIMES` are taken in order until their
    /// product exceeds $`(q-1)^2\cdot d\cdot128`$, which nine primes do for every
    /// $`q<2^{256}`$. With the feature `simd` and a processor that has the instructions, a ring
    /// takes other primes instead: as many of 51 bits where AVX-512 IFMA runs and their product
    /// suffices, and primes below $`2^{31}/3`$ for $`q<2^{126}`$ where AVX2 or NEON runs.
    pub fn with_modulus(q: U256, d: usize) -> Result<Arc<Self>, Error> {
        let ring = Self::over(q, d, Backend::ALL)?;
        Ok(ring.expect("primes in words run everywhere"))
    }
    /// The ring over the first of `backends` that serves the modulus and runs here. Transforms
    /// of two rings mix only if both are over the same one, which `PartialEq` does not compare:
    /// outside the tests every ring takes [`Backend::ALL`], whose choice is the same throughout
    /// a process.
    #[doc(hidden)]
    pub fn over(q: U256, d: usize, backends: &[Backend]) -> Result<Option<Arc<Self>>, Error> {
        if q < U256::from_u8(2) {
            return Err(Error::Parameter("ring modulus"));
        }
        if !(64..=1024).contains(&d) || !d.is_power_of_two() {
            return Err(Error::Parameter("ring degree"));
        }
        // (q-1)^2 d 128 < 2^529 fits 576 bits.
        let qm1 = q.wrapping_sub(&U256::ONE).resize::<{ U576::LIMBS }>();
        let bound = qm1
            .wrapping_mul(&qm1)
            .wrapping_mul(&U576::from_u64((d * NADDS) as u64))
            .wrapping_add(&U576::ONE);
        let suffices = |primes: &[(u64, u64)]| {
            let product = primes.iter().fold(U576::ONE, |acc, (p, _)| {
                acc.wrapping_mul(&U64::from_u64(*p))
            });
            product > bound
        };
        let count = (1..=NTT_PRIMES.len())
            .find(|count| suffices(&NTT_PRIMES[..*count]))
            .ok_or(Error::Overflow)?;
        let wide = Mod128::new(&q);
        let mut domain = None;
        for backend in backends {
            domain = match backend {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Backend::Ifma => crate::simd::IFMA_PRIMES
                    .get(..count)
                    .filter(|primes| crate::simd::ifma() && suffices(primes))
                    .map(|primes| Words::new(&q, d, primes, wide.as_ref()))
                    .transpose()?
                    .map(|words| Domain::Words(Box::new(words))),
                Backend::Lanes => lanes(&q, d, wide.as_ref()).map(Domain::Lanes),
                Backend::Words => {
                    let words = Words::new(&q, d, &NTT_PRIMES[..count], wide.as_ref())?;
                    Some(Domain::Words(Box::new(words)))
                }
            };
            if domain.is_some() {
                break;
            }
        }
        Ok(domain.map(|domain| {
            Arc::new(Self {
                q,
                nonzero: NonZero::new(q).expect("modulus at least two"),
                half: q.shr_vartime(1),
                small: int::to_u64(&q).map(Divisor64::new),
                word: int::to_u64(&q).filter(|q| *q < 1 << 63),
                narrow: int::to_u128(&q),
                wide,
                d,
                rns_primes: count,
                domain,
            })
        }))
    }
    /// Test only: the ring of [`Ring::with_modulus`] over primes in words.
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub fn on_words(q: U256, d: usize) -> Arc<Self> {
        let backends = Backend::ALL.iter().copied();
        let backends: Vec<Backend> = backends.filter(|b| *b != Backend::Lanes).collect();
        Self::over(q, d, &backends)
            .unwrap()
            .expect("primes in words")
    }
    /// Test only: the arithmetic of a ring over primes in words.
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub fn words(&self) -> &Words {
        match &self.domain {
            Domain::Words(words) => words,
            Domain::Lanes(_) => panic!("a ring over primes in words"),
        }
    }
    /// Coefficient modulus.
    pub fn modulus(&self) -> U256 {
        self.q
    }
    /// Negacyclic degree.
    pub fn degree(&self) -> usize {
        self.d
    }
    /// Number of bits for a canonical coefficient in $`[0,q)`$.
    pub fn coefficient_bits(&self) -> u32 {
        int::bits(&self.q.wrapping_sub(&U256::ONE))
    }
    /// Number of primes of `NTT_PRIMES` that exact multiplication takes in this ring. The SIMD
    /// kernels may compute over others.
    pub fn rns_primes(&self) -> usize {
        self.rns_primes
    }

    /// The modulus as `i128`, for tests over moduli below $`2^{127}`$.
    #[cfg(any(test, feature = "test-helpers"))]
    #[doc(hidden)]
    pub fn modulus_i128(&self) -> i128 {
        int::to_u128(&self.q)
            .and_then(|q| i128::try_from(q).ok())
            .expect("test modulus below 2^127")
    }
    /// The canonical representative of an integer.
    #[doc(hidden)]
    pub fn reduce_i128(&self, x: i128) -> U256 {
        if let Some(divisor) = &self.small {
            let q = divisor.value();
            if cfg!(feature = "constant-time") {
                // The remainder of the magnitude by the reciprocal, and the sign by a mask: no
                // division instruction and no branch on x.
                let r = divisor.rem(&crypto_bigint::U128::from_u128(x.unsigned_abs()));
                return U256::from_u64(crate::ct::select(x < 0, crate::ct::neg(r, q), r));
            }
            // When both fit i64 the remainder is one hardware division, not a 128-bit one in
            // software. Both give the value in [0, q).
            if let (Ok(x), Ok(m)) = (i64::try_from(x), i64::try_from(q)) {
                return U256::from_u64(x.rem_euclid(m) as u64);
            }
            return U256::from_u64(x.rem_euclid(i128::from(q)) as u64);
        }
        let magnitude = U256::from_u128(x.unsigned_abs());
        let r = self.reduce(&magnitude);
        let negative = crypto_bigint::ctutils::Choice::from_u8_lsb(u8::from(x < 0));
        crypto_bigint::ctutils::CtSelect::ct_select(&r, &self.neg(&r), negative)
    }
    /// $`x\bmod q`$ for any 256-bit value. With the feature `constant-time` every value takes
    /// the remainder, whose time depends on the divisor only (the public modulus, crypto-bigint's
    /// `rem_vartime`): the shortcut for a value below $`q`$ would branch on it.
    #[inline]
    #[doc(hidden)]
    pub fn reduce(&self, x: &U256) -> U256 {
        if !cfg!(feature = "constant-time") && x.cmp_vartime(&self.q).is_lt() {
            *x
        } else {
            x.rem_vartime(&self.nonzero)
        }
    }
    /// The canonical representative of a signed value.
    #[inline]
    #[doc(hidden)]
    pub fn reduce_i256(&self, x: &I256) -> U256 {
        let (magnitude, negative) = x.abs_sign();
        let r = self.reduce(&magnitude);
        crypto_bigint::ctutils::CtSelect::ct_select(&r, &self.neg(&r), negative)
    }
    // Canonical inputs. Below 2^128 native arithmetic suffices; the sum can carry out of u128.
    #[inline]
    #[doc(hidden)]
    pub fn add(&self, a: &U256, b: &U256) -> U256 {
        if let Some(q) = self.word {
            return U256::from_u64(add_mod(int::low_u64(a), int::low_u64(b), q));
        }
        match self.narrow {
            Some(q) => {
                let (s, carry) = int::low_u128(a).overflowing_add(int::low_u128(b));
                U256::from_u128(crate::ct::select(carry | (s >= q), s.wrapping_sub(q), s))
            }
            None => a.add_mod(b, &self.nonzero),
        }
    }
    #[inline]
    #[doc(hidden)]
    pub fn sub(&self, a: &U256, b: &U256) -> U256 {
        if let Some(q) = self.word {
            return U256::from_u64(sub_mod(int::low_u64(a), int::low_u64(b), q));
        }
        match self.narrow {
            Some(q) => {
                let (d, borrow) = int::low_u128(a).overflowing_sub(int::low_u128(b));
                U256::from_u128(crate::ct::select(borrow, d.wrapping_add(q), d))
            }
            None => a.sub_mod(b, &self.nonzero),
        }
    }
    #[inline]
    #[doc(hidden)]
    pub fn neg(&self, a: &U256) -> U256 {
        if let Some(q) = self.word {
            return U256::from_u64(crate::ct::neg(int::low_u64(a), q));
        }
        match self.narrow {
            Some(q) => U256::from_u128(crate::ct::neg(int::low_u128(a), q)),
            None => a.neg_mod(&self.nonzero),
        }
    }
    #[inline]
    #[doc(hidden)]
    pub fn mul(&self, a: &U256, b: &U256) -> U256 {
        // Below 2^64 the native remainder is faster than a one-limb reciprocal.
        if let Some(q) = &self.small {
            let product = u128::from(int::low_u64(a)) * u128::from(int::low_u64(b));
            if cfg!(feature = "constant-time") {
                // The remainder by the reciprocal, not by a division instruction.
                return U256::from_u64(q.rem(&crypto_bigint::U128::from_u128(product)));
            }
            return U256::from_u64((product % u128::from(q.value())) as u64);
        }
        if let Some(m) = &self.wide {
            return U256::from_u128(m.mul(int::low_u128(a), int::low_u128(b)));
        }
        a.mul_mod_vartime(b, &self.nonzero)
    }
    /// Whether a canonical value is negative when centred in $`(-q/2,q/2]`$.
    #[inline]
    #[doc(hidden)]
    pub fn is_negative(&self, x: &U256) -> bool {
        match self.narrow {
            Some(q) => int::low_u128(x) > q >> 1,
            None => crypto_bigint::ctutils::CtGt::ct_gt(x, &self.half).to_bool(),
        }
    }
    /// Absolute value of the centred representative.
    #[inline]
    #[doc(hidden)]
    pub fn magnitude(&self, x: &U256) -> U256 {
        if let Some(q) = self.narrow {
            return U256::from_u128(crate::ct::magnitude(int::low_u128(x), q));
        }
        let negative = crypto_bigint::ctutils::CtGt::ct_gt(x, &self.half);
        crypto_bigint::ctutils::CtSelect::ct_select(x, &self.q.wrapping_sub(x), negative)
    }
    /// The centred representative, if it fits `i128`.
    #[inline]
    #[doc(hidden)]
    pub fn centred_i128(&self, x: &U256) -> Option<i128> {
        if let Some(q) = self.narrow {
            // Both magnitudes are at most q/2 < 2^127, so both conversions succeed.
            let v = int::low_u128(x);
            let magnitude = crate::ct::magnitude(v, q) as i128;
            let negative = v > q >> 1;
            return Some(crate::ct::select(
                negative,
                magnitude.wrapping_neg() as u128,
                magnitude as u128,
            ) as i128);
        }
        let magnitude = int::to_u128(&self.magnitude(x))?;
        // The sign by a selection, and a test of whether the value fits, which the values of a
        // proof, far below 2^127, always do.
        let negative = self.is_negative(x);
        let fits = magnitude <= i128::MAX as u128 + u128::from(negative);
        let value = crate::ct::select(negative, magnitude.wrapping_neg(), magnitude) as i128;
        fits.then_some(value)
    }
    /// The centred representative. Every one fits, since $`q/2<2^{255}`$.
    #[doc(hidden)]
    pub fn centred_i256(&self, x: &U256) -> I256 {
        let magnitude = *self.magnitude(x).as_int();
        let negative = crypto_bigint::ctutils::Choice::from_u8_lsb(u8::from(self.is_negative(x)));
        crypto_bigint::ctutils::CtSelect::ct_select(&magnitude, &magnitude.wrapping_neg(), negative)
    }
}

#[cfg(test)]
mod wide_tests;
