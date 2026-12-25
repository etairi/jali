//! Rejection sampling with exact moments, 192-bit fixed-point exponentials and 256-bit coins.
//! The exponential's absolute error is bounded conservatively by $`2^{-170}`$ on nonnegative
//! rational inputs (`docs/security.md` derives 198 units of $`2^{-192}`$ below 256, and
//! `bernoulli` 12286 below 16). Probabilities below $`e^{-256}`$ round to zero.
//!
//! **Timing.** With the feature `constant-time` the exponential runs a fixed number of steps:
//! eleven conditional halvings, 79 Taylor terms (a term after the first zero one is zero) and
//! eleven conditional squarings, selected by masks, with the same value as the loops of the
//! variable-time form for every input (test `exponentials_agree`). Its divisions have public
//! divisors (the variance, the term index), for which `crypto-bigint`'s division is constant
//! time in the dividend. [`accept`] compares without a branch on a secret in every build and
//! decides once, at the end. The moments' overflow checks never fail on valid inputs.
use crate::Error;
use crypto_bigint::{
    CheckedAdd, I256, I512, NonZero, U256, U512, U1024,
    ctutils::{Choice, CtGt, CtLt, CtSelect},
};

/// Bytes of a rejection coin: a uniform integer in $`[0,2^{256})`$, little-endian ([`coin`]).
///
/// [`accept`] resolves an acceptance probability to $`2^{-256}`$, below the error of its
/// 192-bit exponentials, so the coin adds at most $`2^{-256}`$ to it. A coin of 128 bits would
/// move every acceptance probability by up to $`2^{-128}`$, and an accepted response's law by up
/// to $`2^{-128}`$ divided by the test's acceptance rate.
pub const COIN_BYTES: usize = 32;

/// The coin that `bytes` encode: the integer they give little-endian, uniform in
/// $`[0,2^{256})`$ when the bytes are uniform.
pub fn coin(bytes: &[u8; COIN_BYTES]) -> U256 {
    U256::from_le_slice(bytes)
}

/// Rejection policies of LNP22 Fig. 1–2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Standard rejection, Rej_1.
    Standard,
    /// Rej_2: reject negative inner products before the standard test.
    Rej2,
    /// Bimodal acceptance. The caller MUST randomly flip the displacement first.
    Bimodal,
}

/// A Gaussian variance $`\sigma^2`$ as the exact fraction `numerator / denominator`.
///
/// Rejection sampling reproduces the target Gaussian only if it uses the variance the mask was
/// sampled with. The sampler's variance is fractional, so rounding it to an integer distorts the
/// distribution of accepted responses in a way that depends on the secret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variance {
    /// Numerator, nonzero.
    pub numerator: U256,
    /// Denominator, nonzero.
    pub denominator: u64,
}

impl Variance {
    /// The variance $`\sigma^2=961\cdot4^t/400`$ of the width $`\sigma=1.55\cdot2^t`$ that
    /// [`gaussian`](super::gaussian) samples at. It is never an integer. The sampler's fast
    /// Bernoulli decisions (`bernoulli`) are built for exactly this fraction; a test ties them.
    // Inline: the Gaussian sampler, generic and so compiled in the crates that use it, calls it
    // for every sample.
    #[inline]
    pub fn gaussian(t: u32) -> Result<Self, Error> {
        if t > super::MAX_LOG_SIGMA {
            return Err(Error::Parameter("Gaussian dimensions"));
        }
        Ok(Self {
            numerator: U256::from(961u16).shl_vartime(2 * t),
            denominator: 400,
        })
    }
}

/// Exact dot product and displacement squared norm, with checked accumulation.
pub fn moments(z: &[i128], v: &[i128]) -> Result<(I256, U256), Error> {
    if z.len() != v.len() {
        return Err(Error::Dimension);
    }
    let mut dot = I256::ZERO;
    let mut norm = U256::ZERO;
    // Overflow, which the inputs of a proof never reach, is gathered in a flag rather than
    // tested by a branch on each secret term.
    let mut ok = crypto_bigint::ctutils::Choice::TRUE;
    for (z, v) in z.iter().zip(v) {
        let product = I256::from(*z).checked_mul(&I256::from(*v));
        ok &= product.is_some();
        let product = product.unwrap_or(I256::ZERO);
        let sum = dot.checked_add(&product);
        ok &= sum.is_some();
        dot = sum.unwrap_or(I256::ZERO);
        let v = U256::from(v.unsigned_abs());
        let sum = norm.checked_add(&v.wrapping_mul(&v));
        ok &= sum.is_some();
        norm = sum.unwrap_or(U256::ZERO);
    }
    if !crate::ct::public_bool(ok.to_bool()) {
        return Err(Error::Overflow);
    }
    Ok((dot, norm))
}

fn div(a: U512, b: U512) -> U512 {
    a.div_rem_vartime(&NonZero::new(b).expect("positive denominator"))
        .0
}

/// Compute $`\lfloor2^{192}e^{-n/d}\rfloor`$ up to at most $`2^{22}`$ rounding units.
/// Inputs are bounded to 256 bits, while all intermediate products use 512 bits.
pub fn exp_negative(numerator: U256, denominator: U256) -> Result<U256, Error> {
    if denominator == U256::ZERO {
        return Err(Error::Parameter("exponential denominator"));
    }
    Ok(exp_impl(numerator.resize(), denominator.resize()).resize())
}

/// The most halvings of [`exp_impl`]: an input below $`2^8d`$ gives $`x<2^{200}`$, which eleven
/// halvings bring to at most $`2^{189}`$.
const HALVINGS: u32 = 11;

/// $`\lfloor2^{192}e^{-n/d}\rfloor`$ up to the error of the module documentation, in constant
/// time with the feature `constant-time` ([`exp_impl_ct`]), in variable time otherwise
/// ([`exp_impl_vartime`]), with the same value.
fn exp_impl(n: U512, d: U512) -> U512 {
    if cfg!(feature = "constant-time") {
        exp_impl_ct(n, d)
    } else {
        exp_impl_vartime(n, d)
    }
}

/// [`exp_impl_vartime`] in a fixed number of steps (module documentation, "Timing"): the input
/// at or above $`2^8d`$ is replaced by $`2^8d-1`$ and the result by 0, the halvings and squarings
/// are selected by masks, and the Taylor series runs to its last term.
fn exp_impl_ct(n: U512, d: U512) -> U512 {
    let scale = U512::ONE.shl_vartime(192);
    let limit = d.shl_vartime(8);
    let zero = n.ct_lt(&limit).not();
    let n = n.ct_select(&limit.wrapping_sub(&U512::ONE), zero);
    let mut x = div(n.shl_vartime(192), d);
    let threshold = scale.shr_vartime(3);
    let mut squarings = 0u32;
    for _ in 0..HALVINGS {
        let more = x.ct_gt(&threshold);
        x = x.ct_select(&x.shr_vartime(1), more);
        squarings += u32::from(more.to_u8());
    }
    let mut sum = scale;
    let mut term = scale;
    for k in 1..80u64 {
        term = div(term.wrapping_mul(&x).shr_vartime(192), U512::from(k));
        if k % 2 == 1 {
            sum = sum.wrapping_sub(&term);
        } else {
            sum = sum.wrapping_add(&term);
        }
    }
    for i in 0..HALVINGS {
        let square = sum.wrapping_mul(&sum).shr_vartime(192);
        sum = sum.ct_select(&square, Choice::from_u32_lt(i, squarings));
    }
    sum.ct_select(&U512::ZERO, zero)
}

/// The exponential with loops that stop as early as the input allows.
fn exp_impl_vartime(n: U512, d: U512) -> U512 {
    let scale = U512::ONE.shl_vartime(192);
    if n >= d.shl_vartime(8) {
        return U512::ZERO;
    }
    let mut x = div(n.shl_vartime(192), d);
    let mut squarings = 0;
    while x > scale.shr_vartime(3) {
        x = x.shr_vartime(1);
        squarings += 1;
    }
    let mut sum = scale;
    let mut term = scale;
    for k in 1..80u64 {
        term = div(term.wrapping_mul(&x).shr_vartime(192), U512::from(k));
        if k % 2 == 1 {
            sum = sum.wrapping_sub(&term);
        } else {
            sum = sum.wrapping_add(&term);
        }
        if term == U512::ZERO {
            break;
        }
    }
    for _ in 0..squarings {
        sum = sum.wrapping_mul(&sum).shr_vartime(192);
    }
    sum
}

/// Decide acceptance from exact moments, the exact variance, $`\mathrm{round}(M2^{128})`$,
/// and a uniform 256-bit coin $`u`$ ([`coin`]). Rejects constants outside $`1\le M<2^{16}`$.
///
/// Let $`p`$ be the policy's acceptance probability, with its exponentials computed by the
/// same 192-bit fixed-point algorithm as [`exp_negative`], on moments scaled to 512 bits. The
/// test accepts exactly when $`u\le2^{256}p`$, comparing exact integer products (below
/// $`2^{785}`$), so with probability
/// $`\min(1,(\lfloor2^{256}p\rfloor+1)/2^{256})`$, within $`2^{-256}`$ of $`\min(1,p)`$: the
/// exponentials' error is the only other approximation.
///
/// The bimodal comparison is rearranged into nonpositive exponentials, avoiding cosh
/// overflow.
pub fn accept(
    policy: Policy,
    dot: I256,
    norm: U256,
    variance: Variance,
    m_scaled: U256,
    u: U256,
) -> Result<bool, Error> {
    if variance.numerator == U256::ZERO
        || variance.denominator == 0
        || m_scaled < U256::ONE.shl_vartime(128)
        || m_scaled >= U256::ONE.shl_vartime(144)
    {
        return Err(Error::Parameter("rejection variance or M"));
    }
    // Rej_2 rejects a negative inner product. The test below runs all the same, and the
    // decision combines both without a branch.
    let rej2_rejects =
        Choice::from_u8_eq(u8::from(policy == Policy::Rej2), 1).and(dot.is_negative());
    // With s² = n/d every exponent x/s² equals (x·d)/n, so scale the moments by d and use n as
    // the variance. The scaled moments stay below 2^320 and the exponent numerators below 2^321
    // in absolute value; exp_impl returns zero before shifting any input of at least 2^8 times
    // its denominator.
    let den = U512::from(variance.denominator);
    let norm = norm.resize::<{ U512::LIMBS }>().wrapping_mul(&den);
    let dot = dot.resize::<{ U512::LIMBS }>().wrapping_mul(den.as_int());
    let variance = variance.numerator.resize::<{ U512::LIMBS }>();
    // u·M·2^128 < 2^400. The exponentials are at most 2^192 and the bimodal denominator at most
    // 2^193, so no product below reaches 2^785.
    let lhs = m_scaled.resize::<{ U1024::LIMBS }>().wrapping_mul(&u);
    let d = variance.shl_vartime(1);
    let wide = |x: U512| x.resize::<{ U1024::LIMBS }>();
    if matches!(policy, Policy::Standard | Policy::Rej2) {
        // p = exp(numerator/d)/M, with numerator = norm - 2dot.
        let numerator = norm
            .as_int()
            .wrapping_sub(&dot.wrapping_mul(&I512::from(2i64)));
        let exp = wide(exp_impl(numerator.abs(), d));
        let negative = numerator.is_negative();
        // p = (exp/2^192)/M: u/2^256 <= p iff u·M·2^128 <= exp·2^192.
        let below = exp.shl_vartime(192).ct_lt(&lhs).not();
        // p = 2^192/(exp·M): u/2^256 <= p iff u·M·2^128·exp <= 2^576.
        let above = U1024::ONE
            .shl_vartime(576)
            .ct_lt(&lhs.wrapping_mul(&exp))
            .not();
        let accepted = select_choice(above, below, negative);
        // The decision of rejection sampling: public by design.
        return Ok(crate::ct::public_bool(
            accepted.and(rej2_rejects.not()).to_bool(),
        ));
    }
    // p = 2exp(norm/(2s²))/(M(exp(dot/s²)+exp(-dot/s²))). Factor out exp(|dot|/s²):
    // p = 2exp((norm - 2|dot|)/(2s²))/(M(1 + exp(-2|dot|/s²))).
    let absdot = dot.abs();
    let numerator = norm.as_int().wrapping_sub(absdot.shl_vartime(1).as_int());
    let exp = wide(exp_impl(numerator.abs(), d));
    // 2^192(1 + exp(-2|dot|/s²)), at most 2^193.
    let denominator = wide(U512::ONE.shl_vartime(192))
        .wrapping_add(&wide(exp_impl(absdot.shl_vartime(1), variance)));
    let lhs = lhs.wrapping_mul(&denominator);
    let negative = numerator.is_negative();
    // p = 2exp/(M·denominator): u/2^256 <= p iff u·M·2^128·denominator <= exp·2^385.
    let below = exp.shl_vartime(385).ct_lt(&lhs).not();
    // p = 2^385/(exp·M·denominator): u/2^256 <= p iff u·M·2^128·denominator·exp <= 2^769.
    let above = U1024::ONE
        .shl_vartime(769)
        .ct_lt(&lhs.wrapping_mul(&exp))
        .not();
    Ok(crate::ct::public_bool(
        select_choice(above, below, negative).to_bool(),
    ))
}

/// `b` where `c` holds and `a` elsewhere, without a branch.
fn select_choice(a: Choice, b: Choice, c: Choice) -> Choice {
    c.and(b).or(c.not().and(a))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic stream of 64-bit words for the tests (xorshift).
    struct Words(u64);
    impl Words {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn u512(&mut self, bits: u32) -> U512 {
            let mut x = U512::ZERO;
            for _ in 0..8 {
                x = x.shl_vartime(64).wrapping_add(&U512::from_u64(self.next()));
            }
            x.shr_vartime(512 - bits)
        }
    }

    /// The constant-time exponential equals the variable-time one: random inputs over every
    /// magnitude of `n / d`, and the edges (zero, the cut-off at 2^8 d and next to it, and the
    /// inputs that sit on a halving threshold, `n 2^192 / d = 2^189 2^j`).
    #[test]
    fn exponentials_agree() {
        let mut w = Words(0x5eed_0e8b_1a2c_3d4f);
        let mut cases: Vec<(U512, U512)> = Vec::new();
        for _ in 0..3000 {
            let bits = 1 + (w.next() % 258) as u32;
            let d = w.u512(bits).wrapping_add(&U512::ONE);
            let bits = 1 + (w.next() % 270) as u32;
            let n = w.u512(bits);
            cases.push((n, d));
            // Exponents near every scale below 2^8.
            let k = (w.next() % 12) as u32;
            let n = d.shl_vartime(k).wrapping_add(&w.u512(64));
            cases.push((n, d));
        }
        for d in [
            U512::ONE,
            U512::from_u64(961 * 800),
            U512::ONE.shl_vartime(200),
        ] {
            let limit = d.shl_vartime(8);
            for n in [
                U512::ZERO,
                U512::ONE,
                limit.wrapping_sub(&U512::ONE),
                limit,
                limit.wrapping_add(&U512::ONE),
            ] {
                cases.push((n, d));
            }
            for j in 0..12u32 {
                // n 2^192 / d = 2^(189 + j) exactly when d divides n 2^192.
                let n = d.shl_vartime(j).shr_vartime(3);
                cases.push((n, d));
                cases.push((n.wrapping_add(&U512::ONE), d));
            }
        }
        for (n, d) in cases {
            assert_eq!(exp_impl_ct(n, d), exp_impl_vartime(n, d), "n {n} d {d}");
        }
    }

    /// The test as it was written before the decisions went through masks, with its early
    /// returns: the reference of `accept_agrees_with_its_reference`.
    fn accept_reference(
        policy: Policy,
        dot: I256,
        norm: U256,
        variance: Variance,
        m_scaled: U256,
        u: U256,
    ) -> bool {
        if policy == Policy::Rej2 && bool::from(dot.is_negative()) {
            return false;
        }
        let den = U512::from(variance.denominator);
        let norm = norm.resize::<{ U512::LIMBS }>().wrapping_mul(&den);
        let dot = dot.resize::<{ U512::LIMBS }>().wrapping_mul(den.as_int());
        let variance = variance.numerator.resize::<{ U512::LIMBS }>();
        let lhs = m_scaled.resize::<{ U1024::LIMBS }>().wrapping_mul(&u);
        let d = variance.shl_vartime(1);
        let wide = |x: U512| x.resize::<{ U1024::LIMBS }>();
        if matches!(policy, Policy::Standard | Policy::Rej2) {
            let numerator = norm
                .as_int()
                .wrapping_sub(&dot.wrapping_mul(&I512::from(2i64)));
            let exp = wide(exp_impl_vartime(numerator.abs(), d));
            return if bool::from(numerator.is_negative()) {
                lhs <= exp.shl_vartime(192)
            } else {
                lhs.wrapping_mul(&exp) <= U1024::ONE.shl_vartime(576)
            };
        }
        let absdot = dot.abs();
        let numerator = norm.as_int().wrapping_sub(absdot.shl_vartime(1).as_int());
        let exp = wide(exp_impl_vartime(numerator.abs(), d));
        let denominator = wide(U512::ONE.shl_vartime(192))
            .wrapping_add(&wide(exp_impl_vartime(absdot.shl_vartime(1), variance)));
        let lhs = lhs.wrapping_mul(&denominator);
        if bool::from(numerator.is_negative()) {
            lhs <= exp.shl_vartime(385)
        } else {
            lhs.wrapping_mul(&exp) <= U1024::ONE.shl_vartime(769)
        }
    }

    /// `accept` decides as its reference, for every policy, on random moments of every sign
    /// and size relative to the variance, with coins near the threshold and anywhere.
    #[test]
    fn accept_agrees_with_its_reference() {
        let mut w = Words(0x0acc_e97a_2b3c_4d5e);
        let mut decided = [0u32; 2];
        for i in 0..4000 {
            let t = 1 + (w.next() % 40) as u32;
            let variance = Variance::gaussian(t).unwrap();
            let scale = 2 * t + 4 + (w.next() % 12) as u32;
            let norm = U256::from_u128(u128::from(w.next())).shl_vartime(scale.min(120));
            let shift = (scale + (w.next() % 3) as u32).min(120);
            let dot_abs = U256::from_u128(u128::from(w.next())).shl_vartime(shift);
            let dot = if w.next() & 1 == 0 {
                *dot_abs.as_int()
            } else {
                dot_abs.as_int().wrapping_neg()
            };
            let shift = w.next() % 64;
            let m_scaled = U256::ONE
                .shl_vartime(128)
                .wrapping_add(&U256::from_u64(w.next() >> shift));
            let u = U256::from_le_slice(&core::array::from_fn::<u8, 32, _>(|_| w.next() as u8));
            for policy in [Policy::Standard, Policy::Rej2, Policy::Bimodal] {
                let got = accept(policy, dot, norm, variance, m_scaled, u).unwrap();
                let want = accept_reference(policy, dot, norm, variance, m_scaled, u);
                assert_eq!(got, want, "case {i} policy {policy:?}");
                decided[usize::from(got)] += 1;
            }
        }
        // Both outcomes occur, so the comparison is not vacuous.
        assert!(decided[0] > 100 && decided[1] > 100, "{decided:?}");
    }
}
