//! The Bernoulli trial of the base Gaussian sampler, decided from a 64-bit word when an integer
//! enclosure of the cutoff allows.
//!
//! **The trial.** A candidate of the sampler at width exponent $`t\ge1`$ is accepted when a
//! uniform 192-bit integer $`V`$ is below the cutoff $`C`$ that `reject::exp_negative` computes
//! for $`x=n/d`$, $`n=400(a^2-v^2)`$, $`d=2\cdot961\cdot4^t`$, that is
//! $`x=200(a-v)(a+v)/(961\cdot4^t)`$; the sampler's operands $`a`$ and $`v`$ are multiples of
//! its scale $`2^{t-1}`$ up to the offset, and $`t`$ is the width exponent itself. The argument
//! below needs only (A) $`|C-2^{192}e^{-x}|<2^{128}`$, which follows from how $`C`$ is
//! computed, for $`x<16`$ (the sampler's inputs have $`x\le5850/961`$). As
//! $`x_0=\lfloor2^{192}x\rfloor<2^{196}`$, it is halved $`s\le7`$ times, with floors, to
//! $`X\le2^{189}`$, so $`2^{192}y-1<X\le2^{192}y`$ for $`y=x/2^s`$. At most 80 Taylor terms at
//! $`X/2^{192}\le1/8`$ are summed, each floored term below the exact one by less than $`8/7`$
//! (the recurrence of step 4 below), and the series beyond them is below one unit; with one
//! unit for $`X`$ ($`e^{-y}`$ is 1-Lipschitz), the sum is within 94 units of
//! $`2^{192}e^{-y}`$. Each of the $`s`$ floored squarings at most doubles the error and adds 2,
//! so $`|C-2^{192}e^{-x}|\le2^7\cdot96-2=12286`$. (The function's own documentation states
//! $`2^{22}`$.)
//!
//! **The decision.** Write $`V=h2^{128}+l`$ with $`h<2^{64}`$ (bytes 16 to 23 of the uniform
//! value) and $`l<2^{128}`$. [`exp_bounds`] returns integers $`L\le2^{63}e^{-x}\le U`$. Then
//! - if $`h+2\le2L`$: $`V<(h+1)2^{128}\le L2^{129}-2^{128}\le2^{192}e^{-x}-2^{128}<C`$ by (A),
//!   so the exact test accepts;
//! - if $`h\ge2U+1`$: $`V\ge h2^{128}\ge U2^{129}+2^{128}\ge2^{192}e^{-x}+2^{128}>C`$ by (A),
//!   so the exact test rejects;
//! - otherwise the caller runs the exact test.
//!
//! The decisions therefore equal the exact test's whenever (A) holds. For $`h=\lfloor
//! C/2^{128}\rfloor`$ no decision is made: (A) and $`L2^{129}\le2^{192}e^{-x}`$ give
//! $`2L<C/2^{128}+1<h+2`$, and $`U2^{129}\ge2^{192}e^{-x}>C-2^{128}`$ gives $`2U\ge h`$.
//! Nothing is read from the stream here: the 24 uniform bytes are always read, so outputs
//! and consumption are those of the exact sampler.
//!
//! **The enclosure, by construction.** Every step below rounds towards the side of the bound it
//! computes and is monotone, so no error analysis of the result is needed:
//! 1. $`Z^\pm`$, the floor and ceiling of $`(a-v)(a+v)2^{60}/4^t`$, from the exact product.
//! 2. $`X^-=\lfloor Z^-K^-/2^{60}\rfloor\le x2^{64}\le\lceil Z^+K^+/2^{60}\rceil=X^+`$ with
//!    $`K^-=\lfloor200\cdot2^{64}/961\rfloor`$ and $`K^+=K^-+1`$ (961 does not divide
//!    $`200\cdot2^{64}`$).
//! 3. The least $`s\ge0`$ with $`X^+<2^{61+s}`$, and $`Y^-=\lfloor X^-/2^s\rfloor`$,
//!    $`Y^+=\lceil X^+/2^s\rceil`$: $`y=x/2^s\in[y^-,y^+]=[Y^-,Y^+]/2^{64}`$ with
//!    $`y^+\le1/8`$, and $`e^{-x}=(e^{-y})^{2^s}`$.
//! 4. Terms $`D_0=2^{63}`$, $`D_k=\lfloor D_{k-1}Y^-/(2^{64}k)\rfloor`$ for $`k\le5`$. With
//!    $`t_k=(y^-)^k/k!`$, $`\varepsilon_k=2^{63}t_k-D_k`$ satisfies $`\varepsilon_0=0`$ and
//!    $`\varepsilon_k=\varepsilon_{k-1}y^-/k+\mathrm{frac}(D_{k-1}y^-/k)\in[0,
//!    \varepsilon_{k-1}/8+1)`$, so $`0\le\varepsilon_k<8/7<2`$. Taylor's theorem with the
//!    Lagrange remainder gives $`S_5(y)\le e^{-y}\le S_4(y)`$ for $`y\ge0`$, where
//!    $`S_N(y)=\sum_{k\le N}(-1)^ky^k/k!`$. As $`2^{63}S_N(y^-)=\sum_{k\le N}(-1)^k(D_k+
//!    \varepsilon_k)`$ and there are three even and three odd $`k\le5`$, each
//!    $`\varepsilon_k<2`$:
//!    $`U_y=\sum_{k\le4}(-1)^kD_k+6\ge2^{63}e^{-y^-}`$ and
//!    $`\sum_{k\le5}(-1)^kD_k-6\le2^{63}e^{-y^-}`$. As $`e^{-y}`$ is 1-Lipschitz on
//!    $`y\ge0`$, $`L_y=\sum_{k\le5}(-1)^kD_k-6-\lceil(Y^+-Y^-)/2\rceil\le2^{63}e^{-y^+}`$.
//! 5. $`s`$ squarings, $`L\gets\lfloor L^2/2^{63}\rfloor`$ and
//!    $`U\gets\lceil U^2/2^{63}\rceil`$, keep $`L\le2^{63}(e^{-y})^{2^s}\le U`$.
//!
//! The sampler's inputs have $`x=50(1-c)(2K+1-c)/961`$ for sign 1 and $`x=50c(2K+c)/961`$ for
//! sign 0, with base sample $`K\le58`$ and $`c=u/2^{t-1}\in[0,1)`$, so $`x\le5850/961<6.09`$
//! (equality for base sample 58, sign 1 and offset 0) and $`s\le6`$; inputs outside the ranges
//! that the integer types cover give `None`, never a decision. The width $`U-L`$ only decides
//! how often the exact test runs (for $`2(U-L)+2`$ of the $`2^{64}`$ values of $`h`$), not
//! whether a decision is right. Five terms leave it below $`2^{44}`$ on the sampler's inputs,
//! so the exact test runs for fewer than $`2^{-19}`$ of them, and the series costs less than
//! the 13 terms that kept it below $`2^{12}`$.
//!
//! **In constant time.** The work above depends on the candidate (the number of squarings),
//! and so does whether the exact test runs: the window $`[2L-1,2U]`$ sits where the cutoff
//! is, so given the trial's outcome, which the sampler's loop shows, its frequency depends on
//! the candidate. With the feature `constant-time`, [`decide_ct`] takes the decision from the
//! top 128 bits $`H`$ of $`V`$ (bytes 8 to 23) and an enclosure $`L\le2^{127}e^{-x}\le U`$
//! from [`exp_bounds_ct`], by the same rule one scale up: it accepts when $`H+2\le2L`$ and
//! rejects when $`H\ge2U+1`$. The argument of the decision above, with $`2^{64}`$ in place of
//! $`2^{128}`$, shows these are the exact test's decisions whenever $`|C-2^{192}e^{-x}|<
//! 2^{64}`$, which the bound of 12286 gives. The window has $`2(U-L)+2<2^{19}`$ of the
//! $`2^{128}`$ values of $`H`$, so the exact test runs with probability below $`2^{-109}`$ per
//! candidate: the time of a trial does not depend on its candidate, except with that
//! probability. Outputs and the bytes read stay those of the exact sampler. The enclosure, by
//! construction, with every step rounding towards the side of its bound:
//! 1. $`W=(a-v)(a+v)`$ exactly, and $`Z^\pm`$, the floor and ceiling of $`W2^{123}/4^t`$, in
//!    range when $`W<32\cdot4^t`$ ($`x<6.66`$, above the sampler's 6.09).
//! 2. $`Y^-=\lfloor Z^-K^-/2^{135}\rfloor\le2^{116}x\le\lceil Z^+K^+/2^{135}\rceil=Y^+`$
//!    with $`K^-=\lfloor200\cdot2^{128}/961\rfloor`$ and $`K^+=K^-+1`$, so $`y=x/2^{12}`$
//!    lies in $`[Y^-,Y^+]/2^{128}`$, $`y<2^{-9.26}`$ and $`Y^+-Y^-\le2`$.
//! 3. Terms in two chains, the even and the odd ones: $`D_0=2^{127}`$,
//!    $`D_1=\lfloor Y^-/2\rfloor`$ and $`D_k=\lfloor D_{k-2}Q_k/2^{128}\rfloor`$ for
//!    $`2\le k\le11`$, with $`Q_k=\lfloor SR_k/2^{128}\rfloor`$,
//!    $`S=\lfloor(Y^-)^2/2^{128}\rfloor`$ and $`R_k=\lfloor2^{128}/(k(k-1))\rfloor`$. At
//!    $`y^-=Y^-/2^{128}`$, $`(y^-)^2/(k(k-1))\cdot2^{128}-3<Q_k\le(y^-)^2/(k(k-1))\cdot2^{128}`$,
//!    so $`\varepsilon_k=2^{127}t_k-D_k`$ satisfies $`0\le\varepsilon_k<\varepsilon_{k-2}
//!    (y^-)^2/(k(k-1))+2.5`$ and $`\varepsilon_k<2.51`$, and $`D_{11}=0`$.
//! 4. As in step 4 above, with a slack of 16 for six terms: $`U_y=\sum_{k\le10}(-1)^kD_k+16
//!    \ge2^{127}e^{-y}`$ and $`L_y=\sum_{k\le11}(-1)^kD_k-16-\lceil(Y^+-Y^-)/2\rceil\le
//!    2^{127}e^{-y}`$, of width $`w=U_y-L_y\le33`$.
//! 5. Twelve squarings $`L\gets\lfloor L^2/2^{127}\rfloor`$, and $`U=L+2^{12}(w+3)`$: the
//!    squarings $`\lceil U^2/2^{127}\rceil`$ of the upper bound, which need not run, would
//!    give a width $`w'\le2w+3`$ at each step, as $`(U^2-L^2)/2^{127}+2\le2w+w^2/2^{127}+2`$
//!    for a value at most $`2^{127}`$. So $`U-L<2^{18}`$.
//!
//! These are products of 64-bit halves, sums, shifts and comparisons turned into masks, with
//! no branch but the tests of $`t`$ and of the range (which every input of the sampler is
//! in). Tests check the result on every input of the sampler for $`t\le9`$ and on others up
//! to $`t=100`$: the exact cutoff within $`2^{23}`$ of the enclosure and a width below
//! $`2^{18}`$.

/// $`\lfloor200\cdot2^{64}/961\rfloor`$; 961 does not divide $`200\cdot2^{64}`$.
const K_LOW: u128 = (200 << 64) / 961;
const K_HIGH: u128 = K_LOW + 1;
/// The last Taylor term, odd so that the partial sums bracket the exponential.
const TERMS: u64 = 5;
/// $`2\cdot\lceil(\mathrm{TERMS}+1)/2\rceil`$: the rounding slack of the partial sums.
const SLACK: u128 = 6;

/// The squarings of [`cutoff_bounds_ct`], always all of them: $`y=x/2^{12}`$.
const SQUARINGS: u32 = 12;
/// The Taylor terms of [`cutoff_bounds_ct`], odd so that the partial sums bracket the
/// exponential.
const CT_TERMS: usize = 11;
/// The rounding slack of each partial sum of [`exp_bounds_ct`]: at most six terms, each below
/// the exact one by less than 2.51.
const CT_SLACK: u128 = 16;
/// $`\lfloor200\cdot2^{128}/961\rfloor`$, by long division in two steps.
const K128_LOW: u128 = {
    let n = 200u128 << 64;
    ((n / 961) << 64) + (((n % 961) << 64) / 961)
};
const K128_HIGH: u128 = K128_LOW + 1;
/// $`\lfloor2^{128}/(k(k-1))\rfloor`$ for $`2\le k\le`$ [`CT_TERMS`].
const RECIPROCALS: [u128; CT_TERMS + 1] = {
    let mut r = [0u128; CT_TERMS + 1];
    let mut k = 2;
    while k <= CT_TERMS {
        let d = (k * (k - 1)) as u128;
        r[k] = u128::MAX / d + (u128::MAX % d == d - 1) as u128;
        k += 1;
    }
    r
};

/// The full product of two 128-bit integers, `(low, high)`, from four products of 64-bit
/// halves.
#[inline(always)]
fn mul_wide(a: u128, b: u128) -> (u128, u128) {
    const LOW: u128 = u64::MAX as u128;
    let (a0, a1) = (a & LOW, a >> 64);
    let (b0, b1) = (b & LOW, b >> 64);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & LOW) + (p10 & LOW);
    (
        (p00 & LOW) | (mid << 64),
        p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64),
    )
}

/// $`\lfloor ab/2^{128}\rfloor`$.
#[inline(always)]
fn mul_hi(a: u128, b: u128) -> u128 {
    mul_wide(a, b).1
}

/// [`decide`] in constant time (the feature `constant-time`), from the top 128 bits `top` of the
/// uniform value and the enclosure of [`exp_bounds_ct`]: `Some(V < C)` unless `top` falls in a
/// window of fewer than $`2^{19}`$ of its $`2^{128}`$ values, or the inputs leave the range. No
/// branch on the inputs before the result. See the module documentation.
#[cfg(test)]
#[doc(hidden)]
pub fn decide_ct(a: u128, v: u128, t: u32, top: u128) -> Option<bool> {
    let (decided, accept) = decide_ct_parts(a, v, t, top);
    decided.then_some(accept)
}

/// [`decide_ct`] as two flags, whether the top bits decide (public) and the decision: an
/// `Option<bool>` keeps its tag in the bits of the decision itself, so that testing the tag would
/// read the secret.
#[doc(hidden)]
pub fn decide_ct_parts(a: u128, v: u128, t: u32, top: u128) -> (bool, bool) {
    let Some([lower, upper]) = exp_bounds_ct(a, v, t) else {
        return (false, false);
    };
    // H + 2 <= 2L, where 0 < L < 2^127.
    let accept = (lower != 0) & (top < (lower << 1).wrapping_sub(1));
    // H >= 2U + 1, never when 2U + 1 >= 2^128.
    let reject = (upper >> 127 == 0) & (top > upper << 1);
    // Whether the top bits decide (all but a window of probability below 2^-109): public, so
    // that the exact test's rare path is revealed and nothing else.
    (crate::ct::public_bool(accept | reject), accept)
}

/// $`[L,U]`$ with $`L\le2^{127}\exp(-200(a-v)(a+v)/(961\cdot4^t))\le U`$, $`0<L<2^{127}`$
/// and $`U-L<2^{18}`$, in a fixed sequence of operations, or `None` when $`(a-v)(a+v)\ge
/// 32\cdot4^t`$ (an exponent of 6.66 or more, the sampler's stay below 6.09), $`a<v`$ or
/// $`a+v\ge2^{128}`$, decided once, at the end.
#[doc(hidden)]
pub fn exp_bounds_ct(a: u128, v: u128, t: u32) -> Option<[u128; 2]> {
    if t > super::MAX_LOG_SIGMA {
        return None;
    }
    let (y_low, y_high, valid) = y_bounds_ct(a, v, t);
    // Terms at y_low in two chains, the even and the odd ones, each term from the one two
    // before it and y^2 / (k (k - 1)), whose products do not depend on each other.
    let square = mul_hi(y_low, y_low);
    let mut terms = [0u128; CT_TERMS + 1];
    terms[0] = 1 << 127;
    terms[1] = y_low >> 1;
    for k in 2..=CT_TERMS {
        terms[k] = mul_hi(terms[k - 2], mul_hi(square, RECIPROCALS[k]));
    }
    let even: u128 = terms.iter().step_by(2).sum();
    let odd: u128 = terms.iter().skip(1).step_by(2).sum();
    let sum = even - odd;
    let lipschitz = (y_high - y_low).div_ceil(2);
    let mut lower = sum - CT_SLACK - lipschitz;
    let width = terms[CT_TERMS] + 2 * CT_SLACK + lipschitz;
    for _ in 0..SQUARINGS {
        let (low, high) = mul_wide(lower, lower);
        lower = (high << 1) | (low >> 127);
    }
    let upper = lower + ((width + 3) << SQUARINGS);
    // Valid inputs never leave the range: the bit is public for the Memcheck check.
    crate::ct::public_bool(valid).then_some([lower, upper])
}

/// $`Y^-\le2^{116}x\le Y^+`$ with $`Y^+-Y^-\le2`$, and whether the inputs are in range
/// ($`a\ge v`$, $`a+v<2^{128}`$ and $`(a-v)(a+v)<32\cdot4^t`$, so $`x<6.66`$). Out of range,
/// both bounds are 0. No branch on `a` or `v`.
#[inline]
fn y_bounds_ct(a: u128, v: u128, t: u32) -> (u128, u128, bool) {
    let m = a.wrapping_sub(v);
    let (s, carry) = a.overflowing_add(v);
    let mut valid = (a >= v) & !carry;
    let (w_low, w_high) = mul_wide(m, s);
    // Z = W 2^123 / 4^t, below 2^128 in range. t is public.
    let twice = 2 * t;
    let (z_low, z_high) = if twice <= 123 {
        valid &= (w_high == 0) & (w_low >> (twice + 5) == 0);
        let z = w_low << (123 - twice);
        (z, z)
    } else {
        let shift = twice - 123;
        valid &= w_high >> shift == 0;
        let z = (w_low >> shift) | (w_high << (128 - shift));
        let inexact = w_low & ((1u128 << shift) - 1) != 0;
        let (z_up, overflow) = z.overflowing_add(u128::from(inexact));
        valid &= !overflow;
        (z, z_up)
    };
    let keep = 0u128.wrapping_sub(u128::from(valid));
    let (z_low, z_high) = (z_low & keep, z_high & keep);
    // Y = Z K / 2^135 with K = 200 2^128 / 961.
    let (_, high) = mul_wide(z_low, K128_LOW);
    let y_low = high >> 7;
    let (low, high) = mul_wide(z_high, K128_HIGH);
    let y_high = (high >> 7) + u128::from(((high & 127) | low) != 0);
    (y_low, y_high, valid)
}

/// `Some(V < C)` when the top word `high` of the uniform value decides the exact test, `None`
/// otherwise; for `a >= v`, the operands of the sampler. See the module documentation.
#[doc(hidden)]
pub fn decide(a: u128, v: u128, t: u32, high: u64) -> Option<bool> {
    let [lower, upper] = exp_bounds(a, v, t)?;
    let h = u128::from(high);
    if h + 2 <= 2 * lower {
        Some(true)
    } else if h > 2 * upper {
        Some(false)
    } else {
        None
    }
}

/// $`[L,U]`$ with $`L\le2^{63}\exp(-200(a-v)(a+v)/(961\cdot4^t))\le U`$, or `None` when
/// $`Z^+\ge2^{66}`$ (an exponent of more than about 13; the sampler's stay below 6.09) or an
/// intermediate would not fit. Then $`X^+<2^{68}`$, so at most seven squarings.
#[doc(hidden)]
pub fn exp_bounds(a: u128, v: u128, t: u32) -> Option<[u128; 2]> {
    let (x_low, x_high) = x_bounds(a, v, t)?;
    let s = (128 - x_high.leading_zeros()).saturating_sub(61);
    let y_low = x_low >> s;
    let y_high = x_high.div_ceil(1 << s);
    debug_assert!(y_low <= y_high && y_high <= 1 << 61);
    // Taylor terms at y_low; odd terms never exceed the even term before them.
    let y = y_low as u64;
    let mut term: u64 = 1 << 63;
    let (mut even, mut odd) = (u128::from(term), 0u128);
    for k in 1..=TERMS {
        term = ((u128::from(term) * u128::from(y)) >> 64) as u64 / k;
        if k % 2 == 0 {
            even += u128::from(term);
        } else {
            odd += u128::from(term);
        }
    }
    let odd_sum = even - odd;
    let mut upper = odd_sum + u128::from(term) + SLACK;
    let mut lower = odd_sum.checked_sub(SLACK + (y_high - y_low).div_ceil(2))?;
    for _ in 0..s {
        lower = (lower * lower) >> 63;
        upper = upper.checked_mul(upper)?.div_ceil(1 << 63);
    }
    Some([lower, upper])
}

/// Steps 1 and 2: $`X^-\le x2^{64}\le X^+`$, or `None` when $`Z^+\ge2^{66}`$ or an intermediate
/// would not fit.
#[inline]
fn x_bounds(a: u128, v: u128, t: u32) -> Option<(u128, u128)> {
    let (z_low, z_high) = scaled_square_difference(a.checked_sub(v)?, a.checked_add(v)?, t)?;
    if z_high >= 1 << 66 {
        return None;
    }
    let x_low = (z_low * K_LOW) >> 60;
    let x_high = (z_high * K_HIGH).div_ceil(1 << 60);
    Some((x_low, x_high))
}

/// $`\lfloor ms2^{60}/4^t\rfloor`$ and $`\lceil ms2^{60}/4^t\rceil`$, or `None` above
/// $`2^{127}`$.
fn scaled_square_difference(m: u128, s: u128, t: u32) -> Option<(u128, u128)> {
    let twice = 2 * t;
    match m.checked_mul(s) {
        Some(w) if twice <= 60 => {
            let z = w.checked_mul(1 << (60 - twice))?;
            Some((z, z))
        }
        Some(w) => {
            let shift = twice - 60;
            if shift >= 128 {
                return Some((0, u128::from(w != 0)));
            }
            let z = w >> shift;
            Some((z, z + u128::from(z << shift != w)))
        }
        None => {
            // The product needs more than 128 bits; t is then large (above 61 for sampler
            // inputs), so the quotient is a right shift.
            let w =
                crypto_bigint::U256::from_u128(m).wrapping_mul(&crypto_bigint::U256::from_u128(s));
            let shift = twice.checked_sub(60)?;
            let z = w.shr_vartime(shift);
            let low = crate::math::int::to_u128(&z).filter(|z| *z < 1 << 127)?;
            Some((low, low + u128::from(z.shl_vartime(shift) != w)))
        }
    }
}

#[cfg(test)]
mod step_tests;
