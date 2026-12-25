//! Conditional subtractions and selections on machine words, for the arithmetic of values that
//! may be secret.
//!
//! On x86, x86-64 and AArch64 with the feature `constant-time` they are conditional moves from
//! the `cmov` crate, inline `cmov` and `csel` instructions that the compiler cannot turn into
//! branches. On x86-64 its cmov conversion turned the plain conditional subtractions of the
//! scalar NTT into branches on the transformed coefficients (rustc 1.100 on an AMD EPYC,
//! without AVX-512). On AArch64 the plain comparisons compiled to `csel` in the assembly of an
//! Apple M4 build, but to branches in a Linux build for the generic AArch64 target (rustc 1.100,
//! Memcheck in CI, 2026-12-01): the conditional subtractions of the scalar NTT's reductions and
//! butterflies. Elsewhere they are the plain comparisons, which the compiler compiles as it sees
//! fit.

use cmov::Cmov;

/// Whether the selections go through the `cmov` crate.
const CMOV: bool = cfg!(all(
    feature = "constant-time",
    any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64"
    )
));

/// The words of the arithmetic: `u64` and `u128`.
#[doc(hidden)]
pub trait Word: Copy + Cmov + PartialOrd {
    fn overflowing_sub_word(self, rhs: Self) -> (Self, bool);
    fn wrapping_add_word(self, rhs: Self) -> Self;
    fn wrapping_sub_word(self, rhs: Self) -> Self;
    fn is_nonzero(self) -> bool;
    fn half(self) -> Self;
}
macro_rules! word {
    ($t:ty) => {
        impl Word for $t {
            #[inline(always)]
            fn overflowing_sub_word(self, rhs: Self) -> (Self, bool) {
                self.overflowing_sub(rhs)
            }
            #[inline(always)]
            fn wrapping_add_word(self, rhs: Self) -> Self {
                self.wrapping_add(rhs)
            }
            #[inline(always)]
            fn wrapping_sub_word(self, rhs: Self) -> Self {
                self.wrapping_sub(rhs)
            }
            #[inline(always)]
            fn is_nonzero(self) -> bool {
                self != 0
            }
            #[inline(always)]
            fn half(self) -> Self {
                self >> 1
            }
        }
    };
}
word!(u64);
word!(u128);

/// `yes` when `condition`, `no` otherwise.
#[inline(always)]
#[doc(hidden)]
pub fn select<T: Word>(condition: bool, yes: T, no: T) -> T {
    if CMOV {
        let mut out = no;
        out.cmovnz(&yes, u8::from(condition));
        out
    } else if condition {
        yes
    } else {
        no
    }
}

/// $`x-m`$ when $`x\ge m`$, $`x`$ otherwise.
#[inline(always)]
#[doc(hidden)]
pub fn csub<T: Word>(x: T, m: T) -> T {
    if CMOV {
        let (difference, below) = x.overflowing_sub_word(m);
        let mut out = difference;
        out.cmovnz(&x, u8::from(below));
        out
    } else if x >= m {
        x.wrapping_sub_word(m)
    } else {
        x
    }
}

/// $`(a-b)\bmod q`$ for $`a,b<q`$.
#[inline(always)]
#[doc(hidden)]
pub fn sub_mod<T: Word>(a: T, b: T, q: T) -> T {
    let (difference, below) = a.overflowing_sub_word(b);
    select(below, difference.wrapping_add_word(q), difference)
}

/// $`-x\bmod q`$ for a canonical $`x`$.
#[inline(always)]
#[doc(hidden)]
pub fn neg<T: Word>(x: T, q: T) -> T {
    let zero = x.wrapping_sub_word(x);
    select(x.is_nonzero(), q.wrapping_sub_word(x), zero)
}

/// The absolute value of the centred representative of a canonical $`x`$, in $`[0,q/2]`$.
#[inline(always)]
#[doc(hidden)]
pub fn magnitude<T: Word>(x: T, q: T) -> T {
    select(x > q.half(), q.wrapping_sub_word(x), x)
}

/// Whether the number with the digits `digits` exceeds the one with the digits `bound`, both
/// in the same mixed radix, least significant first. Every digit is compared, by masks, where a
/// comparison from the top would stop at the first digit that differs: this is the sign of a
/// centred CRT value, whose digits are secret when the value is.
#[inline(always)]
#[doc(hidden)]
pub fn digits_above(digits: &[u64], bound: &[u64]) -> bool {
    let (mut above, mut equal) = (0u64, u64::MAX);
    for (&v, &b) in digits.iter().zip(bound).rev() {
        above |= equal & 0u64.wrapping_sub(u64::from(v > b));
        equal &= 0u64.wrapping_sub(u64::from(v == b));
    }
    above != 0
}

/// The largest of `values`, 0 for none. With the feature `constant-time` by selections, where
/// `Iterator::max` compiled to branches on the values (rustc 1.100 on x86-64, found by Memcheck).
#[inline]
#[doc(hidden)]
pub fn max_of(values: impl Iterator<Item = u128>) -> u128 {
    if cfg!(feature = "constant-time") {
        values.fold(0, |max, m| select(m > max, m, max))
    } else {
        values.max().unwrap_or(0)
    }
}

/// Arm's data-independent timing (DIT) while it lives, with the feature `constant-time`: a guard
/// of side-channel-toolkit, which sets DIT where the processor has it, follows it with a
/// speculation barrier, and restores the previous value when dropped. The architecture promises
/// that the time of the arithmetic, the conditional selects and the loads and stores of the
/// code above does not depend on their data only while DIT is set. DIT belongs to a thread, so
/// the tasks of `crate::par` make their own. Without the feature it holds nothing.
#[must_use = "DIT is set only while the scope lives"]
#[doc(hidden)]
pub struct DitScope {
    #[cfg(feature = "constant-time")]
    _guard: side_channel_toolkit::dit::DitGuard,
}

/// A [`DitScope`] to the end of the caller's scope.
#[inline]
#[doc(hidden)]
pub fn dit() -> DitScope {
    DitScope {
        #[cfg(feature = "constant-time")]
        _guard: side_channel_toolkit::dit::DitGuard::new(),
    }
}

/// `a > b` for 256-bit values, without a branch (`PartialOrd` tests the `Ordering` it computes,
/// which compiled to a branch on secret values, Memcheck with rustc 1.100).
#[inline(always)]
#[doc(hidden)]
pub fn gt(a: &crypto_bigint::U256, b: &crypto_bigint::U256) -> bool {
    crypto_bigint::ctutils::CtGt::ct_gt(a, b).to_bool()
}

/// `a < b` for 256-bit values, without a branch ([`gt`]).
#[inline(always)]
#[doc(hidden)]
pub fn lt(a: &crypto_bigint::U256, b: &crypto_bigint::U256) -> bool {
    crypto_bigint::ctutils::CtLt::ct_lt(a, b).to_bool()
}

/// `b`, marked public for Memcheck's constant-time check (feature `ctgrind`): a decision that
/// the protocol reveals by design (whether a rejection-sampling attempt is accepted, the verdict
/// of a check, a challenge). Without the feature, `b` itself.
#[inline(always)]
#[doc(hidden)]
pub fn public_bool(b: bool) -> bool {
    #[cfg(feature = "ctgrind")]
    {
        side_channel_toolkit::ctgrind::declassify(b)
    }
    #[cfg(not(feature = "ctgrind"))]
    {
        b
    }
}

/// Marks `x` public for Memcheck's constant-time check (feature `ctgrind`): values that the
/// protocol reveals by design (a Fiat–Shamir challenge, a response that passed the rejection
/// tests). Without the feature, nothing.
#[inline(always)]
#[allow(unused_variables)]
#[doc(hidden)]
pub fn public<T: Plain + ?Sized>(x: &mut T) {
    #[cfg(feature = "ctgrind")]
    side_channel_toolkit::ctgrind::public(x);
}

/// The types of [`public`]: side-channel-toolkit's `Plain`, and every type without the feature.
#[cfg(feature = "ctgrind")]
#[doc(hidden)]
pub use side_channel_toolkit::ctgrind::Plain;

/// The types of [`public`]: side-channel-toolkit's `Plain`, and every type without the feature.
#[cfg(not(feature = "ctgrind"))]
#[doc(hidden)]
pub trait Plain {}
#[cfg(not(feature = "ctgrind"))]
impl<T: ?Sized> Plain for T {}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the feature `constant-time` a scope sets DIT where the processor has it, and the
    /// value before it comes back after it. Without the feature nothing changes.
    #[cfg(feature = "constant-time")]
    #[test]
    fn dit_scopes_set_and_restore_dit() {
        use side_channel_toolkit::dit::{is_enabled, is_supported};
        let before = is_enabled();
        {
            let _dit = dit();
            assert_eq!(is_enabled(), before || is_supported());
        }
        assert_eq!(is_enabled(), before);
    }

    /// The helpers equal their definitions on edge values of both widths.
    #[test]
    fn helpers_equal_their_definitions() {
        for q in [2u64, 3, 13, 1 << 40, (1 << 62) - 57, (1 << 63) - 25] {
            let values = [0, 1, q / 2, q / 2 + 1, q - 2, q - 1, q, q + 1, 2 * q - 1];
            for &x in &values {
                assert_eq!(csub(x, q), if x >= q { x - q } else { x });
                assert_eq!(select(x & 1 == 1, x, q), if x & 1 == 1 { x } else { q });
                if x < q {
                    assert_eq!(neg(x, q), if x == 0 { 0 } else { q - x });
                    assert_eq!(magnitude(x, q), if x > q >> 1 { q - x } else { x });
                    for &y in values.iter().filter(|y| **y < q) {
                        assert_eq!(sub_mod(x, y, q), if x >= y { x - y } else { x + (q - y) });
                    }
                }
            }
            let q = u128::from(q) << 60 | 1;
            for x in [0u128, 1, q / 2, q / 2 + 1, q - 1, q, 2 * q - 1] {
                assert_eq!(csub(x, q), if x >= q { x - q } else { x });
                if x < q {
                    assert_eq!(neg(x, q), if x == 0 { 0 } else { q - x });
                    assert_eq!(magnitude(x, q), if x > q >> 1 { q - x } else { x });
                    assert_eq!(
                        sub_mod(x, q - 1, q),
                        if x >= q - 1 { x - (q - 1) } else { x + 1 }
                    );
                }
            }
        }
    }

    /// `digits_above` equals the comparison from the most significant digit that stops at the
    /// first difference, and `max_of` equals `Iterator::max`, on every vector of digits from a
    /// small alphabet that holds the edge values, for one to four digits.
    #[test]
    fn digit_comparison_and_maximum_equal_their_definitions() {
        fn reference(digits: &[u64], bound: &[u64]) -> bool {
            for (v, b) in digits.iter().zip(bound).rev() {
                if v != b {
                    return v > b;
                }
            }
            false
        }
        let alphabet = [0u64, 1, 2, u64::MAX - 1, u64::MAX];
        for len in 1..=4usize {
            let count = alphabet.len().pow(len as u32);
            let vector = |mut i: usize| -> Vec<u64> {
                (0..len)
                    .map(|_| {
                        let d = alphabet[i % alphabet.len()];
                        i /= alphabet.len();
                        d
                    })
                    .collect()
            };
            for a in 0..count {
                let digits = vector(a);
                for b in 0..count {
                    let bound = vector(b);
                    assert_eq!(digits_above(&digits, &bound), reference(&digits, &bound));
                }
                let wide: Vec<u128> = digits.iter().map(|&d| u128::from(d) << 64 | 7).collect();
                assert_eq!(
                    max_of(wide.iter().copied()),
                    wide.iter().copied().max().unwrap_or(0)
                );
            }
        }
        assert_eq!(max_of(core::iter::empty()), 0);
    }
}
