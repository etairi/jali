//! The field $`\mathbb F=\mathbb Z_q[Y]/(Y^2-3)`$ of $`q^2`$ elements, and its diagonal copy in
//! $`\mathcal R_q`$.
//!
//! In the slot representation of [`super::ring`] every slot is an element of $`\mathbb F`$, so
//! [`embed`] (every slot equal) is an injective ring homomorphism $`\mathbb F\to\mathcal R_q`$,
//! [`slot`] reads slot $`j`$, and the conjugation fixes the image of [`embed`]. The sumcheck
//! draws its challenges from this image and maps ring elements to $`\mathbb F`$ through the
//! slots.
use super::ring::{D, Q, SLOTS, add, inv, mul, neg, reduce_product, sub};
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// An element $`c_0+c_1Y`$ of $`\mathbb F`$, with $`c_0,c_1\in[0,q)`$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct F2 {
    pub(crate) c0: u64,
    pub(crate) c1: u64,
}

impl F2 {
    pub(crate) const ZERO: Self = Self { c0: 0, c1: 0 };
    pub(crate) const ONE: Self = Self { c0: 1, c1: 0 };

    pub(crate) const fn new(c0: u64, c1: u64) -> Self {
        Self { c0, c1 }
    }

    /// The element $`x\in\mathbb Z_q`$.
    pub(crate) const fn from_base(x: u64) -> Self {
        Self { c0: x, c1: 0 }
    }

    pub(crate) fn is_zero(self) -> bool {
        self.c0 == 0 && self.c1 == 0
    }

    /// The inverse, $`(c_0-c_1Y)/(c_0^2-3c_1^2)`$; zero maps to zero. The norm vanishes only at
    /// zero, as 3 is a non-residue.
    pub(crate) fn inv(self) -> Self {
        let n = super::ring::reduce128(
            self.c0 as u128 * self.c0 as u128 + 3 * (Q - self.c1) as u128 * self.c1 as u128,
        );
        let ni = inv(n);
        Self {
            c0: mul(self.c0, ni),
            c1: mul(neg(self.c1), ni),
        }
    }

    /// $`1-x`$.
    pub(crate) fn one_minus(self) -> Self {
        Self {
            c0: sub(1, self.c0),
            c1: neg(self.c1),
        }
    }

    /// The product by $`x\in\mathbb Z_q`$.
    #[inline(always)]
    pub(crate) fn mul_base(self, x: u64) -> Self {
        Self {
            c0: mul(self.c0, x),
            c1: mul(self.c1, x),
        }
    }

    /// The conjugate $`c_0-c_1Y`$: the Frobenius $`x\mapsto x^q`$, as 3 is a non-residue.
    pub(crate) fn conj(self) -> Self {
        Self {
            c0: self.c0,
            c1: neg(self.c1),
        }
    }
}

impl Add for F2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self {
            c0: add(self.c0, o.c0),
            c1: add(self.c1, o.c1),
        }
    }
}

impl Sub for F2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self {
            c0: sub(self.c0, o.c0),
            c1: sub(self.c1, o.c1),
        }
    }
}

impl Neg for F2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            c0: neg(self.c0),
            c1: neg(self.c1),
        }
    }
}

impl Mul for F2 {
    type Output = Self;
    /// $`(a_0b_0+3a_1b_1)+(a_0b_1+a_1b_0)Y`$.
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        let p11 = self.c1 as u128 * o.c1 as u128;
        Self {
            c0: reduce_product(self.c0 as u128 * o.c0 as u128 + 3 * p11),
            c1: reduce_product(self.c0 as u128 * o.c1 as u128 + self.c1 as u128 * o.c0 as u128),
        }
    }
}

impl AddAssign for F2 {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl SubAssign for F2 {
    #[inline(always)]
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

impl MulAssign for F2 {
    #[inline(always)]
    fn mul_assign(&mut self, o: Self) {
        *self = *self * o;
    }
}

/// Slot $`j`$ of a slot vector.
#[inline(always)]
pub(crate) fn slot(a: &[u64], j: usize) -> F2 {
    F2 {
        c0: a[j],
        c1: a[SLOTS + j],
    }
}

/// Set slot $`j`$ of a slot vector.
#[inline(always)]
pub(crate) fn set_slot(a: &mut [u64], j: usize, f: F2) {
    a[j] = f.c0;
    a[SLOTS + j] = f.c1;
}

/// The ring element with every slot equal to `f`, into `out`.
pub(crate) fn embed(f: F2, out: &mut [u64]) {
    debug_assert_eq!(out.len(), D);
    out[..SLOTS].fill(f.c0);
    out[SLOTS..].fill(f.c1);
}

/// The ring element with every slot equal to `f`.
pub(crate) fn embedded(f: F2) -> [u64; D] {
    let mut out = [0u64; D];
    embed(f, &mut out);
    out
}

/// `a` times the embedding of `f`, into `out`.
pub(crate) fn mul_embedded(a: &[u64], f: F2, out: &mut [u64]) {
    debug_assert!(a.len() == D && out.len() == D);
    // The same residues, by the IFMA kernel where it runs.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::rokoko_mul_scalar(a, f.c0, f.c1, out) {
        return;
    }
    for j in 0..SLOTS {
        set_slot(out, j, slot(a, j) * f);
    }
}

/// `a` times the embedding of `f`, in place.
pub(crate) fn mul_embedded_assign(a: &mut [u64], f: F2) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        let x: [u64; D] = a[..D].try_into().expect("an element");
        if crate::simd::rokoko_mul_scalar(&x, f.c0, f.c1, a) {
            return;
        }
    }
    for j in 0..SLOTS {
        let v = slot(a, j) * f;
        set_slot(a, j, v);
    }
}

/// Whether every slot of `a` is equal, so that `a` is in the image of [`embed`], and the element
/// if so.
pub(crate) fn as_embedded(a: &[u64]) -> Option<F2> {
    let f = slot(a, 0);
    (1..SLOTS).all(|j| slot(a, j) == f).then_some(f)
}

#[cfg(test)]
mod tests {
    use super::super::ring::{conj_slots, mul_slots, tests::TestRng};
    use super::*;

    /// The product by an embedded field element (the IFMA kernel where it runs) is the
    /// slot-wise product, at edge values too.
    #[test]
    fn products_by_field_elements_are_slot_wise() {
        let mut rng = TestRng(73);
        for t in 0..50 {
            let a: [u64; D] = std::array::from_fn(|i| match (t, i % 3) {
                (0, _) => Q - 1,
                (1, 0) => 0,
                _ => rng.residue(),
            });
            let f = if t == 0 {
                F2::new(Q - 1, Q - 1)
            } else {
                random(&mut rng)
            };
            let mut out = [0u64; D];
            mul_embedded(&a, f, &mut out);
            let mut b = a;
            mul_embedded_assign(&mut b, f);
            assert_eq!(b, out);
            for j in 0..SLOTS {
                assert_eq!(slot(&out, j), slot(&a, j) * f, "t={t} j={j}");
            }
        }
    }

    fn random(rng: &mut TestRng) -> F2 {
        F2::new(rng.residue(), rng.residue())
    }

    #[test]
    fn field_axioms_and_inverse() {
        let mut rng = TestRng(10);
        for _ in 0..1000 {
            let (a, b, c) = (random(&mut rng), random(&mut rng), random(&mut rng));
            assert_eq!(a * (b + c), a * b + a * c);
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!(a * b, b * a);
            assert_eq!(a - a, F2::ZERO);
            assert_eq!(a + (-a), F2::ZERO);
            if !a.is_zero() {
                assert_eq!(a * a.inv(), F2::ONE);
            }
            assert_eq!(a.one_minus() + a, F2::ONE);
        }
        // Y^2 = 3.
        let y = F2::new(0, 1);
        assert_eq!(y * y, F2::from_base(3));
        assert_eq!(F2::ZERO.inv(), F2::ZERO);
    }

    #[test]
    fn embedding_is_a_ring_homomorphism_fixed_by_conjugation() {
        let mut rng = TestRng(11);
        for _ in 0..100 {
            let (a, b) = (random(&mut rng), random(&mut rng));
            let (ea, eb) = (embedded(a), embedded(b));
            let mut p = [0u64; D];
            mul_slots(&ea, &eb, &mut p);
            assert_eq!(p, embedded(a * b));
            assert_eq!(as_embedded(&p), Some(a * b));
            let mut c = [0u64; D];
            conj_slots(&ea, &mut c);
            assert_eq!(c, ea);
            // Multiplying by an embedded element is the ring product.
            let x: Vec<u64> = rng.poly();
            let mut want = [0u64; D];
            mul_slots(&x, &ea, &mut want);
            let mut got = [0u64; D];
            mul_embedded(&x, a, &mut got);
            assert_eq!(got, want);
        }
    }
}
