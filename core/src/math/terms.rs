//! Exact sums of products with fewer transforms: polynomials classified by shape, and sums of
//! transformed products reduced once per [`NADDS`] products.
//!
//! A product with a zero, scalar or monomial factor is computed in the coefficient domain
//! (`Poly::add_scaled_assign`, `Poly::add_monomial_product_assign`); other products are summed
//! as transformed products and reduced together. Every step is exact modulo $`q`$, as
//! [`Poly::mul`] and [`Poly::add`] are, so a sum computed this way is the canonical value that
//! a fold of `add` and `mul` returns, in whatever order its terms come.
use super::{Poly, PolyNtt, Ring, rns::LazySum};
use crate::{Error, math::moduli::NADDS};
use crypto_bigint::U256;
use std::sync::Arc;
use zeroize::Zeroize;

/// The shape of a polynomial for products: zero, a scalar $`c`$, a monomial $`cX^k`$ with
/// $`1\le k<d`$, or general. `Debug` prints nothing of it: the shape of a secret polynomial and
/// its coefficient are secret.
#[derive(Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum Shape {
    Zero,
    Scalar(U256),
    Monomial(usize, U256),
    General,
}
impl Shape {
    /// Classify the canonical coefficients of `p`, in variable time.
    #[doc(hidden)]
    pub fn of(p: &Poly) -> Self {
        match p.sole_nonzero() {
            None => Shape::General,
            Some(None) => Shape::Zero,
            Some(Some((0, c))) => Shape::Scalar(c),
            Some(Some((k, c))) => Shape::Monomial(k, c),
        }
    }
    /// The shape of a polynomial that may be secret: `General` with the feature
    /// `constant-time`, so that a product with it takes the transformed path whatever its
    /// coefficients, and [`Shape::of`] without. Either way the products have the same values.
    #[inline]
    #[doc(hidden)]
    pub fn of_secret(p: &Poly) -> Self {
        if cfg!(feature = "constant-time") {
            Shape::General
        } else {
            Shape::of(p)
        }
    }
    /// [`Shape::of_secret`] when `SECRET`, [`Shape::of`] otherwise.
    #[inline]
    #[doc(hidden)]
    pub fn of_maybe_secret<const SECRET: bool>(p: &Poly) -> Self {
        if SECRET {
            Shape::of_secret(p)
        } else {
            Shape::of(p)
        }
    }
    /// `out += self * x`, where `self` is the shape of a polynomial $`a`$: exact for every
    /// shape but `General`, which returns `false` and leaves `out` to the caller.
    #[doc(hidden)]
    pub fn add_product_to(&self, out: &mut Poly, x: &Poly) -> Result<bool, Error> {
        match self {
            Shape::Zero => {}
            Shape::Scalar(c) => out.add_scaled_assign(x, c)?,
            Shape::Monomial(k, c) => out.add_monomial_product_assign(x, *k, c)?,
            Shape::General => return Ok(false),
        }
        Ok(true)
    }
}
/// The shapes of secret vectors hold coefficients, so buffers of them are wiped like `Poly`'s.
impl Zeroize for Shape {
    fn zeroize(&mut self) {
        match self {
            Shape::Scalar(c) => c.zeroize(),
            Shape::Monomial(k, c) => {
                k.zeroize();
                c.zeroize();
            }
            Shape::Zero | Shape::General => {}
        }
    }
}

impl core::fmt::Debug for Shape {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Shape(..)")
    }
}

/// A polynomial classified once and, if general, transformed once, for repeated products.
/// `Debug` prints nothing of it, as for [`Shape`].
#[derive(Clone)]
#[doc(hidden)]
pub enum Term {
    Cheap(Shape),
    General(PolyNtt),
}
impl core::fmt::Debug for Term {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Term(..)")
    }
}
impl Term {
    #[doc(hidden)]
    pub fn new(p: &Poly) -> Self {
        match Shape::of(p) {
            Shape::General => Term::General(p.to_ntt()),
            shape => Term::Cheap(shape),
        }
    }
    /// [`Term::new`] for a polynomial that may be secret, after [`Shape::of_secret`]: always
    /// transformed with the feature `constant-time`.
    #[doc(hidden)]
    pub fn new_secret(p: &Poly) -> Self {
        match Shape::of_secret(p) {
            Shape::General => Term::General(p.to_ntt()),
            shape => Term::Cheap(shape),
        }
    }
}

/// Whether a loop over the products of a polynomial that may be secret skips it as zero: never
/// with the feature `constant-time` when `SECRET` (the products of a zero are zero), and when it
/// is zero otherwise.
#[inline]
#[doc(hidden)]
pub fn skips_zero<const SECRET: bool>(p: &Poly) -> bool {
    if SECRET && cfg!(feature = "constant-time") {
        false
    } else {
        p.is_zero()
    }
}

/// A sum of transformed products, reduced into a polynomial whenever [`NADDS`] products are
/// pending, so that every reduction is exact (`Ring::with_modulus` sizes the RNS for that). The
/// products are added as integers ([`LazySum`]).
#[doc(hidden)]
pub struct Accumulator {
    ring: Arc<Ring>,
    sum: Option<LazySum>,
}
impl Accumulator {
    #[doc(hidden)]
    pub fn new(ring: &Arc<Ring>) -> Self {
        Self {
            ring: ring.clone(),
            sum: None,
        }
    }
    /// Add $`ab`$ to the pending sum; when it already holds [`NADDS`] products, they are
    /// reduced and added to `spill` first.
    #[doc(hidden)]
    pub fn mac(&mut self, a: &PolyNtt, b: &PolyNtt, spill: &mut Poly) -> Result<(), Error> {
        if let Some(full) = self.sum.take_if(|sum| sum.count() == NADDS) {
            spill.add_assign(&full.reduce()?)?;
        }
        let sum = self.sum.get_or_insert_with(|| LazySum::new(&self.ring));
        sum.mac(a, b)
    }
    /// Reduce the pending products, if any, and add them to `out`.
    #[doc(hidden)]
    pub fn finish_into(&mut self, out: &mut Poly) -> Result<(), Error> {
        if let Some(sum) = self.sum.take() {
            out.add_assign(&sum.reduce()?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
