//! Exact arithmetic in $`\mathbb Z_q[X]/(X^d+1)`$.
mod constant;
mod containers;
#[doc(hidden)]
pub mod digits;
pub mod int;
pub mod iso;
#[doc(hidden)]
pub mod mod128;
pub mod moduli;
#[cfg(not(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )
)))]
mod no_lanes;
pub mod ntt;
mod poly;
mod ring;
mod rns;
#[doc(hidden)]
pub mod terms;
#[doc(hidden)]
pub mod ternary;

#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )
))]
#[doc(hidden)]
pub use crate::simd::Lanes;
#[doc(hidden)]
pub use constant::ConstantSum;
pub use containers::{PolyMat, PolyVec, SparsePolyMat, SparsePolyVec};
/// The 256-bit integer types of the coefficient and modulus API, from `crypto-bigint`.
pub use crypto_bigint::{I256, U256};
#[cfg(not(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )
)))]
#[doc(hidden)]
pub use no_lanes::Lanes;
#[doc(hidden)]
pub use poly::Coeffs;
pub use poly::Poly;
pub use ring::Ring;
#[doc(hidden)]
pub use ring::{Backend, SmallCrt};
pub use rns::{PolyNtt, RnsProduct};
