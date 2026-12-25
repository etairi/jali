//! Exact arithmetic in $`\mathbb Z_q[X]/(X^d+1)`$.
mod constant;
mod containers;
pub mod int;
pub mod iso;
pub(crate) mod mod128;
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
pub(crate) mod terms;
pub(crate) mod ternary;

#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )
))]
pub(crate) use crate::simd::Lanes;
pub(crate) use constant::ConstantSum;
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
pub(crate) use no_lanes::Lanes;
pub(crate) use poly::Coeffs;
pub use poly::Poly;
pub use ring::Ring;
pub(crate) use ring::{Backend, SmallCrt};
pub use rns::{PolyNtt, RnsProduct};
