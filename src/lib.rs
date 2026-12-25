#![doc = include_str!("../README.md")]
// The facade holds no code of its own: the proof systems and their base are its dependencies,
// `jali-core`, `jali-lnp`, `jali-labrador` and `jali-rokoko`, each behind its feature.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(not(feature = "lnp"))]
pub use jali_core::codec;
#[cfg(feature = "test-utils")]
pub use jali_core::test_utils;
pub use jali_core::{Error, math, rand};
#[cfg(feature = "labrador")]
#[doc(inline)]
pub use jali_labrador as labrador;
#[cfg(feature = "lnp")]
pub use jali_lnp::{
    Prover, Verifier, abdlop, codec, dcompress, lin, lnp, params, quad, quad_eval, quad_many,
    statement, tbox,
};
#[cfg(feature = "rokoko")]
#[doc(inline)]
pub use jali_rokoko as rokoko;
