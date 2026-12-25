#![doc = include_str!("../README.md")]
// Without the `simd` feature, or off x86-64 and AArch64, no unsafe code is compiled at all. With
// it, the one module `simd` holds the kernels and is the only place allowed unsafe code.
#![cfg_attr(
    not(all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )
    )),
    forbid(unsafe_code)
)]
#![cfg_attr(
    all(
        feature = "simd",
        any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )
    ),
    deny(unsafe_code)
)]
#![deny(missing_docs)]
// The proof systems are features (`lnp`, `labrador`, `rokoko`). Without some of them, parts of
// the shared modules serve none of those compiled.
#![cfg_attr(
    not(all(feature = "lnp", feature = "labrador", feature = "rokoko")),
    allow(dead_code, unused_imports)
)]

#[cfg(feature = "lnp")]
pub mod abdlop;
pub mod codec;
mod ct;
#[cfg(feature = "lnp")]
pub mod dcompress;
mod error;
#[cfg(feature = "labrador")]
pub mod labrador;
#[cfg(feature = "rokoko")]
pub mod rokoko;
// The duplex sponge and codecs of draft-irtf-cfrg-fiat-shamir-04, under the transcript.
mod fiat_shamir;
#[cfg(all(test, feature = "lnp"))]
mod golden_tests;
#[cfg(all(feature = "serde", feature = "lnp"))]
mod json;
#[cfg(feature = "lnp")]
pub mod lin;
#[cfg(feature = "lnp")]
mod linhc;
#[cfg(feature = "lnp")]
pub mod lnp;
pub mod math;
mod par;
#[cfg(feature = "lnp")]
pub mod params;
#[cfg(feature = "lnp")]
pub mod quad;
#[cfg(feature = "lnp")]
pub mod quad_eval;
#[cfg(feature = "lnp")]
pub mod quad_many;
pub mod rand;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )
))]
mod simd;
mod sponge;
#[cfg(feature = "lnp")]
pub mod statement;
#[cfg(feature = "lnp")]
pub mod tbox;
#[cfg(feature = "test-utils")]
pub mod test_utils;
#[cfg(test)]
mod test_words;
mod transcript;
mod vectorize;
#[cfg(all(test, feature = "lnp"))]
mod wide_tests;
mod wipe;

pub use error::Error;
#[cfg(feature = "lnp")]
pub use lnp::{Prover, Verifier};
