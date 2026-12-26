//! The shared base of Jali's proof systems: the arithmetic of the rings and their moduli, the
//! samplers and public streams, the transcript (the duplex sponge of
//! draft-irtf-cfrg-fiat-shamir-04 over SHAKE128), the bit codecs, and the kernels behind the
//! feature `simd`. The proof systems are the crates `jali-lnp`, `jali-labrador` and
//! `jali-rokoko`, and `jali` gathers them.
//!
//! The modules and items hidden from the documentation serve those crates: they are not part of
//! this crate's API and may change in any release.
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

pub mod codec;
#[doc(hidden)]
pub mod ct;
mod error;
#[doc(hidden)]
pub mod estimate;
// The duplex sponge and codecs of draft-irtf-cfrg-fiat-shamir-04, under the transcript.
#[doc(hidden)]
pub mod fiat_shamir;
pub mod math;
#[doc(hidden)]
pub mod par;
pub mod rand;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )
))]
#[doc(hidden)]
pub mod simd;
#[doc(hidden)]
pub mod sponge;
#[cfg(feature = "test-utils")]
pub mod test_utils;
#[cfg(test)]
mod test_words;
#[doc(hidden)]
pub mod transcript;
#[doc(hidden)]
pub mod vectorize;
#[doc(hidden)]
pub mod wipe;

pub use error::Error;

// The README's examples, compiled and run as doctests, so that CI checks them.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
