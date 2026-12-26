//! LNP22 (Lyubashevsky, Nguyen and Plançon, "Lattice-Based Zero-Knowledge Proofs and
//! Applications: Shorter, Simpler, and More General", CRYPTO 2022, ePrint 2022/284) in Rust:
//! ABDLOP commitments with compressed opening proofs, proofs of quadratic relations with
//! automorphisms, evaluation proofs, and the combined protocol with binary, exact Euclidean-norm
//! and approximate range proofs. A statement compiler turns relations over other polynomial
//! rings and moduli into those proofs, and an optional straight-line extractable mode adds
//! Katsumata's transform.
//!
//! Part of Jali, whose crate `jali` gathers the proof systems. This crate's README is its guide,
//! and `docs/protocol.md` and `docs/security.md` in the repository describe the protocol and its
//! guarantees.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod abdlop;
pub mod codec;
pub mod dcompress;
#[cfg(test)]
mod golden_tests;
#[cfg(feature = "serde")]
mod json;
pub mod lin;
mod linhc;
pub mod lnp;
pub mod params;
pub mod quad;
pub mod quad_eval;
pub mod quad_many;
pub mod statement;
pub mod tbox;
#[cfg(test)]
mod test_words;
#[cfg(test)]
mod wide_tests;

// The shared base, from `jali-core`, under the names the modules use.
#[cfg(test)]
use jali_core::fiat_shamir;
#[cfg(feature = "test-utils")]
pub use jali_core::test_utils;
pub use jali_core::{Error, math, rand};
use jali_core::{ct, par, sponge, transcript, wipe};
pub use lnp::{Prover, Verifier};

// The README's examples, compiled and run as doctests, so that CI checks them.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
