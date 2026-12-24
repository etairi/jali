//! The crate's only `unsafe` code, behind the `simd` feature on x86-64 and on AArch64: kernels
//! for vector instructions (AVX-512 and AVX2, NEON) and for BMI1 and BMI2, which the other
//! modules call through the safe functions and types here, chosen at run time on processors
//! that have the instructions. A kernel returns what the scalar code that it replaces returns,
//! or serves a ring whose products are exact in any transform domain, and the tests compare
//! them all, so proofs do not depend on the processor or the feature. Setting the environment
//! variable `JALI_SCALAR`, to any value, keeps the scalar code everywhere.
#![allow(unsafe_code)]

#[cfg(target_arch = "x86_64")]
mod bytes_avx512;
#[cfg(target_arch = "x86_64")]
mod ifma;
#[cfg(target_arch = "x86_64")]
mod keccak_bmi;
#[cfg(target_arch = "x86_64")]
mod lanes;
#[cfg(target_arch = "x86_64")]
mod modular_avx512;
#[cfg(target_arch = "x86_64")]
mod ntt_avx512;
#[cfg(target_arch = "x86_64")]
mod rns_avx512;
#[cfg(all(test, target_arch = "x86_64"))]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

mod ntt32;

#[cfg(target_arch = "x86_64")]
pub(crate) use ifma::{IFMA_PRIMES, IfmaPlan};
#[cfg(target_arch = "x86_64")]
pub(crate) use modular_avx512::CrtConstants;
pub(crate) use ntt32::Lanes;
#[cfg(target_arch = "x86_64")]
pub(crate) use rns_avx512::ResidueConstants;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::*;

use std::sync::OnceLock;

/// Whether `JALI_SCALAR` is set, read once per process.
fn scalar_forced() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("JALI_SCALAR").is_some())
}
