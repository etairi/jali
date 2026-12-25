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
#[cfg(target_arch = "x86_64")]
mod rokoko_avx512;
#[cfg(target_arch = "x86_64")]
mod rokoko_ifma;
#[cfg(target_arch = "aarch64")]
mod rokoko_neon;
#[cfg(all(test, target_arch = "x86_64"))]
mod tests;
#[cfg(target_arch = "x86_64")]
mod x86;

mod ntt32;

#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub use ifma::{IFMA_PRIMES, IfmaPlan};
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub use modular_avx512::CrtConstants;
#[doc(hidden)]
pub use ntt32::Lanes;
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub use rns_avx512::ResidueConstants;
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub use x86::*;

use std::sync::OnceLock;

/// Whether `JALI_SCALAR` is set, read once per process.
fn scalar_forced() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("JALI_SCALAR").is_some())
}

/// RoKoko: the ternary projection with the NEON kernel, as the x86 `rokoko_project`: `Some` if
/// the kernel ran, `None` where `JALI_SCALAR` is set or the shapes do not fit.
#[cfg(target_arch = "aarch64")]
#[doc(hidden)]
pub fn rokoko_project(
    sel: &[u16],
    rows: usize,
    cols: usize,
    data: &[i32],
    offsets: &[usize],
    stride: usize,
) -> Option<Vec<i32>> {
    if scalar_forced() || cols == 0 || cols % 16 != 0 || sel.len() != cols / 16 * rows * 4 {
        return None;
    }
    let reach = (cols - 1).checked_mul(stride)?.checked_add(16)?;
    let fits = offsets
        .iter()
        .all(|&o| o.checked_add(reach).is_some_and(|e| e <= data.len()));
    if !fits || sel.iter().any(|&v| v >= rokoko_neon::SELECTIONS) {
        return None;
    }
    let mut out = vec![0i32; offsets.len() * rows * 16];
    // SAFETY: NEON is part of the aarch64 baseline, and the selections, shapes and offsets are
    // checked here as the kernel requires.
    unsafe { rokoko_neon::project(sel, rows, cols, data, offsets, stride, &mut out) };
    Some(out)
}
