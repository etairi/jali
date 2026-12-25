//! Loops compiled for AVX2 where the processor has it.
//!
//! The x86-64 baseline has vector registers of 128 bits. With the feature `simd`,
//! [`vectorize`] runs a computation in a function compiled for AVX2 on processors that have it,
//! and the compiler vectorizes the same safe code with registers of 256 bits. Everywhere else
//! the build's own code runs, which has NEON on AArch64.

/// A computation that gains from wider registers. [`Vectorize::run`] is `#[inline(always)]`, and
/// so is every function that its loops call, since only what is inlined into the function that
/// [`vectorize`] chooses is compiled for it. It is integer arithmetic, or floating-point code
/// whose every operation is rounded on its own (Rust never fuses a product and a sum), in the
/// same order on every instruction set, so the choice decides the speed alone.
#[doc(hidden)]
pub trait Vectorize {
    /// What the computation returns.
    type Output;

    /// The computation.
    fn run(self) -> Self::Output;
}

/// `op.run()`, compiled for AVX2 where the processor has it.
#[inline]
#[doc(hidden)]
pub fn vectorize<V: Vectorize>(op: V) -> V::Output {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let op = match crate::simd::run_avx2(op) {
        Ok(output) => return output,
        Err(op) => op,
    };
    op.run()
}

/// `op.run()`, compiled for AVX-512 where the processor has it, else as [`vectorize`].
#[inline]
#[doc(hidden)]
pub fn vectorize_wide<V: Vectorize>(op: V) -> V::Output {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    let op = match crate::simd::run_avx512(op) {
        Ok(output) => return output,
        Err(op) => op,
    };
    vectorize(op)
}
