//! Probes of the AVX-512 kernels for side-channel-toolkit's `ct-asmcheck`, from inside jali-core:
//! `tools/asmcheck.sh` copies this file to `core/src/simd/asmcheck_probes.rs`, declared behind
//! `cfg(side_channel_toolkit_asmcheck)`, in a copy of the tree (or in CI's checkout), so that it
//! never enters a commit. The probes call the kernels directly, past the dispatchers, whose cached
//! check of the processor the checker would follow into std's once machinery, on plans copied onto
//! the stack and marked public, so that the tables' addresses are public and every value loaded,
//! secret. The centred residues modulo the IFMA primes take lengths that the probes fix, 64 values
//! and 61 (a tail of five): with a length given at run time, the kernel's seventh argument arrives
//! on the stack, and the checker takes the loop bounds for secret.
//!
//! Not probed: the IFMA forward transform and the AVX-512 Montgomery transforms, for which the
//! checker reports loads of the static permutation constants (BY4, BY2, BY1), which a small array
//! on the kernel's stack holds, as loads at secret addresses.
#![allow(unsafe_op_in_unsafe_fn, clippy::all, dead_code)]
use core::{
    mem::{ManuallyDrop, MaybeUninit, size_of},
    ptr, slice,
};

/// A bitwise copy of `*src` on the caller's stack, its bytes marked public.
#[inline(always)]
pub(crate) unsafe fn public_copy<T>(src: *const T) -> ManuallyDrop<T> {
    let mut copy = MaybeUninit::<T>::uninit();
    unsafe { ptr::copy_nonoverlapping(src, copy.as_mut_ptr(), 1) };
    let bytes =
        unsafe { slice::from_raw_parts_mut(copy.as_mut_ptr().cast::<u8>(), size_of::<T>()) };
    side_channel_toolkit::ctgrind::public(bytes);
    ManuallyDrop::new(unsafe { copy.assume_init() })
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::public_copy;
    use crate::simd::{CrtConstants, IfmaPlan, ResidueConstants, ifma, modular_avx512, rns_avx512};
    use core::slice;

    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_ifma_inverse(plan: *const IfmaPlan, a: *mut u64, d: usize) {
        let plan = unsafe { public_copy(plan) };
        let a = unsafe { slice::from_raw_parts_mut(a, d) };
        unsafe { ifma::inverse(&plan, a) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_ifma_mac(
        plan: *const IfmaPlan,
        acc: *mut u64,
        a: *const u64,
        b: *const u64,
        d: usize,
    ) {
        let plan = unsafe { public_copy(plan) };
        let (acc, a, b) = unsafe {
            (
                slice::from_raw_parts_mut(acc, d),
                slice::from_raw_parts(a, d),
                slice::from_raw_parts(b, d),
            )
        };
        unsafe { ifma::mac(&plan, acc, a, b) };
    }

    /// The centred residues modulo an IFMA prime of 64 values, a whole number of vectors.
    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_ifma_centred_large_64(
        plan: *const IfmaPlan,
        a: *const [u64; 64],
        half: u64,
        q_mod_p: u64,
        out: *mut [u64; 64],
    ) {
        let plan = unsafe { public_copy(plan) };
        unsafe { ifma::centred_large(&plan, &*a, half, q_mod_p, &mut *out) };
    }

    /// The same for 61 values, so that the scalar tail runs on five.
    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_ifma_centred_large_61(
        plan: *const IfmaPlan,
        a: *const [u64; 61],
        half: u64,
        q_mod_p: u64,
        out: *mut [u64; 61],
    ) {
        let plan = unsafe { public_copy(plan) };
        unsafe { ifma::centred_large(&plan, &*a, half, q_mod_p, &mut *out) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_ifma_small_crt3(
        r: *const [[u64; 64]; 3],
        c: *const CrtConstants<3>,
        out: *mut [u64; 64],
    ) {
        let c = unsafe { public_copy(c) };
        let r = unsafe { &*r };
        let residues: [&[u64]; 3] = [&r[0], &r[1], &r[2]];
        unsafe { ifma::small_crt(&residues, &c, &mut *out) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_small_crt3(
        r: *const [[u64; 64]; 3],
        c: *const CrtConstants<3>,
        out: *mut [u64; 64],
    ) {
        let c = unsafe { public_copy(c) };
        let r = unsafe { &*r };
        let residues: [&[u64]; 3] = [&r[0], &r[1], &r[2]];
        unsafe { modular_avx512::small_crt(&residues, &c, &mut *out) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_lazy_mac(
        sums: *mut [u128; 64],
        x: *const [u64; 64],
        y: *const [u64; 64],
    ) {
        unsafe { rns_avx512::lazy_mac(&mut *sums, &*x, &*y) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_centred_word(
        values: *const [u64; 64],
        half: u64,
        p: u64,
        q_mod_p: u64,
        out: *mut [u64; 64],
    ) {
        unsafe { rns_avx512::centred_word(&*values, half, p, q_mod_p, &mut *out) };
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn jali_kernel_centred_wide(
        values: *const [u128; 64],
        half_lo: u64,
        half_hi: u64,
        k: *const ResidueConstants,
        out: *mut [u64; 64],
    ) {
        let k = unsafe { public_copy(k) };
        let half = u128::from(half_lo) | (u128::from(half_hi) << 64);
        unsafe { rns_avx512::centred_wide(&*values, half, &k, &mut *out) };
    }
}
