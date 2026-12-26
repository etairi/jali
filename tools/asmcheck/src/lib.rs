//! Probes of jali-core's constant-time primitives for side-channel-toolkit's `ct-asmcheck`, which
//! reports the conditional branches, memory addresses and divisions that depend on a secret, on
//! every path of the compiled code. It takes every value that a probe loads through its pointer
//! arguments for secret. `tools/asmcheck.sh` builds this library for the host and checks the
//! probes that its list for the host names: an Apple build (aarch64-apple-darwin) and an x86-64
//! Linux build, whose AVX-512 kernels the probes of `simd_probes.rs` reach from inside jali-core.
//!
//! The plans of the transforms hold public tables in vectors. A probe copies a plan onto its own
//! stack and marks the copy public (`ctgrind::public`, which a build with
//! `--cfg side_channel_toolkit_asmcheck` turns into a mark that the checker reads), so that the
//! tables' addresses are public and their values, like every value loaded, secret. jali-core's
//! own declassifications (`ct::public_bool`, `ct::public`) are such marks too, through its feature
//! `ctgrind`.
//!
//! Not probed here, as the checker cannot follow them: the Gaussian sampler, which allocates its
//! buffers, and the kernels in 32-bit lanes other than the products, whose tables lie in memory
//! that the checker takes for secret. Memcheck checks both at run time (`tools/ctgrind.sh`).
//!
//! `jali_probe_*` must have no finding where the host's list names it, and `jali_leaky_*`, a
//! planted leak, must have one.
#![allow(clippy::missing_safety_doc, clippy::not_unsafe_ptr_arg_deref)]

use core::{
    hint::black_box,
    mem::{ManuallyDrop, MaybeUninit, size_of},
    ptr, slice,
};
use crypto_bigint::U256;
use jali_core::{
    ct,
    math::ntt::{self, NttPlan},
    rand::reject::moments,
    simd::Lanes,
};

/// A bitwise copy of `*src` on the caller's stack, its bytes marked public.
#[inline(always)]
unsafe fn public_copy<T>(src: *const T) -> ManuallyDrop<T> {
    let mut copy = MaybeUninit::<T>::uninit();
    unsafe { ptr::copy_nonoverlapping(src, copy.as_mut_ptr(), 1) };
    let bytes =
        unsafe { slice::from_raw_parts_mut(copy.as_mut_ptr().cast::<u8>(), size_of::<T>()) };
    side_channel_toolkit::ctgrind::public(bytes);
    ManuallyDrop::new(unsafe { copy.assume_init() })
}

// ---- the selections and comparisons of `ct` ----

macro_rules! word_probes {
    ($t:ty, $select:ident, $csub:ident, $sub_mod:ident, $neg:ident, $magnitude:ident) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $select(i: *const [$t; 3], o: *mut $t) {
            let i = unsafe { &*i };
            unsafe { *o = ct::select(i[0] & 1 == 1, i[1], i[2]) };
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $csub(i: *const [$t; 2], o: *mut $t) {
            let i = unsafe { &*i };
            unsafe { *o = ct::csub(i[0], i[1]) };
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $sub_mod(i: *const [$t; 3], o: *mut $t) {
            let i = unsafe { &*i };
            unsafe { *o = ct::sub_mod(i[0], i[1], i[2]) };
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $neg(i: *const [$t; 2], o: *mut $t) {
            let i = unsafe { &*i };
            unsafe { *o = ct::neg(i[0], i[1]) };
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $magnitude(i: *const [$t; 2], o: *mut $t) {
            let i = unsafe { &*i };
            unsafe { *o = ct::magnitude(i[0], i[1]) };
        }
    };
}

word_probes!(
    u64,
    jali_probe_select_u64,
    jali_probe_csub_u64,
    jali_probe_sub_mod_u64,
    jali_probe_neg_u64,
    jali_probe_magnitude_u64
);
word_probes!(
    u128,
    jali_probe_select_u128,
    jali_probe_csub_u128,
    jali_probe_sub_mod_u128,
    jali_probe_neg_u128,
    jali_probe_magnitude_u128
);

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_digits_above(i: *const [u64; 8], o: *mut u8) {
    let i = unsafe { &*i };
    unsafe { *o = u8::from(ct::digits_above(&i[..4], &i[4..])) };
}

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_max_of(i: *const [u128; 64], o: *mut u128) {
    let i = unsafe { &*i };
    unsafe { *o = ct::max_of(i.iter().copied()) };
}

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_gt_lt_u256(i: *const [u64; 8], o: *mut [u8; 2]) {
    let i = unsafe { &*i };
    let a = U256::from_words([i[0], i[1], i[2], i[3]]);
    let b = U256::from_words([i[4], i[5], i[6], i[7]]);
    unsafe { *o = [u8::from(ct::gt(&a, &b)), u8::from(ct::lt(&a, &b))] };
}

// ---- word arithmetic of the transforms ----

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_word_arithmetic(i: *const [u64; 4], o: *mut [u64; 4]) {
    let i = unsafe { &*i };
    let (x, w, ws, p) = (i[0], i[1], i[2], i[3]);
    unsafe {
        *o = [
            ntt::shoup_mul(x, w, ws, p),
            ntt::shoup_lazy(x, w, ws, p),
            ntt::add_mod(x, w, p),
            ntt::sub_mod(x, w, p),
        ]
    };
}

// ---- the moments of the rejection tests ----

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_moments(z: *const [i128; 64], v: *const [i128; 64], o: *mut u8) {
    let (z, v) = unsafe { (&*z, &*v) };
    let r = moments(z, v);
    unsafe { *o = u8::from(r.is_ok()) };
    black_box(r.ok());
}

// ---- the Montgomery transforms and products of `NttPlan` (scalar, or AVX-512 on x86-64) ----

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_ntt_forward_mont(plan: *const NttPlan, a: *mut u64) {
    let plan = unsafe { public_copy(plan) };
    let a = unsafe { slice::from_raw_parts_mut(a, plan.degree()) };
    plan.forward_mont(a);
}

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_ntt_inverse_mont(plan: *const NttPlan, a: *mut u64) {
    let plan = unsafe { public_copy(plan) };
    let a = unsafe { slice::from_raw_parts_mut(a, plan.degree()) };
    plan.inverse_mont(a);
}

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_ntt_mont_mul(plan: *const NttPlan, i: *const [u64; 2], o: *mut u64) {
    let plan = unsafe { public_copy(plan) };
    let i = unsafe { &*i };
    unsafe { *o = plan.mont_mul(i[0], i[1]) };
}

// ---- the kernels in 32-bit lanes (NEON on AArch64, AVX2 on x86-64) ----

#[unsafe(no_mangle)]
pub extern "C" fn jali_probe_lanes_mac(
    lanes: *const Lanes,
    sums: *mut u64,
    a: *const u64,
    b: *const u64,
) {
    let lanes = unsafe { public_copy(lanes) };
    let m = lanes.hat_len();
    let (sums, a, b) = unsafe {
        (
            slice::from_raw_parts_mut(sums, m),
            slice::from_raw_parts(a, m),
            slice::from_raw_parts(b, m),
        )
    };
    lanes.mac(sums, a, b);
}

// ---- a planted leak: a load at a secret index ----

static TABLE: [u64; 16] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3];

#[unsafe(no_mangle)]
pub extern "C" fn jali_leaky_table_index(i: *const u64, o: *mut u64) {
    unsafe { *o = TABLE[(*i & 15) as usize] };
}
