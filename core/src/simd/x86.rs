//! The kernels of x86-64 for AVX-512 and for BMI1 and BMI2, behind safe functions that say
//! whether a kernel ran, so that the scalar code runs where none does.
use super::ifma::{self, IfmaPlan};
use super::{CrtConstants, ResidueConstants, scalar_forced};
use super::{
    bytes_avx512, keccak_bmi, modular_avx512, ntt_avx512, rns_avx512, rokoko_avx512, rokoko_ifma,
};
use crate::vectorize::Vectorize;
use std::sync::OnceLock;

/// The constants of an NTT plan that the kernels read: the twiddles $`\zeta_k`$ and
/// $`\zeta_k^{-1}`$ of the merged transforms with their Shoup constants, each in its own array
/// (index 0 unused), and the factors of the first forward and the last inverse stage, as
/// `(w, shoup(w))` pairs.
#[doc(hidden)]
pub struct NttTables<'a> {
    #[doc(hidden)]
    pub p: u64,
    #[doc(hidden)]
    pub d: usize,
    #[doc(hidden)]
    pub zetas: &'a [u64],
    #[doc(hidden)]
    pub zetas_shoup: &'a [u64],
    #[doc(hidden)]
    pub inv_zetas: &'a [u64],
    #[doc(hidden)]
    pub inv_zetas_shoup: &'a [u64],
    #[doc(hidden)]
    pub r: (u64, u64),
    #[doc(hidden)]
    pub first: (u64, u64),
    #[doc(hidden)]
    pub scale: (u64, u64),
    #[doc(hidden)]
    pub last: (u64, u64),
}

/// Whether the AVX-512 kernels run: the processor has AVX-512F and AVX-512DQ, and
/// `JALI_SCALAR` is unset. Decided once per process.
#[doc(hidden)]
pub fn avx512() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !scalar_forced()
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512dq")
    })
}

/// Whether the AVX-512 byte kernels run: [`avx512`] and AVX-512BW. Decided once per process.
#[doc(hidden)]
pub fn avx512bw() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| avx512() && std::is_x86_feature_detected!("avx512bw"))
}

/// Whether the IFMA kernels run: [`avx512`] and AVX-512 IFMA. Decided once per process.
#[doc(hidden)]
pub fn ifma() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| avx512() && std::is_x86_feature_detected!("avx512ifma"))
}

/// Whether [`run_avx2`] runs: the processor has AVX2 with BMI1, BMI2, LZCNT and POPCNT, and
/// `JALI_SCALAR` is unset. Decided once per process.
fn avx2() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !scalar_forced()
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
            && std::is_x86_feature_detected!("popcnt")
    })
}

/// The output of `op` from its code compiled for AVX2, or `op` back where that does not run.
#[inline]
#[doc(hidden)]
pub fn run_avx2<V: Vectorize>(op: V) -> Result<V::Output, V> {
    /// `op.run()` inlined, and so compiled for these instructions.
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn run<V: Vectorize>(op: V) -> V::Output {
        op.run()
    }
    if avx2() {
        // SAFETY: the processor has the instructions (`avx2`), and `run` is safe code.
        Ok(unsafe { run(op) })
    } else {
        Err(op)
    }
}

/// The forward transform of an [`IfmaPlan`] (residues in $`[0,p)`$ to Montgomery form with
/// $`R=2^{52}`$): the IFMA kernel where it runs, the scalar code of the same arithmetic
/// otherwise.
#[inline]
#[doc(hidden)]
pub fn ifma_forward(t: &IfmaPlan, a: &mut [u64]) {
    if ifma() && a.len() >= 16 {
        // SAFETY: the processor has AVX-512F and AVX-512 IFMA (`ifma`), and the kernel reads and
        // writes only the slice's elements, whose length it checks against the plan.
        unsafe { ifma::forward(t, a) };
    } else {
        ifma::forward_scalar(t, a);
    }
}

/// The inverse of [`ifma_forward`], as it.
#[inline]
#[doc(hidden)]
pub fn ifma_inverse(t: &IfmaPlan, a: &mut [u64]) {
    if ifma() && a.len() >= 16 {
        // SAFETY: as in `ifma_forward`.
        unsafe { ifma::inverse(t, a) };
    } else {
        ifma::inverse_scalar(t, a);
    }
}

/// `acc += a ⊙ b` for transforms of an [`IfmaPlan`], as [`ifma_forward`].
#[inline]
#[doc(hidden)]
pub fn ifma_mac(t: &IfmaPlan, acc: &mut [u64], a: &[u64], b: &[u64]) {
    if ifma() && acc.len() == a.len() && a.len() == b.len() && acc.len().is_multiple_of(8) {
        // SAFETY: as in `ifma_forward`, with the lengths checked here.
        unsafe { ifma::mac(t, acc, a, b) };
    } else {
        ifma::mac_scalar(t, acc, a, b);
    }
}

/// Whether the BMI1 and BMI2 kernels run: the processor has both, and `JALI_SCALAR` is unset.
/// Decided once per process.
#[doc(hidden)]
pub fn bmi() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !scalar_forced()
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
    })
}

/// Whether Jali's Keccak kernel runs: BMI1 and BMI2 (`bmi`) without AVX-512F and AVX-512VL,
/// with which the `keccak` crate's AVX-512 permutation is the faster one (on an Intel Xeon
/// Platinum 8581C 256 ns against 261 ns, while on an AMD EPYC Milan, without AVX-512, Jali's
/// kernel takes about 4 % less time than the crate's BMI permutation). Decided once per process.
fn keccak_kernel() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        bmi()
            && !(std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vl"))
    })
}

/// Keccak-f[1600] on `state` when Jali's kernel runs (`keccak_kernel`): `true` if `state` is
/// permuted, `false` (and `state` untouched) otherwise.
#[inline]
#[doc(hidden)]
pub fn keccak_f1600(state: &mut [u64; 25]) -> bool {
    if keccak_kernel() {
        // SAFETY: the processor has BMI1 and BMI2 (`bmi`), all the kernel needs.
        unsafe { keccak_bmi::f1600(state) };
        return true;
    }
    false
}

/// The elementwise kernels: each applies its operation to the slices when the AVX-512 kernels
/// run and the lengths agree, and returns `true`, or returns `false` with nothing changed.
macro_rules! modular {
    ($(#[$doc:meta])* $name:ident($($arg:ident: $ty:ty),*) where $len:expr) => {
        $(#[$doc])*
        #[inline]
        #[doc(hidden)] pub fn $name($($arg: $ty),*) -> bool {
            if $len && avx512() {
                // SAFETY: the processor has AVX-512F and AVX-512DQ (`avx512`), and the kernel
                // reads and writes only the elements of its slices.
                unsafe { modular_avx512::$name($($arg),*) };
                return true;
            }
            false
        }
    };
}
modular!(
    /// `a[i] = add_mod(a[i], b[i], p)`, for residues below $`p\le2^{63}`$.
    add_mod(a: &mut [u64], b: &[u64], p: u64) where a.len() == b.len()
);
modular!(
    /// `a[i] = sub_mod(a[i], b[i], p)`, for residues below $`p\le2^{63}`$.
    sub_mod(a: &mut [u64], b: &[u64], p: u64) where a.len() == b.len()
);
modular!(
    /// `a[i] = add_mod(a[i], shoup_mul(b[i], w, w_shoup, p), p)`, for $`w<p<2^{63}`$.
    add_scaled(a: &mut [u64], b: &[u64], w: u64, w_shoup: u64, p: u64) where a.len() == b.len()
);
modular!(
    /// `a[i] = sub_mod(a[i], shoup_mul(b[i], w, w_shoup, p), p)`, for $`w<p<2^{63}`$.
    sub_scaled(a: &mut [u64], b: &[u64], w: u64, w_shoup: u64, p: u64) where a.len() == b.len()
);
modular!(
    /// `a[i] = shoup_mul(a[i], w, w_shoup, p)`, for $`w<p<2^{63}`$.
    scale(a: &mut [u64], w: u64, w_shoup: u64, p: u64) where true
);
modular!(
    /// `acc[i] = add_mod(acc[i], mont_mul(a[i], b[i]), p)` for an NTT prime $`p<2^{62}`$ with
    /// `neg_inv` $`=-p^{-1}\bmod2^{64}`$.
    mont_mac(acc: &mut [u64], a: &[u64], b: &[u64], p: u64, neg_inv: u64)
        where acc.len() == a.len() && a.len() == b.len()
);
modular!(
    /// `out[i]` the residue modulo $`p`$ of the centred representative of `a[i]` modulo
    /// $`q<2p`$.
    centred(a: &[u64], q: u64, p: u64, out: &mut [u64]) where a.len() == out.len()
);

/// The residues modulo the prime of `t` of the centred representatives of `a`, canonical below
/// $`q<2^{63}`$ with $`\lfloor q/2\rfloor=`$ `half`, for $`q\ge2p`$ (`ifma::centred_large`),
/// with the scalar code of the same rule where AVX-512 does not run (an IFMA ring exists only
/// where it does).
#[inline]
#[doc(hidden)]
pub fn ifma_centred(t: &IfmaPlan, a: &[u64], half: u64, q_mod_p: u64, out: &mut [u64]) {
    if a.len() == out.len() && avx512() {
        // SAFETY: the processor has AVX-512F (`avx512`), and the kernel reads `a` and writes
        // `out` within their equal lengths.
        unsafe { ifma::centred_large(t, a, half, q_mod_p, out) };
        return;
    }
    let p = t.plan.modulus();
    for (o, x) in out.iter_mut().zip(a) {
        let r = x % p;
        *o = if *x > half {
            crate::math::ntt::sub_mod(r, q_mod_p, p)
        } else {
            r
        };
    }
}

/// `SmallCrt::reconstruct_fixed` of the first coefficients of `out` when the AVX-512 kernels
/// run: how many it wrote (a multiple of eight, all but the last `out.len() % 8`), zero
/// otherwise. Each residue slice must hold at least `out.len()` values.
#[inline]
#[doc(hidden)]
pub fn small_crt<const K: usize>(
    residues: &[&[u64]; K],
    c: &CrtConstants<K>,
    out: &mut [u64],
) -> usize {
    if residues.iter().all(|r| r.len() >= out.len()) && avx512() {
        if c.primes.iter().all(|p| *p < 1 << 51) && ifma() {
            // SAFETY: the processor has AVX-512F, DQ and IFMA (`ifma` within `avx512`), and
            // the kernels read the residues and write `out` within their lengths.
            return unsafe {
                if c.q < 1 << 51 {
                    ifma::small_crt(residues, c, out)
                } else {
                    ifma::small_crt_mixed(residues, c, out)
                }
            };
        }
        // SAFETY: as in `lazy_mac`.
        return unsafe { modular_avx512::small_crt(residues, c, out) };
    }
    0
}

/// The columns `columns` with their coefficients `values` added into the 8-bit lanes of
/// `level::project_bytes` (lane $`g`$ of `lanes[e]` is row $`4g+e`$) when the AVX-512 byte
/// kernels run: `true` if they did.
#[inline]
#[doc(hidden)]
pub fn project_bytes(lanes: &mut [[i8; 64]; 4], columns: &[[u8; 64]], values: &[i8]) -> bool {
    if columns.len() == values.len() && avx512bw() {
        // SAFETY: the processor has AVX-512F and AVX-512BW (`avx512bw`), and the kernel reads
        // and writes only the arrays and slices it is given.
        unsafe { bytes_avx512::project_bytes(lanes, columns, values) };
        return true;
    }
    false
}

/// The columns `columns` with their coefficients `values` added into the 16-bit lanes of
/// `level::project_words` (lane $`g`$ of `lanes[e]` is row $`4g+e`$) when the AVX-512 byte
/// kernels run: `true` if they did.
#[inline]
#[doc(hidden)]
pub fn project_words(lanes: &mut [[i16; 64]; 4], columns: &[[u8; 64]], values: &[i16]) -> bool {
    if columns.len() == values.len() && avx512bw() {
        // SAFETY: the processor has AVX-512F and AVX-512BW (`avx512bw`), and the kernel reads
        // and writes only the arrays and slices it is given.
        unsafe { bytes_avx512::project_words(lanes, columns, values) };
        return true;
    }
    false
}

/// `sums[i] += x[i] * y[i]` as 128-bit integers when the AVX-512 kernels run and the lengths
/// agree: `true` if done, `false` (and nothing changed) otherwise. The caller bounds the sums.
#[inline]
#[doc(hidden)]
pub fn lazy_mac(sums: &mut [u128], x: &[u64], y: &[u64]) -> bool {
    if sums.len() == x.len() && x.len() == y.len() && avx512() {
        // SAFETY: the processor has AVX-512F and AVX-512DQ (`avx512`), and the kernel reads
        // and writes only the elements of its slices.
        unsafe { rns_avx512::lazy_mac(sums, x, y) };
        return true;
    }
    false
}

/// The centred residues of canonical values below $`q<2^{128}`$ modulo one prime, as
/// `centred_residues` computes them, into `out`: `false`, with `out` untouched, where the AVX-512
/// kernels do not run.
#[inline]
#[doc(hidden)]
pub fn centred_wide(values: &[u128], half: u128, k: &ResidueConstants, out: &mut [u64]) -> bool {
    if values.len() != out.len() || !avx512() {
        return false;
    }
    // SAFETY: as in `lazy_mac`.
    unsafe { rns_avx512::centred_wide(values, half, k, out) };
    true
}

/// The centred residues of canonical values below $`q<2^{63}`$ modulo one prime, as
/// [`centred_wide`].
#[inline]
#[doc(hidden)]
pub fn centred_word(values: &[u64], half: u64, p: u64, q_mod_p: u64, out: &mut [u64]) -> bool {
    if values.len() != out.len() || !avx512() {
        return false;
    }
    // SAFETY: as in `lazy_mac`.
    unsafe { rns_avx512::centred_word(values, half, p, q_mod_p, out) };
    true
}

/// `NttPlan::forward_mont` of `a` when a kernel runs for its degree: `true` if `a` is
/// transformed, `false` (and `a` untouched) otherwise.
#[inline]
#[doc(hidden)]
pub fn forward_mont(t: &NttTables<'_>, a: &mut [u64]) -> bool {
    if t.d >= 16 && a.len() == t.d && avx512() {
        // SAFETY: the processor has AVX-512F and AVX-512DQ (`avx512`), and the kernel reads
        // and writes `a` and the tables within their lengths, which it checks.
        unsafe { ntt_avx512::forward_mont(t, a) };
        return true;
    }
    false
}

/// `NttPlan::inverse_mont` of `a` when a kernel runs for its degree, as [`forward_mont`].
#[inline]
#[doc(hidden)]
pub fn inverse_mont(t: &NttTables<'_>, a: &mut [u64]) -> bool {
    if t.d >= 16 && a.len() == t.d && avx512() {
        // SAFETY: as in `forward_mont`.
        unsafe { ntt_avx512::inverse_mont(t, a) };
        return true;
    }
    false
}

/// RoKoko (`rokoko::commit::Acc`): `sums += sum_t a_t ⊙ b_t` for `n` slot vectors modulo
/// $`2^{50}-2687`$ at strides `sa` and `sb`, as 128-bit lanes congruent to the scalar sums, when
/// the IFMA kernels run and the shapes fit: `true` if done, `false` (nothing changed)
/// otherwise.
#[inline]
#[doc(hidden)]
pub fn rokoko_mac(sums: &mut [u128], a: &[u64], sa: usize, b: &[u64], sb: usize, n: usize) -> bool {
    let fits = sums.len() == 128
        && (n == 0
            || ((n - 1).checked_mul(sa).is_some_and(|x| x + 128 <= a.len())
                && (n - 1).checked_mul(sb).is_some_and(|x| x + 128 <= b.len())));
    if fits && ifma() {
        // SAFETY: the processor has AVX-512F and AVX-512 IFMA (`ifma`), and the kernel reads
        // only the elements whose bounds are checked here (and asserts them again).
        unsafe { rokoko_ifma::mac(sums, a, sa, b, sb, n) };
        return true;
    }
    false
}

/// RoKoko: `out = a ⊙ b` for one slot vector each, as `rokoko_mac`.
#[inline]
#[doc(hidden)]
pub fn rokoko_mul(a: &[u64], b: &[u64], out: &mut [u64]) -> bool {
    if a.len() == 128 && b.len() == 128 && out.len() == 128 && ifma() {
        // SAFETY: as in `rokoko_mac`, with the lengths checked here.
        unsafe { rokoko_ifma::mul(a, b, out) };
        return true;
    }
    false
}

/// RoKoko: fix one variable of a table of slot vectors, `t[p] = t[2p] + f (t[2p+1] - t[2p])`
/// for `p < half` and $`f=f_0+f_1Y`$, as `rokoko_mac`.
#[inline]
#[doc(hidden)]
pub fn rokoko_fold(t: &mut [u64], half: usize, f0: u64, f1: u64) -> bool {
    if half.checked_mul(256).is_some_and(|x| x <= t.len()) && ifma() {
        // SAFETY: as in `rokoko_mac`, with the length checked here.
        unsafe { rokoko_ifma::fold(t, half, f0, f1) };
        return true;
    }
    false
}

/// RoKoko: `out = a f` for the embedding of the field element `f0 + f1 Y` (residues), as
/// `rokoko_mac`.
#[inline]
#[doc(hidden)]
pub fn rokoko_mul_scalar(a: &[u64], f0: u64, f1: u64, out: &mut [u64]) -> bool {
    if a.len() == 128 && out.len() == 128 && ifma() {
        // SAFETY: as in `rokoko_mac`, with the lengths checked here.
        unsafe { rokoko_ifma::mul_scalar(a, f0, f1, out) };
        return true;
    }
    false
}

/// RoKoko: [`rokoko_fold`] out of place, `out[p] = t[2p] + f (t[2p+1] - t[2p])`.
#[inline]
#[doc(hidden)]
pub fn rokoko_fold_into(t: &[u64], out: &mut [u64], half: usize, f0: u64, f1: u64) -> bool {
    let fits = half
        .checked_mul(256)
        .is_some_and(|x| x <= t.len() && x / 2 <= out.len());
    if fits && ifma() {
        // SAFETY: as in `rokoko_mac`, with the lengths checked here.
        unsafe { rokoko_ifma::fold_into(t, out, half, f0, f1) };
        return true;
    }
    false
}

/// RoKoko: the sums of a sumcheck round, `c0 += a[2p] ⊙ w[2p]` and
/// `c2 += (a[2p+1] - a[2p]) ⊙ (w[2p+1] - w[2p])` over `p < half`, as `rokoko_mac`.
#[inline]
#[doc(hidden)]
pub fn rokoko_round_sums(
    a: &[u64],
    w: &[u64],
    half: usize,
    c0: &mut [u128],
    c2: &mut [u128],
) -> bool {
    let fits = half
        .checked_mul(256)
        .is_some_and(|x| x <= a.len() && x <= w.len());
    if fits && c0.len() == 128 && c2.len() == 128 && ifma() {
        // SAFETY: as in `rokoko_mac`, with the lengths checked here.
        unsafe { rokoko_ifma::round_sums(a, w, half, c0, c2) };
        return true;
    }
    false
}

/// RoKoko: `sums[k] += c ⊙ w[k]` for `k < count` in the halves layout of the kernel (256 words
/// per `k`), as `rokoko_mac`; at most 2048 calls on the same sums.
#[inline]
#[doc(hidden)]
pub fn rokoko_axpy(sums: &mut [u64], c: &[u64], w: &[u64], count: usize) -> bool {
    let fits = c.len() == 128
        && count.checked_mul(128).is_some_and(|x| x <= w.len())
        && count.checked_mul(256).is_some_and(|x| x <= sums.len());
    if fits && ifma() {
        // SAFETY: as in `rokoko_mac`, with the lengths checked here.
        unsafe { rokoko_ifma::axpy(sums, c, w, count) };
        return true;
    }
    false
}

/// The output of `op` from its code compiled for AVX-512 (F, BW, DQ and VL), or `op` back where
/// that does not run.
#[inline]
#[doc(hidden)]
pub fn run_avx512<V: Vectorize>(op: V) -> Result<V::Output, V> {
    /// `op.run()` inlined, and so compiled for these instructions.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    fn run<V: Vectorize>(op: V) -> V::Output {
        op.run()
    }
    if avx512bw() && std::is_x86_feature_detected!("avx512vl") {
        // SAFETY: the processor has the instructions (checked here), and `run` is safe code.
        Ok(unsafe { run(op) })
    } else {
        Err(op)
    }
}

#[doc(hidden)]
pub use super::rokoko_ifma::SlotTables as RokokoSlotTables;

/// RoKoko: the slots of the coefficients `f` with the IFMA kernel, as `rokoko_mac`.
#[inline]
#[doc(hidden)]
pub fn rokoko_to_slots(t: &RokokoSlotTables, f: &[u64], out: &mut [u64]) -> bool {
    if f.len() == 128 && out.len() == 128 && ifma() {
        // SAFETY: as in `rokoko_mac`, with the lengths checked here.
        unsafe { rokoko_ifma::to_slots(t, f, out) };
        return true;
    }
    false
}

/// RoKoko: the coefficients of the slots `a` with the IFMA kernel, as `rokoko_mac`.
#[inline]
#[doc(hidden)]
pub fn rokoko_from_slots(t: &RokokoSlotTables, a: &[u64], out: &mut [u64]) -> bool {
    if a.len() == 128 && out.len() == 128 && ifma() {
        // SAFETY: as in `rokoko_mac`, with the lengths checked here.
        unsafe { rokoko_ifma::from_slots(t, a, out) };
        return true;
    }
    false
}

/// RoKoko: the digit planes of `f` in slots, fused, as `rokoko_mac`: the largest centred
/// magnitude of `f` (`u64::MAX` if one is not a residue) if the kernel ran.
#[inline]
#[doc(hidden)]
pub fn rokoko_decompose_to_slots(
    t: &RokokoSlotTables,
    f: &[u64],
    b: u32,
    chunks: usize,
    out: &mut [u64],
    stride: usize,
) -> Option<u64> {
    let fits = f.len() == 128
        && (1..=16).contains(&chunks)
        && b >= 1
        && b * chunks as u32 <= 62
        && (chunks - 1)
            .checked_mul(stride)
            .is_some_and(|x| x + 128 <= out.len());
    if fits && ifma() {
        // SAFETY: as in `rokoko_mac`, with the shapes checked here.
        return Some(unsafe { rokoko_ifma::decompose_to_slots(t, f, b, chunks, out, stride) });
    }
    None
}

/// RoKoko: the ternary projection `out[(s * rows + k) * 16 + l] = sum_i J[k][i]
/// data[offsets[s] + i * stride + l]` with the AVX-512 kernel, `J` given by its selections
/// (`rokoko::project::Selections`): `Some` if the kernel ran, `None` where it does not or the
/// shapes do not fit.
#[doc(hidden)]
pub fn rokoko_project(
    sel: &[u16],
    rows: usize,
    cols: usize,
    data: &[i32],
    offsets: &[usize],
    stride: usize,
) -> Option<Vec<i32>> {
    if !avx512() || cols == 0 || cols % 16 != 0 || sel.len() != cols / 16 * rows * 4 {
        return None;
    }
    let reach = (cols - 1).checked_mul(stride)?.checked_add(16)?;
    let fits = offsets
        .iter()
        .all(|&o| o.checked_add(reach).is_some_and(|e| e <= data.len()));
    if !fits || sel.iter().any(|&v| v >= rokoko_avx512::SELECTIONS) {
        return None;
    }
    let mut out = vec![0i32; offsets.len() * rows * 16];
    // SAFETY: the processor has AVX-512F (`avx512`), and the selections, shapes and offsets
    // are checked here as the kernel requires.
    unsafe { rokoko_avx512::project(sel, rows, cols, data, offsets, stride, &mut out) };
    Some(out)
}

/// Whether the processor has VAES and AES-NI besides AVX-512, for `rokoko_combine2_stream`.
fn vaes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        avx512()
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("vaes")
            && std::is_x86_feature_detected!("aes")
    })
}

/// RoKoko: the row combinations `out_w[i] = sum_k J[k][i] w_w[k] mod q` of a ternary matrix
/// stored by columns (`rokoko::sample::TernaryMatrix`), by the nibble tables of the weights
/// (`tables[(2n + w) * 16 + m]`, residues), with the AVX-512 kernel: `true` if it ran.
#[doc(hidden)]
pub fn rokoko_combine2_bytes(
    bytes: &[u8],
    cols: usize,
    tables: &[u64],
    out0: &mut [u64],
    out1: &mut [u64],
) -> bool {
    let fits = cols.is_multiple_of(rokoko_avx512::TILE)
        && cols.checked_mul(64).is_some_and(|n| n <= bytes.len())
        && tables.len() == 2048
        && out0.len() == cols
        && out1.len() == cols;
    if !fits || !avx512() {
        return false;
    }
    // SAFETY: the processor has AVX-512F and AVX-512DQ (`avx512`), and the shapes are checked
    // here as the kernel requires.
    unsafe { rokoko_avx512::combine2_bytes(bytes, cols, tables, out0, out1) };
    true
}

/// RoKoko: [`rokoko_combine2_bytes`] for the matrix of the AES-256 keystream of `key` and
/// `domain` (`rand::PublicStream`), generated by VAES in the kernel: `true` if it ran.
#[doc(hidden)]
pub fn rokoko_combine2_stream(
    key: &[u8; 32],
    domain: u64,
    cols: usize,
    tables: &[u64],
    out0: &mut [u64],
    out1: &mut [u64],
) -> bool {
    let fits = cols.is_multiple_of(rokoko_avx512::TILE)
        && tables.len() == 2048
        && out0.len() == cols
        && out1.len() == cols;
    if !fits || !vaes() {
        return false;
    }
    // SAFETY: the processor has AVX-512F, DQ and BW, VAES and AES-NI (`vaes`), and the shapes
    // are checked here as the kernel requires.
    unsafe { rokoko_avx512::combine2_stream(key, domain, cols, tables, out0, out1) };
    true
}
