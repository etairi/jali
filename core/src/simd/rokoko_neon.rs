//! RoKoko's ternary projections with NEON: the kernel of `rokoko_avx512` on four vectors of
//! four `i32` per slice of 16 lanes, in wrapping arithmetic (`rokoko::project`).
use core::arch::aarch64::*;

/// Signed sums per group of four inputs.
const SUMS: usize = 81;

/// The selections below this bound address the four groups' sums.
pub(super) const SELECTIONS: u16 = 4 * SUMS as u16;

/// Sixteen lanes.
#[derive(Clone, Copy)]
struct V([int32x4_t; 4]);

impl V {
    #[inline(always)]
    fn zero() -> Self {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { V([vdupq_n_s32(0); 4]) }
    }

    #[inline(always)]
    fn add(self, b: V) -> V {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            V([
                vaddq_s32(self.0[0], b.0[0]),
                vaddq_s32(self.0[1], b.0[1]),
                vaddq_s32(self.0[2], b.0[2]),
                vaddq_s32(self.0[3], b.0[3]),
            ])
        }
    }

    #[inline(always)]
    fn sub(self, b: V) -> V {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            V([
                vsubq_s32(self.0[0], b.0[0]),
                vsubq_s32(self.0[1], b.0[1]),
                vsubq_s32(self.0[2], b.0[2]),
                vsubq_s32(self.0[3], b.0[3]),
            ])
        }
    }

    /// Sixteen lanes at `p`.
    ///
    /// # Safety
    ///
    /// `p` is valid for reading 16 `i32`.
    #[inline(always)]
    unsafe fn load(p: *const i32) -> V {
        // SAFETY: as the caller guarantees.
        unsafe {
            V([
                vld1q_s32(p),
                vld1q_s32(p.add(4)),
                vld1q_s32(p.add(8)),
                vld1q_s32(p.add(12)),
            ])
        }
    }

    #[inline(always)]
    fn store(self, o: &mut [i32; 16]) {
        // SAFETY: 16 writable lanes.
        unsafe {
            let p = o.as_mut_ptr();
            vst1q_s32(p, self.0[0]);
            vst1q_s32(p.add(4), self.0[1]);
            vst1q_s32(p.add(8), self.0[2]);
            vst1q_s32(p.add(12), self.0[3]);
        }
    }
}

/// The 81 signed sums of `w` into `t`, as in `rokoko_avx512`.
#[inline(always)]
fn signed_sums(t: &mut [V; SUMS], w: [V; 4]) {
    let zero = V::zero();
    t[40] = zero;
    t[39] = zero.sub(w[0]);
    t[41] = w[0];
    for j in 0..3 {
        let m = t[39 + j];
        t[36 + j] = m.sub(w[1]);
        t[42 + j] = m.add(w[1]);
    }
    for j in 0..9 {
        let m = t[36 + j];
        t[27 + j] = m.sub(w[2]);
        t[45 + j] = m.add(w[2]);
    }
    for j in 0..27 {
        let m = t[27 + j];
        t[j] = m.sub(w[3]);
        t[54 + j] = m.add(w[3]);
    }
}

/// The projection of `rokoko_avx512::project`, with the same arguments.
///
/// # Safety
///
/// As `rokoko_avx512::project`: every selection is below [`SELECTIONS`], `cols` is a multiple
/// of 16, `sel` holds `cols / 16 * rows * 4` selections, `out` holds `offsets.len() * rows *
/// 16` lanes, and every offset leaves `(cols - 1) * stride + 16` lanes of `data` from it.
pub(super) unsafe fn project(
    sel: &[u16],
    rows: usize,
    cols: usize,
    data: &[i32],
    offsets: &[usize],
    stride: usize,
    out: &mut [i32],
) {
    let blocks = cols / 16;
    debug_assert!(cols % 16 == 0 && sel.len() == blocks * rows * 4);
    debug_assert!(out.len() == offsets.len() * rows * 16);
    let mut tables = vec![V::zero(); 4 * SUMS];
    let mut acc = vec![V::zero(); rows];
    for (s, &off) in offsets.iter().enumerate() {
        acc.fill(V::zero());
        for b in 0..blocks {
            // SAFETY: input 16 b + i < cols of this slice is at off + (16 b + i) stride, below
            // the bound the caller guarantees.
            let base = unsafe { data.as_ptr().add(off + 16 * b * stride) };
            for g in 0..4 {
                let first = 4 * g * stride;
                // SAFETY: as above.
                let w = unsafe {
                    [
                        V::load(base.add(first)),
                        V::load(base.add(first + stride)),
                        V::load(base.add(first + 2 * stride)),
                        V::load(base.add(first + 3 * stride)),
                    ]
                };
                let group: &mut [V; SUMS] = (&mut tables[g * SUMS..(g + 1) * SUMS])
                    .try_into()
                    .expect("81 sums");
                signed_sums(group, w);
            }
            let t = tables.as_ptr();
            let chosen = &sel[b * rows * 4..(b + 1) * rows * 4];
            for (a, c) in acc.iter_mut().zip(chosen.as_chunks::<4>().0) {
                // SAFETY: every selection is below SELECTIONS = tables.len(), as the caller
                // guarantees.
                let x = unsafe {
                    let s0 = *t.add(usize::from(c[0]));
                    let s1 = *t.add(usize::from(c[1]));
                    let s2 = *t.add(usize::from(c[2]));
                    let s3 = *t.add(usize::from(c[3]));
                    s0.add(s1).add(s2.add(s3))
                };
                *a = a.add(x);
            }
        }
        for (k, a) in acc.iter().enumerate() {
            a.store(
                (&mut out[(s * rows + k) * 16..][..16])
                    .try_into()
                    .expect("16 lanes"),
            );
        }
    }
}
