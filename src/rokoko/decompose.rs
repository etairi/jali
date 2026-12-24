//! Balanced gadget decomposition and norms of coefficient vectors.
//!
//! A coefficient $`x\in[0,q)`$ is taken as its centred representative $`c\in(-q/2,q/2)`$, and its
//! digits in base $`2^b`$ are $`d_0,\dots,d_{\ell-1}`$ with $`\sum_id_i2^{bi}=c`$ over the
//! integers: $`d_i\in[-2^{b-1},2^{b-1})`$ for $`i<\ell-1`$, and the top digit takes whatever the
//! window does not hold, so it leaves that range only when $`c`$ is outside
//! $`[-K,2^{b\ell}-K)`$, $`K=2^{b-1}\sum_{i<\ell}2^{bi}`$. Zero has zero digits. Windows of at
//! least 51 bits hold every centred residue, so their digits are all balanced.
use super::ring::{D, Q, center, from_slots, to_slots};

/// The most digits of a decomposition.
pub(crate) const MAX_CHUNKS: usize = 16;

/// The largest window $`b\ell`$ the decomposition handles.
pub(crate) const MAX_WINDOW: u32 = 62;

/// The offset $`K`$ of base $`2^b`$ with `chunks` digits.
fn offset(b: u32, chunks: usize) -> i64 {
    let half = 1i64 << (b - 1);
    (0..chunks).map(|i| half << (b as usize * i)).sum()
}

#[cfg(test)]
/// The digits of one centred coefficient `c`, into `out[..chunks]`.
#[inline(always)]
pub(crate) fn digits_of(c: i64, b: u32, chunks: usize, k: i64, out: &mut [i64]) {
    debug_assert!(b >= 1 && b * chunks as u32 <= MAX_WINDOW);
    let s = c + k;
    let half = 1i64 << (b - 1);
    let mask = (1i64 << b) - 1;
    for (i, d) in out.iter_mut().enumerate().take(chunks - 1) {
        *d = ((s >> (b as usize * i)) & mask) - half;
    }
    out[chunks - 1] = (s >> (b as usize * (chunks - 1))) - half;
}

#[cfg(test)]
/// Decompose one element given by its slots `a`: digit plane `i` goes to
/// `out[i * plane_stride..][..D]`, in slots, and its coefficients to `coef` at the same index
/// if given.
pub(crate) fn decompose_slots(
    a: &[u64],
    b: u32,
    chunks: usize,
    out: &mut [u64],
    plane_stride: usize,
) {
    decompose_slots_coef(a, b, chunks, out, None, plane_stride);
}

/// [`decompose_slots`] with the digits' coefficients written to `coef` too.
pub(crate) fn decompose_slots_coef(
    a: &[u64],
    b: u32,
    chunks: usize,
    out: &mut [u64],
    coef: Option<&mut [i32]>,
    plane_stride: usize,
) {
    let mut coeffs = [0u64; D];
    from_slots(a, &mut coeffs);
    decompose_coeffs_to_slots_coef(&coeffs, b, chunks, out, coef, plane_stride);
}

/// [`decompose_coeffs_to_slots`] with the digits' coefficients written to `coef` too (digits
/// fit `i32`). Returns the largest $`|c|`$ of the centred coefficients, `u64::MAX` if one of
/// `f` is not below $`q`$.
pub(crate) fn decompose_coeffs_to_slots_coef(
    f: &[u64],
    b: u32,
    chunks: usize,
    out: &mut [u64],
    coef: Option<&mut [i32]>,
    plane_stride: usize,
) -> u64 {
    debug_assert_eq!(f.len(), D);
    debug_assert!(chunks <= MAX_CHUNKS && b >= 1 && b * chunks as u32 <= MAX_WINDOW);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if coef.is_none()
        && let Some(t) = super::ring::slot_tables()
        && let Some(m) = crate::simd::rokoko_decompose_to_slots(t, f, b, chunks, out, plane_stride)
    {
        return m;
    }
    decompose_generic(f, b, chunks, out, coef, plane_stride)
}

/// The coefficients of the digit planes of `f` (centred coefficients below $`q`$ whose digits
/// fit `i32`), plane `i` at `coef[i * plane_stride..][..D]`.
pub(crate) fn digit_coefficients(
    f: &[u64],
    b: u32,
    chunks: usize,
    coef: &mut [i32],
    plane_stride: usize,
) {
    let mut planes = [[0i64; D]; MAX_CHUNKS];
    crate::vectorize::vectorize_wide(Digits {
        f,
        b,
        chunks,
        out: &mut planes,
    });
    for (i, p) in planes.iter().enumerate().take(chunks) {
        for (o, &d) in coef[i * plane_stride..i * plane_stride + D]
            .iter_mut()
            .zip(p)
        {
            *o = i32::try_from(d).expect("digits fit i32");
        }
    }
}

/// [`decompose_coeffs_to_slots_coef`] digit by digit, without the fused SIMD kernel.
fn decompose_generic(
    f: &[u64],
    b: u32,
    chunks: usize,
    out: &mut [u64],
    coef: Option<&mut [i32]>,
    plane_stride: usize,
) -> u64 {
    let mut planes = [[0i64; D]; MAX_CHUNKS];
    let largest = crate::vectorize::vectorize_wide(Digits {
        f,
        b,
        chunks,
        out: &mut planes,
    });
    for (i, p) in planes.iter().enumerate().take(chunks) {
        let mut res = [0u64; D];
        for (r, &d) in res.iter_mut().zip(p) {
            *r = if d < 0 {
                (d + Q as i64) as u64
            } else {
                d as u64
            };
        }
        to_slots(&res, &mut out[i * plane_stride..i * plane_stride + D]);
    }
    if let Some(c) = coef {
        for (i, p) in planes.iter().enumerate().take(chunks) {
            for (o, &d) in c[i * plane_stride..i * plane_stride + D].iter_mut().zip(p) {
                *o = i32::try_from(d).expect("digits fit i32");
            }
        }
    }
    largest
}

/// The digits of the 128 centred coefficients of an element, plane by plane, in loops the
/// compiler vectorizes ([`crate::vectorize::vectorize_wide`]), as [`digits_of`] computes them.
/// Every digit is below $`q`$ in magnitude: the top one is at most $`(q/2+K)/2^{b(\ell-1)}`$.
struct Digits<'a> {
    f: &'a [u64],
    b: u32,
    chunks: usize,
    out: &'a mut [[i64; D]; MAX_CHUNKS],
}

impl crate::vectorize::Vectorize for Digits<'_> {
    type Output = u64;

    #[inline(always)]
    fn run(self) -> u64 {
        let Digits { f, b, chunks, out } = self;
        let k = offset(b, chunks);
        let half = 1i64 << (b - 1);
        let mask = (1i64 << b) - 1;
        let mut s = [0i64; D];
        let mut largest = 0u64;
        for (x, &v) in s.iter_mut().zip(f) {
            let c = if v > Q / 2 {
                (v as i64).wrapping_sub(Q as i64)
            } else {
                v as i64
            };
            let m = if v >= Q { u64::MAX } else { c.unsigned_abs() };
            largest = largest.max(m);
            *x = c.wrapping_add(k);
        }
        for (i, plane) in out.iter_mut().enumerate().take(chunks) {
            let shift = b as usize * i;
            if i + 1 < chunks {
                for (d, &x) in plane.iter_mut().zip(&s) {
                    *d = ((x >> shift) & mask) - half;
                }
            } else {
                for (d, &x) in plane.iter_mut().zip(&s) {
                    *d = (x >> shift) - half;
                }
            }
        }
        largest
    }
}

#[cfg(test)]
/// $`\sum_i2^{bi}d_i\bmod q`$ for digit vectors in slots, plane `i` at `planes[i * stride..]`.
pub(crate) fn recompose_slots(
    planes: &[u64],
    b: u32,
    chunks: usize,
    stride: usize,
    out: &mut [u64],
) {
    use super::ring::{mul_shoup, pow, shoup};
    out[..D].fill(0);
    for i in 0..chunks {
        let w = pow(2, (b as usize * i) as u64);
        let ws = shoup(w);
        for j in 0..D {
            let t = mul_shoup(planes[i * stride + j], w, ws);
            out[j] = super::ring::add(out[j], t);
        }
    }
}

/// $`\lVert f\rVert_2^2`$ over the centred coefficients.
pub(crate) fn norm_sq_coeffs(f: &[u64]) -> u128 {
    f.iter()
        .map(|&x| {
            let c = center(x) as i128;
            (c * c) as u128
        })
        .sum()
}

/// $`\lVert a\rVert_2^2`$ of an element given by its slots.
pub(crate) fn norm_sq_slots(a: &[u64]) -> u128 {
    let mut c = [0u64; D];
    from_slots(a, &mut c);
    norm_sq_coeffs(&c)
}

#[cfg(test)]
/// The largest $`|c|`$ over the centred coefficients.
pub(crate) fn linf_coeffs(f: &[u64]) -> u64 {
    f.iter()
        .map(|&x| center(x).unsigned_abs())
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::super::ring::{lift, tests::TestRng};
    use super::*;

    #[test]
    fn digits_recompose_and_stay_balanced() {
        let mut rng = TestRng(20);
        let cases: [(u32, usize); 10] = [
            (16, 2),
            (6, 4),
            (7, 4),
            (7, 2),
            (8, 2),
            (9, 2),
            (10, 2),
            (7, 8),
            (8, 7),
            (5, 11),
        ];
        let mut d = [0i64; 64];
        for &(b, l) in &cases {
            let k = offset(b, l);
            let window = b as usize * l;
            let half = 1i64 << (b - 1);
            for t in 0..3000 {
                let c = match t {
                    0 => 0,
                    1 => (Q / 2) as i64,
                    2 => -((Q / 2) as i64),
                    _ => center(rng.residue()) >> (rng.next() % 50),
                };
                digits_of(c, b, l, k, &mut d);
                let back: i128 = (0..l).map(|i| (d[i] as i128) << (b as usize * i)).sum();
                assert_eq!(back, c as i128, "b={b} l={l} c={c}");
                for &x in &d[..l - 1] {
                    assert!((-half..half).contains(&x));
                }
                let fits = window >= 64 || (c + k >= 0 && c + k < (1i64 << window));
                if fits {
                    assert!((-half..half).contains(&d[l - 1]), "b={b} l={l} c={c}");
                }
                if c == 0 {
                    assert!(d[..l].iter().all(|&x| x == 0));
                }
            }
        }
    }

    #[test]
    fn decomposition_of_elements_recomposes() {
        let mut rng = TestRng(21);
        for &(b, l) in &[(7u32, 8usize), (5, 11), (16, 2), (6, 4)] {
            let f: Vec<u64> = (0..D).map(|_| rng.residue()).collect();
            let mut a = [0u64; D];
            to_slots(&f, &mut a);
            let mut planes = vec![0u64; l * D];
            decompose_slots(&a, b, l, &mut planes, D);
            let mut back = [0u64; D];
            recompose_slots(&planes, b, l, D, &mut back);
            assert_eq!(back, a);
        }
        let small: Vec<u64> = (0..D).map(|i| lift(i as i64 - 64)).collect();
        assert_eq!(
            norm_sq_coeffs(&small),
            (0..D as i128).map(|i| (i - 64) * (i - 64)).sum::<i128>() as u128
        );
        assert_eq!(linf_coeffs(&small), 64);
    }

    /// The largest centred magnitude flags coefficients that are not residues, on both paths.
    #[test]
    fn non_residues_are_flagged() {
        for bad in [Q, Q + 1, u64::MAX, 1 << 63] {
            let mut f = vec![5u64; D];
            f[77] = bad;
            let mut out = vec![0u64; 2 * D];
            assert_eq!(
                decompose_coeffs_to_slots_coef(&f, 16, 2, &mut out, None, D),
                u64::MAX
            );
            assert_eq!(decompose_generic(&f, 16, 2, &mut out, None, D), u64::MAX);
        }
    }

    /// The planes without coefficients (the fused SIMD kernel where it runs) equal the planes
    /// computed digit by digit, on edge values and on random inputs of every size, and the
    /// coefficients equal [`digits_of`] where the digits fit `i32`.
    #[test]
    fn planes_with_and_without_coefficients_agree() {
        let mut rng = TestRng(22);
        let edges = [
            0,
            1,
            Q - 1,
            Q / 2,
            Q / 2 + 1,
            (1 << 30) - 1,
            Q - (1 << 30) + 1,
            1 << 15,
            Q - (1 << 15),
        ];
        for &(b, l) in &[
            (16u32, 2usize),
            (7, 8),
            (5, 11),
            (6, 4),
            (8, 2),
            (9, 2),
            (10, 2),
            (7, 2),
            (12, 5),
            (31, 2),
            (16, 1),
        ] {
            let k = offset(b, l);
            for t in 0..40 {
                let f: Vec<u64> = (0..D)
                    .map(|i| match t {
                        0 => edges[i % edges.len()],
                        1 => lift(-(i as i64)),
                        _ => lift(center(rng.residue()) >> (rng.next() % 50)),
                    })
                    .collect();
                let stride = D + 8 * (t % 3);
                let mut fused = vec![0u64; l * stride];
                let mut plain = vec![0u64; l * stride];
                let m1 = decompose_coeffs_to_slots_coef(&f, b, l, &mut fused, None, stride);
                let m2 = decompose_generic(&f, b, l, &mut plain, None, stride);
                assert_eq!(fused, plain, "b={b} l={l} t={t}");
                let largest = f.iter().map(|&x| center(x).unsigned_abs()).max().unwrap();
                assert_eq!((m1, m2), (largest, largest));
                let mut d = [0i64; MAX_CHUNKS];
                let fits = f.iter().all(|&x| {
                    digits_of(center(x), b, l, k, &mut d);
                    d[..l].iter().all(|&v| i32::try_from(v).is_ok())
                });
                if !fits {
                    continue;
                }
                let mut with = vec![0u64; l * stride];
                let mut coef = vec![0i32; l * stride];
                decompose_coeffs_to_slots_coef(&f, b, l, &mut with, Some(&mut coef), stride);
                assert_eq!(with, plain, "b={b} l={l} t={t}");
                let mut only = vec![0i32; l * stride];
                digit_coefficients(&f, b, l, &mut only, stride);
                assert_eq!(only, coef);
                for (j, &x) in f.iter().enumerate() {
                    digits_of(center(x), b, l, k, &mut d);
                    for i in 0..l {
                        assert_eq!(i64::from(coef[i * stride + j]), d[i]);
                    }
                }
            }
        }
    }
}
