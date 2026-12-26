//! RoKoko's arithmetic modulo $`q=2^{50}-2687`$ with AVX-512 IFMA, on slot vectors (128 words:
//! the 64 values $`h_0`$, then the 64 values $`h_1`$, slot $`j`$ being $`h_{0,j}+h_{1,j}Y`$ in
//! $`\mathbb Z_q[Y]/(Y^2-3)`$; `rokoko::ring`).
//!
//! A slot product is $`(a_0b_0+a_1\cdot3b_1)+(a_0b_1+a_1b_0)Y`$, each product of residues below
//! $`2^{50}`$ taken by `vpmadd52luq` and `vpmadd52huq` as its low and high 52-bit halves into
//! separate 64-bit lanes. Sums of halves are reduced at the end ([`reduce52`]), or for long sums
//! moved into 128-bit lanes every [`FLUSH`] terms. The products are congruent to the scalar
//! code's modulo $`q`$ ($`3b_1`$ is reduced first), so every reduced output equals it.
use super::lanes::{csub, load, splat, store};
use core::arch::x86_64::*;

const Q: u64 = (1 << 50) - 2687;
const MASK50: u64 = (1 << 50) - 1;
/// $`2^{50}\bmod q`$.
const FOLD: u64 = 2687;
/// $`2^{52}\bmod q`$.
const FOLD52: u64 = 4 * 2687;
/// Terms per accumulation before the halves move into 128-bit lanes: each term adds two low
/// halves below $`2^{52}`$, so 1024 terms stay below $`2^{63}`$.
const FLUSH: usize = 1024;
/// Terms per block: the block's elements stay in L1 while all eight chunks of slots run over
/// them, so each element is read from memory once and in order.
const BLOCK: usize = 16;

/// $`3x\bmod q`$ for $`x<q`$.
#[inline]
#[target_feature(enable = "avx512f")]
fn triple(x: __m512i, q: __m512i) -> __m512i {
    let t = csub(_mm512_add_epi64(x, x), q);
    csub(_mm512_add_epi64(t, x), q)
}

/// $`(b-a)\bmod q`$ for $`a,b<q`$.
#[inline]
#[target_feature(enable = "avx512f")]
fn sub_mod(b: __m512i, a: __m512i, q: __m512i) -> __m512i {
    let d = _mm512_sub_epi64(b, a);
    _mm512_min_epu64(d, _mm512_add_epi64(d, q))
}

/// $`(l+h2^{52})\bmod q`$ in $`[0,q)`$ for $`l<2^{63}`$ and $`h<2^{49}`$: with
/// $`l=l_0+l_12^{50}`$, the value is $`l_0+(l_1+4h)\cdot2687`$ modulo $`q`$, and
/// $`u=l_1+4h<2^{52}`$ multiplies by IFMA; the high half of $`u\cdot2687`$ (below $`2^{12}`$)
/// folds by $`2^{52}\equiv10748`$, and one more fold by $`2^{50}\equiv2687`$ and a subtraction
/// finish.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn reduce52(l: __m512i, h: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    let (m50, fold, fold52) = (splat(MASK50), splat(FOLD), splat(FOLD52));
    let l0 = _mm512_and_si512(l, m50);
    let u = _mm512_add_epi64(_mm512_srli_epi64::<50>(l), _mm512_slli_epi64::<2>(h));
    let x = _mm512_madd52lo_epu64(l0, u, fold);
    let y = _mm512_madd52hi_epu64(zero, u, fold);
    let s = _mm512_madd52lo_epu64(x, y, fold52);
    let r = _mm512_madd52lo_epu64(_mm512_and_si512(s, m50), _mm512_srli_epi64::<50>(s), fold);
    csub(r, splat(Q))
}

/// The eight lanes of `a[at..at + 8]`.
#[inline]
#[target_feature(enable = "avx512f")]
fn at(a: &[u64], at: usize) -> __m512i {
    load(a[at..at + 8].try_into().expect("8 words"))
}

/// Accumulate the halves of $`x_0y_0+x_1y_1'`$ and $`x_0y_1+x_1y_0`$ ($`y_1'=3y_1\bmod q`$).
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
#[allow(clippy::too_many_arguments)]
fn slot_mac(
    acc: &mut [__m512i; 4],
    x0: __m512i,
    x1: __m512i,
    y0: __m512i,
    y1: __m512i,
    y1t: __m512i,
) {
    acc[0] = _mm512_madd52lo_epu64(acc[0], x0, y0);
    acc[1] = _mm512_madd52hi_epu64(acc[1], x0, y0);
    acc[0] = _mm512_madd52lo_epu64(acc[0], x1, y1t);
    acc[1] = _mm512_madd52hi_epu64(acc[1], x1, y1t);
    acc[2] = _mm512_madd52lo_epu64(acc[2], x0, y1);
    acc[3] = _mm512_madd52hi_epu64(acc[3], x0, y1);
    acc[2] = _mm512_madd52lo_epu64(acc[2], x1, y0);
    acc[3] = _mm512_madd52hi_epu64(acc[3], x1, y0);
}

/// Add the halves of chunk `c` (slots $`8c..8c+8`$) into the 128-bit lanes.
#[inline]
#[target_feature(enable = "avx512f")]
fn flush(sums: &mut [u128], c: usize, acc: &[__m512i; 4]) {
    let mut v = [[0u64; 8]; 4];
    for (o, a) in v.iter_mut().zip(acc) {
        store(o, *a);
    }
    for i in 0..8 {
        sums[8 * c + i] += u128::from(v[0][i]) + (u128::from(v[1][i]) << 52);
        sums[64 + 8 * c + i] += u128::from(v[2][i]) + (u128::from(v[3][i]) << 52);
    }
}

/// `sums += sum_t a_t ⊙ b_t` for `n` slot vectors at strides `sa` and `sb` (in words): the
/// scalar code's integers exactly. By Karatsuba in each slot, three products of residues below
/// $`2q<2^{51}`$: $`S_0=\sum a_0b_0`$, $`S_1=\sum a_1b_1`$, $`P=\sum(a_0+a_1)(b_0+b_1)`$, and
/// at the end $`S_0+3S_1`$ and $`P-S_0-S_1=\sum a_0b_1+a_1b_0`$.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn mac(sums: &mut [u128], a: &[u64], sa: usize, b: &[u64], sb: usize, n: usize) {
    assert!(sums.len() == 128);
    assert!(n == 0 || (a.len() >= (n - 1) * sa + 128 && b.len() >= (n - 1) * sb + 128));
    let zero = _mm512_setzero_si512();
    let (pa0, pb0) = (a.as_ptr(), b.as_ptr());
    let mut t0 = 0;
    while t0 < n {
        // Each term adds one low half below 2^52 to each accumulator: 2048 terms fit.
        let t1 = (t0 + 2 * FLUSH).min(n);
        let mut acc = [[zero; 6]; 8];
        for b0 in (t0..t1).step_by(BLOCK) {
            let b1 = (b0 + BLOCK).min(t1);
            for (c, accs) in acc.iter_mut().enumerate() {
                let [mut s0l, mut s0h, mut s1l, mut s1h, mut pl, mut ph] = *accs;
                for t in b0..b1 {
                    // SAFETY: t < n, so t sa + 8 c + 64 + 8 <= (n - 1) sa + 128 <= a.len(),
                    // as asserted above, and likewise for b.
                    let (x0, x1, y0, y1) = unsafe {
                        let pa = pa0.add(t * sa + 8 * c);
                        let pb = pb0.add(t * sb + 8 * c);
                        (
                            _mm512_loadu_si512(pa.cast()),
                            _mm512_loadu_si512(pa.add(64).cast()),
                            _mm512_loadu_si512(pb.cast()),
                            _mm512_loadu_si512(pb.add(64).cast()),
                        )
                    };
                    let (xs, ys) = (_mm512_add_epi64(x0, x1), _mm512_add_epi64(y0, y1));
                    s0l = _mm512_madd52lo_epu64(s0l, x0, y0);
                    s0h = _mm512_madd52hi_epu64(s0h, x0, y0);
                    s1l = _mm512_madd52lo_epu64(s1l, x1, y1);
                    s1h = _mm512_madd52hi_epu64(s1h, x1, y1);
                    pl = _mm512_madd52lo_epu64(pl, xs, ys);
                    ph = _mm512_madd52hi_epu64(ph, xs, ys);
                }
                *accs = [s0l, s0h, s1l, s1h, pl, ph];
            }
        }
        for (c, acc) in acc.iter().enumerate() {
            let mut v = [[0u64; 8]; 6];
            for (o, a) in v.iter_mut().zip(acc) {
                store(o, *a);
            }
            for i in 0..8 {
                let s0 = u128::from(v[0][i]) + (u128::from(v[1][i]) << 52);
                let s1 = u128::from(v[2][i]) + (u128::from(v[3][i]) << 52);
                let p = u128::from(v[4][i]) + (u128::from(v[5][i]) << 52);
                sums[8 * c + i] += s0 + 3 * s1;
                sums[64 + 8 * c + i] += p - s0 - s1;
            }
        }
        t0 = t1;
    }
}

/// `sums[k] += c ⊙ w[k]` for `k < count`, with `sums` holding for each `k` the four halves
/// (low and high of $`h_0`$, low and high of $`h_1`$) of 64 lanes, 256 words, and `w` the
/// `count` slot vectors. Each call adds two low halves below $`2^{52}`$ per lane, so up to 2048
/// calls fit.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn axpy(sums: &mut [u64], c: &[u64], w: &[u64], count: usize) {
    assert!(c.len() == 128 && w.len() >= count * 128 && sums.len() >= count * 256);
    let q = splat(Q);
    for chunk in 0..8 {
        let (y0, y1) = (at(c, 8 * chunk), at(c, 64 + 8 * chunk));
        let y1t = triple(y1, q);
        for k in 0..count {
            let base = k * 256 + 8 * chunk;
            let mut acc = [
                at(sums, base),
                at(sums, base + 64),
                at(sums, base + 128),
                at(sums, base + 192),
            ];
            let (x0, x1) = (at(w, k * 128 + 8 * chunk), at(w, k * 128 + 64 + 8 * chunk));
            slot_mac(&mut acc, x0, x1, y0, y1, y1t);
            for (part, v) in acc.iter().enumerate() {
                store(
                    (&mut sums[base + 64 * part..base + 64 * part + 8])
                        .try_into()
                        .expect("8 words"),
                    *v,
                );
            }
        }
    }
}

/// `out = a ⊙ b` for one slot vector each, reduced.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn mul(a: &[u64], b: &[u64], out: &mut [u64]) {
    assert!(a.len() == 128 && b.len() == 128 && out.len() == 128);
    let q = splat(Q);
    let zero = _mm512_setzero_si512();
    for c in 0..8 {
        let (x0, x1) = (at(a, 8 * c), at(a, 64 + 8 * c));
        let (y0, y1) = (at(b, 8 * c), at(b, 64 + 8 * c));
        let mut acc = [zero; 4];
        slot_mac(&mut acc, x0, x1, y0, y1, triple(y1, q));
        let (lo, hi) = out.split_at_mut(64);
        store(
            (&mut lo[8 * c..8 * c + 8]).try_into().expect("8 words"),
            reduce52(acc[0], acc[1]),
        );
        store(
            (&mut hi[8 * c..8 * c + 8]).try_into().expect("8 words"),
            reduce52(acc[2], acc[3]),
        );
    }
}

/// Fix one variable of a table of slot vectors in place: `t[p] = t[2p] + f (t[2p+1] - t[2p])`
/// for `p < half`, with $`f=f_0+f_1Y`$.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn fold(t: &mut [u64], half: usize, f0: u64, f1: u64) {
    assert!(t.len() >= 2 * half * 128);
    let q = splat(Q);
    let zero = _mm512_setzero_si512();
    let (g0, g1) = (splat(f0), splat(f1));
    let g1t = triple(g1, q);
    for p in 0..half {
        let mut out = [[0u64; 8]; 16];
        for c in 0..8 {
            let (e0, o0) = (at(t, 2 * p * 128 + 8 * c), at(t, 2 * p * 128 + 64 + 8 * c));
            let (e1, o1) = (
                at(t, (2 * p + 1) * 128 + 8 * c),
                at(t, (2 * p + 1) * 128 + 64 + 8 * c),
            );
            let (d0, d1) = (sub_mod(e1, e0, q), sub_mod(o1, o0, q));
            let mut acc = [zero; 4];
            slot_mac(&mut acc, d0, d1, g0, g1, g1t);
            store(
                &mut out[c],
                csub(_mm512_add_epi64(e0, reduce52(acc[0], acc[1])), q),
            );
            store(
                &mut out[8 + c],
                csub(_mm512_add_epi64(o0, reduce52(acc[2], acc[3])), q),
            );
        }
        for (c, o) in out.iter().enumerate() {
            let base = p * 128 + if c < 8 { 8 * c } else { 64 + 8 * (c - 8) };
            t[base..base + 8].copy_from_slice(o);
        }
    }
}

/// `out = a f` for the embedding of $`f=f_0+f_1Y`$ (residues): every slot times `f`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn mul_scalar(a: &[u64], f0: u64, f1: u64, out: &mut [u64]) {
    assert!(a.len() == 128 && out.len() == 128);
    let q = splat(Q);
    let zero = _mm512_setzero_si512();
    let (g0, g1) = (splat(f0), splat(f1));
    let g1t = triple(g1, q);
    for c in 0..8 {
        let (x0, x1) = (at(a, 8 * c), at(a, 64 + 8 * c));
        let mut acc = [zero; 4];
        slot_mac(&mut acc, x0, x1, g0, g1, g1t);
        let lo: &mut [u64; 8] = (&mut out[8 * c..8 * c + 8]).try_into().expect("8 words");
        store(lo, reduce52(acc[0], acc[1]));
        let hi: &mut [u64; 8] = (&mut out[64 + 8 * c..72 + 8 * c])
            .try_into()
            .expect("8 words");
        store(hi, reduce52(acc[2], acc[3]));
    }
}

/// [`fold`] out of place: `out[p] = t[2p] + f (t[2p+1] - t[2p])` for `p < half`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn fold_into(t: &[u64], out: &mut [u64], half: usize, f0: u64, f1: u64) {
    assert!(t.len() >= 2 * half * 128 && out.len() >= half * 128);
    let q = splat(Q);
    let zero = _mm512_setzero_si512();
    let (g0, g1) = (splat(f0), splat(f1));
    let g1t = triple(g1, q);
    for p in 0..half {
        for c in 0..8 {
            let (e0, o0) = (at(t, 2 * p * 128 + 8 * c), at(t, 2 * p * 128 + 64 + 8 * c));
            let (e1, o1) = (
                at(t, (2 * p + 1) * 128 + 8 * c),
                at(t, (2 * p + 1) * 128 + 64 + 8 * c),
            );
            let (d0, d1) = (sub_mod(e1, e0, q), sub_mod(o1, o0, q));
            let mut acc = [zero; 4];
            slot_mac(&mut acc, d0, d1, g0, g1, g1t);
            let lo: &mut [u64; 8] = (&mut out[p * 128 + 8 * c..p * 128 + 8 * c + 8])
                .try_into()
                .expect("8 words");
            store(lo, csub(_mm512_add_epi64(e0, reduce52(acc[0], acc[1])), q));
            let hi: &mut [u64; 8] = (&mut out[p * 128 + 64 + 8 * c..p * 128 + 72 + 8 * c])
                .try_into()
                .expect("8 words");
            store(hi, csub(_mm512_add_epi64(o0, reduce52(acc[2], acc[3])), q));
        }
    }
}

/// The sums of a sumcheck round over pairs $`p<`$ `half`: `c0 += a[2p] ⊙ w[2p]` and
/// `c2 += (a[2p+1] - a[2p]) ⊙ (w[2p+1] - w[2p])`, into 128-bit lanes.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn round_sums(a: &[u64], w: &[u64], half: usize, c0: &mut [u128], c2: &mut [u128]) {
    assert!(c0.len() == 128 && c2.len() == 128);
    assert!(a.len() >= 2 * half * 128 && w.len() >= 2 * half * 128);
    let q = splat(Q);
    let zero = _mm512_setzero_si512();
    let mut p0 = 0;
    while p0 < half {
        let p1 = (p0 + FLUSH).min(half);
        let mut s0 = [[zero; 4]; 8];
        let mut s2 = [[zero; 4]; 8];
        for b0 in (p0..p1).step_by(BLOCK / 2) {
            let b1 = (b0 + BLOCK / 2).min(p1);
            for c in 0..8 {
                for p in b0..b1 {
                    let (i0, i1) = (2 * p * 128 + 8 * c, (2 * p + 1) * 128 + 8 * c);
                    let (a0e, a0o, a1e, a1o) =
                        (at(a, i0), at(a, i0 + 64), at(a, i1), at(a, i1 + 64));
                    let (w0e, w0o, w1e, w1o) =
                        (at(w, i0), at(w, i0 + 64), at(w, i1), at(w, i1 + 64));
                    slot_mac(&mut s0[c], a0e, a0o, w0e, w0o, triple(w0o, q));
                    let (ade, ado) = (sub_mod(a1e, a0e, q), sub_mod(a1o, a0o, q));
                    let (wde, wdo) = (sub_mod(w1e, w0e, q), sub_mod(w1o, w0o, q));
                    slot_mac(&mut s2[c], ade, ado, wde, wdo, triple(wdo, q));
                }
            }
        }
        for c in 0..8 {
            flush(c0, c, &s0[c]);
            flush(c2, c, &s2[c]);
        }
        p0 = p1;
    }
}

/// The constants of RoKoko's slot transforms: the twiddles $`\zeta^{\mathrm{brv}_6(k)}`$ and
/// their inverses, the scales of the odd half ($`\mu_j`$ forward, $`\mu_j^{-1}/64`$ backward)
/// and $`1/64`$, each with its Shoup constant in base $`2^{52}`$.
#[doc(hidden)]
pub struct SlotTables {
    #[doc(hidden)]
    pub zetas: [u64; 64],
    #[doc(hidden)]
    pub zetas_s: [u64; 64],
    #[doc(hidden)]
    pub zinv: [u64; 64],
    #[doc(hidden)]
    pub zinv_s: [u64; 64],
    #[doc(hidden)]
    pub mu: [u64; 64],
    #[doc(hidden)]
    pub mu_s: [u64; 64],
    #[doc(hidden)]
    pub mu_back: [u64; 64],
    #[doc(hidden)]
    pub mu_back_s: [u64; 64],
    #[doc(hidden)]
    pub inv64: u64,
    #[doc(hidden)]
    pub inv64_s: u64,
}

/// $`yw\bmod q`$ in $`[0,2q)`$ for $`y<2^{52}`$ by Shoup's method in base $`2^{52}`$.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn shoup52(y: __m512i, w: __m512i, ws: __m512i) -> __m512i {
    let zero = _mm512_setzero_si512();
    let k = _mm512_madd52hi_epu64(zero, y, ws);
    let low = _mm512_madd52lo_epu64(zero, y, w);
    _mm512_and_si512(
        _mm512_madd52lo_epu64(low, k, splat((1 << 52) - Q)),
        splat((1 << 52) - 1),
    )
}

/// Cooley-Tukey with inputs below $`4q`$: outputs $`(u+t,u+2q-t)`$ below $`4q`$, with
/// $`u=x\bmod2q`$ and $`t=yw\bmod q`$ in $`[0,2q)`$ ([`shoup52`] takes any $`y<4q<2^{52}`$).
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn ct(x: __m512i, y: __m512i, w: __m512i, ws: __m512i) -> (__m512i, __m512i) {
    let q2 = splat(2 * Q);
    let u = csub(x, q2);
    let t = shoup52(y, w, ws);
    (
        _mm512_add_epi64(u, t),
        _mm512_sub_epi64(_mm512_add_epi64(u, q2), t),
    )
}

/// Gentleman-Sande with inputs below $`2q`$: $`((x+y)\bmod2q,(x-y)w)`$, outputs below $`2q`$
/// ($`x-y+2q<4q`$ goes to [`shoup52`] unreduced).
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn gs(x: __m512i, y: __m512i, w: __m512i, ws: __m512i) -> (__m512i, __m512i) {
    let q2 = splat(2 * Q);
    let s = csub(_mm512_add_epi64(x, y), q2);
    let d = _mm512_sub_epi64(_mm512_add_epi64(x, q2), y);
    (s, shoup52(d, w, ws))
}

use super::lanes::lanes;
use super::ntt_avx512::{BY1, BY2, BY4, small_twiddles};

/// The negacyclic transform of 64 values in 8 registers (value $`8v+l`$ in lane $`l`$ of
/// register $`v`$), outputs below $`4q`$ in the bit-reversed order of the scalar code.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn ntt64(v: &mut [__m512i; 8], t: &SlotTables) {
    let tw = |k: usize| (splat(t.zetas[k]), splat(t.zetas_s[k]));
    let (w, ws) = tw(1);
    for j in 0..4 {
        (v[j], v[j + 4]) = ct(v[j], v[j + 4], w, ws);
    }
    for (b, base) in [(0usize, 0usize), (1, 4)] {
        let (w, ws) = tw(2 + b);
        for j in base..base + 2 {
            (v[j], v[j + 2]) = ct(v[j], v[j + 2], w, ws);
        }
    }
    for i in 0..4 {
        let (w, ws) = tw(4 + i);
        (v[2 * i], v[2 * i + 1]) = ct(v[2 * i], v[2 * i + 1], w, ws);
    }
    for (len, regroup) in [(4usize, &BY4), (2, &BY2), (1, &BY1)] {
        let k0 = 32 / len;
        let (sx, sy) = (lanes(regroup.x), lanes(regroup.y));
        let (ja, jb) = (lanes(regroup.a), lanes(regroup.b));
        for i in 0..4 {
            let x = _mm512_permutex2var_epi64(v[2 * i], sx, v[2 * i + 1]);
            let y = _mm512_permutex2var_epi64(v[2 * i], sy, v[2 * i + 1]);
            let w = small_twiddles(&t.zetas, k0, len, i);
            let ws = small_twiddles(&t.zetas_s, k0, len, i);
            let (x, y) = ct(x, y, w, ws);
            v[2 * i] = _mm512_permutex2var_epi64(x, ja, y);
            v[2 * i + 1] = _mm512_permutex2var_epi64(x, jb, y);
        }
    }
}

/// The inverse of [`ntt64`] without $`1/64`$, inputs below $`2q`$, outputs below $`2q`$.
#[inline]
#[target_feature(enable = "avx512f,avx512ifma")]
fn intt64(v: &mut [__m512i; 8], t: &SlotTables) {
    let tw = |k: usize| (splat(t.zinv[k]), splat(t.zinv_s[k]));
    for (len, regroup) in [(1usize, &BY1), (2, &BY2), (4, &BY4)] {
        let k0 = 32 / len;
        let (sx, sy) = (lanes(regroup.x), lanes(regroup.y));
        let (ja, jb) = (lanes(regroup.a), lanes(regroup.b));
        for i in 0..4 {
            let x = _mm512_permutex2var_epi64(v[2 * i], sx, v[2 * i + 1]);
            let y = _mm512_permutex2var_epi64(v[2 * i], sy, v[2 * i + 1]);
            let w = small_twiddles(&t.zinv, k0, len, i);
            let ws = small_twiddles(&t.zinv_s, k0, len, i);
            let (x, y) = gs(x, y, w, ws);
            v[2 * i] = _mm512_permutex2var_epi64(x, ja, y);
            v[2 * i + 1] = _mm512_permutex2var_epi64(x, jb, y);
        }
    }
    for i in 0..4 {
        let (w, ws) = tw(4 + i);
        (v[2 * i], v[2 * i + 1]) = gs(v[2 * i], v[2 * i + 1], w, ws);
    }
    for (b, base) in [(0usize, 0usize), (1, 4)] {
        let (w, ws) = tw(2 + b);
        for j in base..base + 2 {
            (v[j], v[j + 2]) = gs(v[j], v[j + 2], w, ws);
        }
    }
    let (w, ws) = tw(1);
    for j in 0..4 {
        (v[j], v[j + 4]) = gs(v[j], v[j + 4], w, ws);
    }
}

/// The slots of the coefficients `f` (natural order, residues) into `out`: the even and odd
/// coefficients split by lane permutes, both transformed, the odd half scaled by $`\mu_j`$.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn to_slots(t: &SlotTables, f: &[u64], out: &mut [u64]) {
    assert!(f.len() == 128 && out.len() == 128);
    let (even, odd) = (
        lanes([0, 2, 4, 6, 8, 10, 12, 14]),
        lanes([1, 3, 5, 7, 9, 11, 13, 15]),
    );
    let zero = _mm512_setzero_si512();
    let (mut e, mut o) = ([zero; 8], [zero; 8]);
    for j in 0..8 {
        let (a, b) = (at(f, 16 * j), at(f, 16 * j + 8));
        e[j] = _mm512_permutex2var_epi64(a, even, b);
        o[j] = _mm512_permutex2var_epi64(a, odd, b);
    }
    ntt64(&mut e, t);
    ntt64(&mut o, t);
    let (q, q2) = (splat(Q), splat(2 * Q));
    for j in 0..8 {
        let ev = csub(csub(e[j], q2), q);
        let ov = csub(shoup52(o[j], at(&t.mu, 8 * j), at(&t.mu_s, 8 * j)), q);
        store(
            (&mut out[8 * j..8 * j + 8]).try_into().expect("8 words"),
            ev,
        );
        store(
            (&mut out[64 + 8 * j..64 + 8 * j + 8])
                .try_into()
                .expect("8 words"),
            ov,
        );
    }
}

/// The coefficients (natural order) of the slots `a` into `out`, the inverse of [`to_slots`].
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn from_slots(t: &SlotTables, a: &[u64], out: &mut [u64]) {
    assert!(a.len() == 128 && out.len() == 128);
    let zero = _mm512_setzero_si512();
    let q = splat(Q);
    let (inv, inv_s) = (splat(t.inv64), splat(t.inv64_s));
    let (mut e, mut o) = ([zero; 8], [zero; 8]);
    for j in 0..8 {
        e[j] = shoup52(at(a, 8 * j), inv, inv_s);
        o[j] = shoup52(
            at(a, 64 + 8 * j),
            at(&t.mu_back, 8 * j),
            at(&t.mu_back_s, 8 * j),
        );
    }
    intt64(&mut e, t);
    intt64(&mut o, t);
    let (lo, hi) = (
        lanes([0, 8, 1, 9, 2, 10, 3, 11]),
        lanes([4, 12, 5, 13, 6, 14, 7, 15]),
    );
    for j in 0..8 {
        let (ev, ov) = (csub(e[j], q), csub(o[j], q));
        store(
            (&mut out[16 * j..16 * j + 8]).try_into().expect("8 words"),
            _mm512_permutex2var_epi64(ev, lo, ov),
        );
        store(
            (&mut out[16 * j + 8..16 * j + 16])
                .try_into()
                .expect("8 words"),
            _mm512_permutex2var_epi64(ev, hi, ov),
        );
    }
}

/// The `chunks` digit planes in base $`2^b`$ of the centred coefficients `f` (natural order),
/// each in slots at `out[i * stride..]`: the digits of [`crate::math::digits::Pow2`] and
/// RoKoko's `to_slots`, fused. The even and odd coefficients are split once, then each plane's digits are cut in
/// registers, lifted into $`[0,q)`$ and transformed. Returns the largest $`|c|`$ of the centred
/// coefficients, `u64::MAX` if one of `f` is not below $`q`$.
#[target_feature(enable = "avx512f,avx512ifma")]
pub(super) fn decompose_to_slots(
    t: &SlotTables,
    f: &[u64],
    b: u32,
    chunks: usize,
    out: &mut [u64],
    stride: usize,
) -> u64 {
    assert!(f.len() == 128 && (1..=16).contains(&chunks) && b >= 1 && b * chunks as u32 <= 62);
    assert!(out.len() >= (chunks - 1) * stride + 128);
    let half = 1i64 << (b - 1);
    let k: i64 = (0..chunks).map(|i| half << (b as usize * i)).sum();
    let (even, odd) = (
        lanes([0, 2, 4, 6, 8, 10, 12, 14]),
        lanes([1, 3, 5, 7, 9, 11, 13, 15]),
    );
    let (q, q2) = (splat(Q), splat(2 * Q));
    let half_q = splat(Q / 2);
    let kv = _mm512_set1_epi64(k);
    let zero = _mm512_setzero_si512();
    // s = centred + K, split into even and odd coefficients, and the largest |centred|.
    let (mut se, mut so) = ([zero; 8], [zero; 8]);
    let mut largest = zero;
    let all = _mm512_set1_epi64(-1);
    for j in 0..8 {
        let (a, bb) = (at(f, 16 * j), at(f, 16 * j + 8));
        let mut centre = |x: __m512i| {
            let m = _mm512_cmpgt_epu64_mask(x, half_q);
            let c = _mm512_mask_sub_epi64(x, m, x, q);
            let invalid = _mm512_cmpge_epu64_mask(x, q);
            largest = _mm512_max_epu64(
                largest,
                _mm512_mask_mov_epi64(_mm512_abs_epi64(c), invalid, all),
            );
            _mm512_add_epi64(c, kv)
        };
        se[j] = centre(_mm512_permutex2var_epi64(a, even, bb));
        so[j] = centre(_mm512_permutex2var_epi64(a, odd, bb));
    }
    let mask = _mm512_set1_epi64((1i64 << b) - 1);
    let hv = _mm512_set1_epi64(half);
    for i in 0..chunks {
        let shift = _mm512_set1_epi64((b as usize * i) as i64);
        let digit = |x: __m512i| {
            let s = _mm512_srav_epi64(x, shift);
            let d = if i + 1 < chunks {
                _mm512_and_si512(s, mask)
            } else {
                s
            };
            let d = _mm512_sub_epi64(d, hv);
            // Lift: d < 0 gets q added (digits are below q in magnitude).
            let neg = _mm512_cmplt_epi64_mask(d, zero);
            _mm512_mask_add_epi64(d, neg, d, q)
        };
        let (mut e, mut o) = ([zero; 8], [zero; 8]);
        for j in 0..8 {
            e[j] = digit(se[j]);
            o[j] = digit(so[j]);
        }
        ntt64(&mut e, t);
        ntt64(&mut o, t);
        let base = i * stride;
        for j in 0..8 {
            let ev = csub(csub(e[j], q2), q);
            let ov = csub(shoup52(o[j], at(&t.mu, 8 * j), at(&t.mu_s, 8 * j)), q);
            store(
                (&mut out[base + 8 * j..base + 8 * j + 8])
                    .try_into()
                    .expect("8 words"),
                ev,
            );
            store(
                (&mut out[base + 64 + 8 * j..base + 64 + 8 * j + 8])
                    .try_into()
                    .expect("8 words"),
                ov,
            );
        }
    }
    _mm512_reduce_max_epu64(largest)
}
