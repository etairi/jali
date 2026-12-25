//! The kernels of [`super::Lanes`] with AVX2, in unsigned lanes.
//!
//! Let $`p<2^{31}/3`$ be one of the primes, so $`6p<2^{32}`$. The product of a lane
//! $`x<2^{32}`$ by a twiddle $`w<p`$ takes its Shoup constant $`w'=\lfloor w2^{32}/p\rfloor`$:
//! $`xw-\lfloor xw'/2^{32}\rfloor p`$ lies in $`[0,p+xp/2^{32})`$, below $`2p`$, so it is exact
//! modulo $`2^{32}`$ ([`mul`]). The minimum of $`x`$ and $`x-m`$ modulo $`2^{32}`$ subtracts
//! $`m`$ from the lanes that reach it ([`csub`]).
//!
//! The lanes of a forward transform stay below $`6p`$: a butterfly brings $`x`$ below $`3p`$ and
//! returns $`x+yw`$ and $`x+2p-yw`$, below $`5p`$. Those of an inverse stay below $`2p`$: a
//! butterfly returns $`x+y`$ less $`2p`$ if it reaches it, and $`(x+2p-y)w`$. A transform ends
//! below $`p`$, so a product of two is below $`p^2`$.
use super::{Double, Prime, Word, p_inv};
use core::arch::x86_64::*;

/// Eight lanes.
type V = __m256i;

/// A sum of 30 products is below $`5p2^{32}`$, as $`5\cdot2^{32}>30p`$, and [`montgomery`]
/// takes it to a value below $`6p`$.
pub(super) const LIMIT: u32 = 30;
/// [`reduce`] leaves a high word below $`p`$, a sum below $`p2^{32}<6.002p^2`$.
pub(super) const REDUCED: u32 = 7;

pub(super) fn detected() -> bool {
    std::is_x86_feature_detected!("avx2")
}

/// The Shoup constant of `w`.
fn shoup(w: u32, p: u32) -> u32 {
    ((u64::from(w) << 32) / u64::from(p)) as u32
}

/// Eight twiddles, then their Shoup constants.
#[derive(Debug)]
#[repr(align(32))]
struct Eight([u32; 16]);

/// The twiddles of a transform in one direction: the passes before the blocks, group after
/// group, each twiddle followed by its Shoup constant, a leading radix-2 stage as a group of
/// one, then for each block of 64 coefficients the seven twiddles of its first three stages and
/// for the eight groups of its last three stages the seven twiddles of each, side by side.
#[derive(Debug)]
pub(super) struct Tables {
    passes: Vec<[u32; 6]>,
    outer: Vec<[u32; 14]>,
    inner: Vec<[Eight; 7]>,
}

impl Tables {
    pub(super) fn new(zetas: &[u32], p: u32) -> Self {
        let d = zetas.len();
        let triple = |k: usize| {
            let (a, b, c) = (zetas[k], zetas[2 * k], zetas[2 * k + 1]);
            [a, shoup(a, p), b, shoup(b, p), c, shoup(c, p)]
        };
        let (mut passes, mut groups) = (Vec::new(), 1);
        if d.trailing_zeros() % 2 == 1 {
            passes.push([zetas[1], shoup(zetas[1], p), 0, 0, 0, 0]);
            groups = 2;
        }
        while groups < d / 64 {
            passes.extend((groups..2 * groups).map(triple));
            groups *= 4;
        }
        // Twiddle i of the three stages below group k: zeta_k, zeta_2k, zeta_(2k+1), zeta_4k, ...
        let below = |k: usize, i: usize| match i {
            0 => zetas[k],
            1 | 2 => zetas[2 * k + i - 1],
            _ => zetas[4 * k + i - 3],
        };
        let blocks = d / 64..d / 32;
        Self {
            passes,
            outer: blocks
                .clone()
                .map(|k| {
                    core::array::from_fn(|i| {
                        let w = below(k, i / 2);
                        if i % 2 == 0 { w } else { shoup(w, p) }
                    })
                })
                .collect(),
            inner: blocks
                .map(|k| {
                    core::array::from_fn(|i| {
                        Eight(core::array::from_fn(|lane| {
                            let w = below(8 * k + lane % 8, i);
                            if lane < 8 { w } else { shoup(w, p) }
                        }))
                    })
                })
                .collect(),
        }
    }
}

/// The constants of one prime.
#[derive(Debug)]
pub(super) struct Plan {
    p: u32,
    /// $`p^{-1}\bmod2^{32}`$.
    p_inv: u32,
    prime: &'static Prime,
    /// The scaling factor $`\sigma`$ of the inverse and $`\sigma\zeta_1^{-1}`$, each with its
    /// Shoup constant.
    last: [u32; 4],
    /// For the residues of coefficients: $`2^{32}\bmod p`$ with its Shoup constant and
    /// $`-q\bmod p`$.
    lift: [u32; 3],
    /// $`2^{32}`$, $`2^{64}`$, $`2^{96}`$ and $`2^{128}`$ modulo $`p`$, for those of two words.
    powers: [u32; 4],
}

impl Plan {
    pub(super) fn new(prime: &'static Prime, scale: u32, q_mod_p: u32) -> Self {
        let p = prime.p;
        let scaled = u64::from(scale) * u64::from(prime.last[0]) % u64::from(p);
        let (scaled, wrap) = (scaled as u32, ((1u64 << 32) % u64::from(p)) as u32);
        Self {
            p,
            p_inv: p_inv(p),
            prime,
            last: [scale, shoup(scale, p), scaled, shoup(scaled, p)],
            lift: [wrap, shoup(wrap, p), (p - q_mod_p) % p],
            powers: core::array::from_fn(|i| {
                (0..=i).fold(1u64, |acc, _| (acc << 32) % u64::from(p)) as u32
            }),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(x: &[u64; 4]) -> V {
    // SAFETY: 32 readable bytes, and the load needs no alignment.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}
#[inline]
#[target_feature(enable = "avx2")]
fn store(x: &mut [u64; 4], v: V) {
    // SAFETY: 32 writable bytes, and the store needs no alignment.
    unsafe { _mm256_storeu_si256(x.as_mut_ptr().cast(), v) }
}
#[inline]
#[target_feature(enable = "avx2")]
fn splat(x: u32) -> V {
    _mm256_set1_epi32(x as i32)
}
#[inline]
#[target_feature(enable = "avx2")]
fn add(x: V, y: V) -> V {
    _mm256_add_epi32(x, y)
}
#[inline]
#[target_feature(enable = "avx2")]
fn sub(x: V, y: V) -> V {
    _mm256_sub_epi32(x, y)
}
/// The odd lanes in the place of the even ones.
#[inline]
#[target_feature(enable = "avx2")]
fn odd(x: V) -> V {
    _mm256_srli_epi64::<32>(x)
}
/// The high words of 64-bit lanes for the even and for the odd coefficients, in order.
#[inline]
#[target_feature(enable = "avx2")]
fn high_words(even: V, odds: V) -> V {
    _mm256_blend_epi32::<0b1010_1010>(odd(even), odds)
}
/// The low and the high words of eight 64-bit lanes, in order.
#[inline]
#[target_feature(enable = "avx2")]
fn words(x: V, y: V) -> (V, V) {
    let (x, y) = (_mm256_castsi256_ps(x), _mm256_castsi256_ps(y));
    let order = |v| _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(v));
    let low = order(_mm256_shuffle_ps::<0b10_00_10_00>(x, y));
    (low, order(_mm256_shuffle_ps::<0b11_01_11_01>(x, y)))
}
/// $`x-m`$ if $`x\ge m`$, $`x`$ otherwise.
#[inline]
#[target_feature(enable = "avx2")]
fn csub(x: V, m: V) -> V {
    _mm256_min_epu32(x, sub(x, m))
}

/// $`p`$, $`2p`$ and $`3p`$ in every lane.
#[derive(Clone, Copy)]
struct Multiples([V; 3]);
impl Multiples {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new(p: u32) -> Self {
        Self([splat(p), splat(2 * p), splat(3 * p)])
    }
}

/// Twiddles for each lane with their Shoup constants for the even lanes and for the odd ones.
#[derive(Clone, Copy)]
struct Twiddle {
    w: V,
    even: V,
    odd: V,
}
/// The twiddle `pair[0]` with the constant `pair[1]` for every lane.
#[inline]
#[target_feature(enable = "avx2")]
fn one(pair: &[u32]) -> Twiddle {
    let ratio = splat(pair[1]);
    Twiddle {
        w: splat(pair[0]),
        even: ratio,
        odd: ratio,
    }
}
#[inline]
#[target_feature(enable = "avx2")]
fn eight(Eight(t): &Eight) -> Twiddle {
    // SAFETY: the array holds two vectors, and the loads need no alignment.
    let (w, even) = unsafe {
        let start: *const V = t.as_ptr().cast();
        (_mm256_loadu_si256(start), _mm256_loadu_si256(start.add(1)))
    };
    Twiddle {
        w,
        even,
        odd: odd(even),
    }
}

/// The products by a twiddle, below $`2p`$.
#[inline]
#[target_feature(enable = "avx2")]
fn mul(x: V, t: Twiddle, p: V) -> V {
    let h = high_words(_mm256_mul_epu32(x, t.even), _mm256_mul_epu32(odd(x), t.odd));
    sub(_mm256_mullo_epi32(x, t.w), _mm256_mullo_epi32(h, p))
}
/// The forward butterfly.
#[inline]
#[target_feature(enable = "avx2")]
fn forward2(x: V, y: V, t: Twiddle, Multiples([p, p2, p3]): Multiples) -> (V, V) {
    let (x, y) = (csub(x, p3), mul(y, t, p));
    (add(x, y), sub(add(x, p2), y))
}
/// The inverse butterfly.
#[inline]
#[target_feature(enable = "avx2")]
fn inverse2(x: V, y: V, t: Twiddle, Multiples([p, p2, _]): Multiples) -> (V, V) {
    (csub(add(x, y), p2), mul(sub(add(x, p2), y), t, p))
}
/// Three forward stages on eight vectors, with the twiddles of `Tables`.
#[inline]
#[target_feature(enable = "avx2")]
fn forward8(a: [V; 8], t: impl Fn(usize) -> Twiddle, m: Multiples) -> [V; 8] {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let w = t(0);
    let ((a0, a4), (a1, a5)) = (forward2(a0, a4, w, m), forward2(a1, a5, w, m));
    let ((a2, a6), (a3, a7)) = (forward2(a2, a6, w, m), forward2(a3, a7, w, m));
    let w = t(1);
    let ((a0, a2), (a1, a3)) = (forward2(a0, a2, w, m), forward2(a1, a3, w, m));
    let w = t(2);
    let ((a4, a6), (a5, a7)) = (forward2(a4, a6, w, m), forward2(a5, a7, w, m));
    let ((a0, a1), (a2, a3)) = (forward2(a0, a1, t(3), m), forward2(a2, a3, t(4), m));
    let ((a4, a5), (a6, a7)) = (forward2(a4, a5, t(5), m), forward2(a6, a7, t(6), m));
    [a0, a1, a2, a3, a4, a5, a6, a7]
}
/// Three inverse stages on eight vectors, with the twiddles of `Tables`, the last one by `last`.
#[inline]
#[target_feature(enable = "avx2")]
fn inverse8(
    a: [V; 8],
    t: impl Fn(usize) -> Twiddle,
    last: impl Fn(V, V) -> (V, V),
    m: Multiples,
) -> [V; 8] {
    let [a0, a1, a2, a3, a4, a5, a6, a7] = a;
    let ((a0, a1), (a2, a3)) = (inverse2(a0, a1, t(3), m), inverse2(a2, a3, t(4), m));
    let ((a4, a5), (a6, a7)) = (inverse2(a4, a5, t(5), m), inverse2(a6, a7, t(6), m));
    let w = t(1);
    let ((a0, a2), (a1, a3)) = (inverse2(a0, a2, w, m), inverse2(a1, a3, w, m));
    let w = t(2);
    let ((a4, a6), (a5, a7)) = (inverse2(a4, a6, w, m), inverse2(a5, a7, w, m));
    let ((a0, a4), (a1, a5)) = (last(a0, a4), last(a1, a5));
    let ((a2, a6), (a3, a7)) = (last(a2, a6), last(a3, a7));
    [a0, a1, a2, a3, a4, a5, a6, a7]
}
/// The rows of an 8×8 matrix to its columns.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(a: [V; 8]) -> [V; 8] {
    let pairs = |x, y| (_mm256_unpacklo_epi32(x, y), _mm256_unpackhi_epi32(x, y));
    let ((a0, a1), (a2, a3)) = (pairs(a[0], a[1]), pairs(a[2], a[3]));
    let ((a4, a5), (a6, a7)) = (pairs(a[4], a[5]), pairs(a[6], a[7]));
    let fours = |x, y| (_mm256_unpacklo_epi64(x, y), _mm256_unpackhi_epi64(x, y));
    let ((b0, b1), (b2, b3)) = (fours(a0, a2), fours(a1, a3));
    let ((b4, b5), (b6, b7)) = (fours(a4, a6), fours(a5, a7));
    let low = |x, y| _mm256_permute2x128_si256::<0x20>(x, y);
    let high = |x, y| _mm256_permute2x128_si256::<0x31>(x, y);
    [
        low(b0, b4),
        low(b1, b5),
        low(b2, b6),
        low(b3, b7),
        high(b0, b4),
        high(b1, b5),
        high(b2, b6),
        high(b3, b7),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
fn load8(x: &[[u64; 4]; 8]) -> [V; 8] {
    [
        load(&x[0]),
        load(&x[1]),
        load(&x[2]),
        load(&x[3]),
        load(&x[4]),
        load(&x[5]),
        load(&x[6]),
        load(&x[7]),
    ]
}
#[inline]
#[target_feature(enable = "avx2")]
fn store8(x: &mut [[u64; 4]; 8], a: [V; 8]) {
    for (x, a) in x.iter_mut().zip(a) {
        store(x, a);
    }
}
/// `f` on the vectors at each index of the four quarters of `x`.
#[inline]
#[target_feature(enable = "avx2")]
fn pass(x: &mut [[u64; 4]], f: impl Fn([V; 4]) -> [V; 4]) {
    let (low, high) = x.split_at_mut(x.len() / 2);
    let (q0, q1) = low.split_at_mut(low.len() / 2);
    let (q2, q3) = high.split_at_mut(high.len() / 2);
    for (((x0, x1), x2), x3) in q0.iter_mut().zip(q1).zip(q2).zip(q3) {
        let c = f([load(x0), load(x1), load(x2), load(x3)]);
        store(x0, c[0]);
        store(x1, c[1]);
        store(x2, c[2]);
        store(x3, c[3]);
    }
}
/// `f` on the vectors at each index of the two halves of `x`.
#[inline]
#[target_feature(enable = "avx2")]
fn half_pass(x: &mut [[u64; 4]], f: impl Fn(V, V) -> (V, V)) {
    let (low, high) = x.split_at_mut(x.len() / 2);
    for (x, y) in low.iter_mut().zip(high) {
        let (a, b) = f(load(x), load(y));
        store(x, a);
        store(y, b);
    }
}

/// The transform modulo one prime of lanes below $`6p`$, in place, returned below $`p`$.
#[target_feature(enable = "avx2")]
fn transform(t: &Plan, a: &mut [u64]) {
    let m = Multiples::new(t.p);
    let (v, _) = a.as_chunks_mut::<4>();
    let t = &t.prime.forward;
    let (mut passes, mut groups) = (&t.passes[..], 1);
    if v.len().trailing_zeros() % 2 == 0 {
        let (w, rest) = passes.split_first().expect("the radix-2 stage");
        let w = one(w);
        half_pass(v, |x, y| forward2(x, y, w, m));
        (passes, groups) = (rest, 2);
    }
    while !passes.is_empty() {
        let (twiddles, rest) = passes.split_at(groups);
        for (group, w) in v.chunks_exact_mut(v.len() / groups).zip(twiddles) {
            let (w0, w1, w2) = (one(&w[..2]), one(&w[2..4]), one(&w[4..]));
            pass(group, |[a0, a1, a2, a3]| {
                let ((a0, a2), (a1, a3)) = (forward2(a0, a2, w0, m), forward2(a1, a3, w0, m));
                let ((a0, a1), (a2, a3)) = (forward2(a0, a1, w1, m), forward2(a2, a3, w2, m));
                [a0, a1, a2, a3]
            });
        }
        (passes, groups) = (rest, 4 * groups);
    }
    let tables = t.outer.iter().zip(&t.inner);
    for (x, (outer, inner)) in v.as_chunks_mut::<8>().0.iter_mut().zip(tables) {
        let a = forward8(load8(x), |i| one(&outer[2 * i..2 * i + 2]), m);
        let a = forward8(transpose(a), |i| eight(&inner[i]), m);
        let Multiples([p, p2, p3]) = m;
        for (x, a) in x.iter_mut().zip(a) {
            store(x, csub(csub(csub(a, p3), p2), p));
        }
    }
}

/// The inverse of [`transform`] for lanes below $`2p`$, times the factor $`\sigma`$ of
/// [`Plan::last`], in place, returned below $`2p`$.
#[target_feature(enable = "avx2")]
fn inverse(t: &Plan, a: &mut [u64]) {
    let m = Multiples::new(t.p);
    let (v, _) = a.as_chunks_mut::<4>();
    // The last stage multiplies both outputs, by sigma and by sigma zeta_1^-1.
    let (s0, s1) = (one(&t.last[..2]), one(&t.last[2..]));
    let scaled = |x, y| {
        let Multiples([p, p2, _]) = m;
        (mul(add(x, y), s0, p), mul(sub(add(x, p2), y), s1, p))
    };
    let t = &t.prime.inverse;
    let mut groups = v.len() / 8;
    let tables = t.outer.iter().zip(&t.inner);
    for (x, (outer, inner)) in v.as_chunks_mut::<8>().0.iter_mut().zip(tables) {
        let w = eight(&inner[0]);
        let a = inverse8(
            load8(x),
            |i| eight(&inner[i]),
            |x, y| inverse2(x, y, w, m),
            m,
        );
        let (a, twiddle) = (transpose(a), |i: usize| one(&outer[2 * i..2 * i + 2]));
        let a = if groups == 1 {
            inverse8(a, twiddle, scaled, m)
        } else {
            let w = twiddle(0);
            inverse8(a, twiddle, |x, y| inverse2(x, y, w, m), m)
        };
        store8(x, a);
    }
    let mut passes = &t.passes[..];
    while groups > 2 {
        groups /= 4;
        let (rest, twiddles) = passes.split_at(passes.len() - groups);
        for (group, w) in v.chunks_exact_mut(v.len() / groups).zip(twiddles) {
            let (w0, w1, w2) = (one(&w[..2]), one(&w[2..4]), one(&w[4..]));
            pass(group, |[a0, a1, a2, a3]| {
                let ((a0, a1), (a2, a3)) = (inverse2(a0, a1, w1, m), inverse2(a2, a3, w2, m));
                let ((a0, a2), (a1, a3)) = if groups == 1 {
                    (scaled(a0, a2), scaled(a1, a3))
                } else {
                    (inverse2(a0, a2, w0, m), inverse2(a1, a3, w0, m))
                };
                [a0, a1, a2, a3]
            });
        }
        passes = rest;
    }
    if groups == 2 {
        half_pass(v, scaled);
    }
}

/// Residues of the centred representatives of the coefficients `a` for each prime, into its
/// block of `out`, below $`6p`$. For $`q<2^{32}`$ that is $`x`$, or $`x+4p-q`$ for
/// $`x>q/2`$: $`q/2<2^{31}`$ is below $`3.001p`$, and $`x-q>-3.001p`$. For the others, with
/// $`x=l+h2^{32}`$: $`l`$ less $`3p`$ if it reaches it, at most $`2^{32}-1-3p<3.001p`$, plus
/// $`h(2^{32}\bmod p)`$ reduced below $`\frac32p`$ as $`h<2^{31}`$, plus $`-q\bmod p`$ for
/// $`x>q/2`$.
#[inline]
#[target_feature(enable = "avx2")]
fn lift<const K: usize>(t: &[Plan], q: u64, a: &[u64], out: &mut [u64]) {
    let mut blocks = out.chunks_exact_mut(a.len() / 2);
    let mut blocks: [_; K] = core::array::from_fn(|_| {
        let block = blocks.next().expect("a block for each prime");
        block.as_chunks_mut::<4>().0.iter_mut()
    });
    let (a, _) = a.as_chunks::<4>();
    let (a, _) = a.as_chunks::<2>();
    if q < 1 << 32 {
        let above = splat((q / 2 + 1) as u32);
        let offsets: [V; K] =
            core::array::from_fn(|j| splat((4 * u64::from(t[j].p)).wrapping_sub(q) as u32));
        for [x, y] in a {
            let (v, _) = words(load(x), load(y));
            let negative = _mm256_cmpeq_epi32(_mm256_max_epu32(v, above), v);
            for (block, offset) in blocks.iter_mut().zip(&offsets) {
                let r = add(v, _mm256_and_si256(negative, *offset));
                store(block.next().expect("as many vectors as `a`"), r);
            }
        }
        return;
    }
    let half = _mm256_set1_epi64x((q / 2) as i64);
    let constants: [(Twiddle, V, V); K] = core::array::from_fn(|j| {
        let plan = &t[j];
        (one(&plan.lift[..2]), splat(plan.lift[2]), splat(plan.p))
    });
    let p3: [V; K] = core::array::from_fn(|j| splat(3 * t[j].p));
    for [x, y] in a {
        let (x, y) = (load(x), load(y));
        let (low, high) = words(x, y);
        let (negative, _) = words(_mm256_cmpgt_epi64(x, half), _mm256_cmpgt_epi64(y, half));
        for ((block, (w, minus_q, p)), p3) in blocks.iter_mut().zip(&constants).zip(&p3) {
            let r = add(csub(low, *p3), mul(high, *w, *p));
            let r = add(r, _mm256_and_si256(negative, *minus_q));
            store(block.next().expect("as many vectors as `a`"), r);
        }
    }
}

/// [`super::Lanes::forward`].
#[target_feature(enable = "avx2")]
pub(super) fn forward(t: &[Plan], crt: &Word, a: &[u64], out: &mut [u64]) {
    match t.len() {
        2 => lift::<2>(t, crt.q, a, out),
        3 => lift::<3>(t, crt.q, a, out),
        4 => lift::<4>(t, crt.q, a, out),
        _ => lift::<5>(t, crt.q, a, out),
    }
    for (plan, block) in t.iter().zip(out.chunks_exact_mut(a.len() / 2)) {
        transform(plan, block);
    }
}

/// Residues of the centred representatives of coefficients of $`N`$ digits for each prime, into
/// its block of `out`, below $`5.3p`$: the sum of the products of the digits $`c_i`$ and
/// $`2^{32(i+1)}\bmod p`$, below $`(N-1+\frac14)2^{32}p\le\frac{13}42^{32}p`$ as the last digit is
/// below $`2^{30}`$, divided by $`2^{32}`$ ([`redc`]), plus $`-q\bmod p`$ for a coefficient above
/// $`q/2`$.
#[inline]
#[target_feature(enable = "avx2")]
fn lift_double<const N: usize>(t: &[Plan], q: u128, a: &[u128], out: &mut [u64]) {
    let half = q / 2;
    let sign = _mm256_set1_epi64x(i64::MIN);
    let low = _mm256_xor_si256(_mm256_set1_epi64x(half as i64), sign);
    let high = _mm256_set1_epi64x((half >> 64) as i64);
    let pair =
        |x: &u128, y: &u128| load(&[*x as u64, (*x >> 64) as u64, *y as u64, (*y >> 64) as u64]);
    // The low words, the high words and the signs of four coefficients, in order.
    let split = |[x0, x1, x2, x3]: &[u128; 4]| {
        let (x, y) = (pair(x0, x1), pair(x2, x3));
        let order = |v| _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
        let l = order(_mm256_unpacklo_epi64(x, y));
        let h = order(_mm256_unpackhi_epi64(x, y));
        let above = _mm256_cmpgt_epi64(_mm256_xor_si256(l, sign), low);
        let equal = _mm256_and_si256(_mm256_cmpeq_epi64(h, high), above);
        (l, h, _mm256_or_si256(_mm256_cmpgt_epi64(h, high), equal))
    };
    let (a4, _) = a.as_chunks::<4>();
    for (i, [x, y]) in a4.as_chunks::<2>().0.iter().enumerate() {
        let ((l0, h0, n0), (l1, h1, n1)) = (split(x), split(y));
        let ((c0, c1), (c2, c3)) = (words(l0, l1), words(h0, h1));
        let (negative, _) = words(n0, n1);
        let c = [c0, c1, c2, c3];
        let odds = [odd(c0), odd(c1), odd(c2), odd(c3)];
        for (plan, block) in t.iter().zip(out.chunks_exact_mut(a.len() / 2)) {
            let w = plan.powers;
            let sum = |c: &[V; 4]| {
                let times = |j: usize| _mm256_mul_epu32(c[j], splat(w[j]));
                let sum = _mm256_add_epi64(_mm256_add_epi64(times(0), times(1)), times(2));
                if N == 4 {
                    _mm256_add_epi64(sum, times(3))
                } else {
                    sum
                }
            };
            let r = redc(sum(&c), sum(&odds), splat(plan.p), splat(plan.p_inv));
            let r = add(r, _mm256_and_si256(negative, splat(plan.lift[2])));
            store(&mut block.as_chunks_mut::<4>().0[i], r);
        }
    }
}

/// [`super::Lanes::forward_double`].
#[target_feature(enable = "avx2")]
pub(super) fn forward_double(t: &[Plan], crt: &Double, a: &[u128], out: &mut [u64]) {
    if crt.three_digits() {
        lift_double::<3>(t, crt.q, a, out);
    } else {
        lift_double::<4>(t, crt.q, a, out);
    }
    for (plan, block) in t.iter().zip(out.chunks_exact_mut(a.len() / 2)) {
        transform(plan, block);
    }
}

/// [`super::Lanes::mac`]: products of 32-bit lanes added into 64-bit lanes, those of the even
/// lanes of eight in one vector and those of the odd ones in the next.
#[target_feature(enable = "avx2")]
pub(super) fn mac(sums: &mut [u64], a: &[u64], b: &[u64]) {
    let (a, b) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    let (sums, _) = sums.as_chunks_mut::<4>();
    for (([s0, s1], x), y) in sums.as_chunks_mut::<2>().0.iter_mut().zip(a).zip(b) {
        let (x, y) = (load(x), load(y));
        let (even, odds) = (_mm256_mul_epu32(x, y), _mm256_mul_epu32(odd(x), odd(y)));
        store(s0, _mm256_add_epi64(load(s0), even));
        store(s1, _mm256_add_epi64(load(s1), odds));
    }
}

/// [`super::Lanes::reduce`]: the high words, below $`6p`$, reduced below $`p`$, which takes a
/// multiple of $`2^{32}p`$ from each sum.
#[target_feature(enable = "avx2")]
pub(super) fn reduce(t: &[Plan], sums: &mut [u64]) {
    let words = sums.len() / t.len();
    for (plan, block) in t.iter().zip(sums.chunks_exact_mut(words)) {
        let high = |x: u32| _mm256_set1_epi64x((u64::from(x) << 32) as i64);
        let (p, p2, p3) = (high(plan.p), high(2 * plan.p), high(3 * plan.p));
        for s in block.as_chunks_mut::<4>().0 {
            store(s, csub(csub(csub(load(s), p3), p2), p));
        }
    }
}

/// The sums $`s<5p2^{32}`$ in the 64-bit lanes `even` and `odds` to $`s2^{-32}\bmod p`$ in
/// lanes below $`s/2^{32}+p`$, in order: the high word of $`s`$ less that of $`mp`$ with
/// $`m=sp^{-1}\bmod2^{32}`$, whose low words agree, plus $`p`$.
#[inline]
#[target_feature(enable = "avx2")]
fn redc(even: V, odds: V, p: V, p_inv: V) -> V {
    let multiple = |s| _mm256_mul_epu32(_mm256_mul_epu32(s, p_inv), p);
    let taken = high_words(multiple(even), multiple(odds));
    add(sub(high_words(even, odds), taken), p)
}

/// The sums $`s<5p2^{32}`$ of one prime to $`s2^{-32}\bmod p`$ in lanes below $`2p`$, into the
/// first half of the slice.
#[inline]
#[target_feature(enable = "avx2")]
fn montgomery(t: &Plan, sums: &mut [u64]) {
    let (Multiples([p, p2, p3]), p_inv) = (Multiples::new(t.p), splat(t.p_inv));
    let (v, _) = sums.as_chunks_mut::<4>();
    for i in 0..v.len() / 2 {
        let r = redc(load(&v[2 * i]), load(&v[2 * i + 1]), p, p_inv);
        store(&mut v[i], csub(csub(r, p3), p2));
    }
}

/// The CRT of the module: the lanes $`y_j<2p`$ of prime $`j`$ start at word $`jd`$ of `y` and
/// are first reduced below $`p`$. With $`s=\sum_jy_j<2^{32}`$, the quotient $`a`$ is
/// $`\lfloor6\lfloor s/2^{17}\rfloor/2^{15}\rceil`$, within $`2\cdot10^{-4}`$ of
/// $`\lfloor6s/2^{32}\rceil`$ before the rounding.
#[inline]
#[target_feature(enable = "avx2")]
fn reconstruct<const K: usize>(t: &[Plan], crt: &Word, y: &[u64], out: &mut [u64]) {
    let (Word { q, q_split, terms }, d) = (crt, out.len());
    let word = |j: usize| terms[j].map(|x| splat(x as u32));
    let words: [[V; 3]; K] = core::array::from_fn(word);
    let last = word(K);
    let p: [V; K] = core::array::from_fn(|j| splat(t[j].p));
    let columns: [&[[u64; 4]]; K] =
        core::array::from_fn(|j| y[j * d..j * d + d / 2].as_chunks::<4>().0);
    let (q_low, q_high) = (splat(q_split.0 as u32), splat(q_split.1 as u32));
    let q = _mm256_set1_epi64x(*q as i64);
    let half = _mm256_set1_epi64x(1 << 31);
    let zero = _mm256_setzero_si256();
    let (out, _) = out.as_chunks_mut::<4>();
    for (i, [o0, o1]) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let mut sum = zero;
        // The low words of S for the even and the odd lanes, its high words, and the sums of
        // y_j F_j for the even and the odd lanes.
        let (mut l0, mut l1, mut h) = (zero, zero, zero);
        let (mut f0, mut f1) = (half, half);
        let mut take = |y: V, [low, high, ratio]: [V; 3]| {
            let y1 = odd(y);
            l0 = _mm256_add_epi64(l0, _mm256_mul_epi32(y, low));
            l1 = _mm256_add_epi64(l1, _mm256_mul_epi32(y1, low));
            h = add(h, _mm256_mullo_epi32(y, high));
            f0 = _mm256_add_epi64(f0, _mm256_mul_epi32(y, ratio));
            f1 = _mm256_add_epi64(f1, _mm256_mul_epi32(y1, ratio));
        };
        for j in 0..K {
            let y = csub(load(&columns[j][i]), p[j]);
            sum = add(sum, y);
            take(y, words[j]);
        }
        let six = _mm256_set1_epi32(6);
        take(_mm256_mulhrs_epi16(_mm256_srli_epi32::<17>(sum), six), last);
        // The nearest integers to f / 2^32.
        let c = high_words(f0, f1);
        l0 = _mm256_sub_epi64(l0, _mm256_mul_epi32(c, q_low));
        l1 = _mm256_sub_epi64(l1, _mm256_mul_epi32(odd(c), q_low));
        h = sub(h, _mm256_mullo_epi32(c, q_high));
        let r0 = _mm256_add_epi64(l0, _mm256_slli_epi64::<32>(h));
        let r1 = _mm256_add_epi64(l1, _mm256_blend_epi32::<0b1010_1010>(zero, h));
        let canonical = |r| _mm256_add_epi64(r, _mm256_and_si256(_mm256_cmpgt_epi64(zero, r), q));
        let (r0, r1) = (canonical(r0), canonical(r1));
        let (low, high) = (_mm256_unpacklo_epi64(r0, r1), _mm256_unpackhi_epi64(r0, r1));
        store(o0, _mm256_permute2x128_si256::<0x20>(low, high));
        store(o1, _mm256_permute2x128_si256::<0x31>(low, high));
    }
}

/// [`super::Lanes::finish`].
#[target_feature(enable = "avx2")]
pub(super) fn finish(t: &[Plan], crt: &Word, sums: &mut [u64], out: &mut [u64]) {
    let d = out.len();
    for (plan, block) in t.iter().zip(sums.chunks_exact_mut(d)) {
        montgomery(plan, block);
        inverse(plan, &mut block[..d / 2]);
    }
    match t.len() {
        2 => reconstruct::<2>(t, crt, sums, out),
        3 => reconstruct::<3>(t, crt, sums, out),
        4 => reconstruct::<4>(t, crt, sums, out),
        _ => reconstruct::<5>(t, crt, sums, out),
    }
}

/// Signed 64-bit lanes shifted right by 32 bits, for which AVX2 has no instruction.
#[inline]
#[target_feature(enable = "avx2")]
fn upper(x: V) -> V {
    let high = _mm256_shuffle_epi32::<0b11_11_01_01>(x);
    _mm256_blend_epi32::<0b1010_1010>(high, _mm256_srai_epi32::<31>(high))
}

/// The CRT of `super::double` for $`N`$ digits: the lanes $`y_j`$ of prime $`j`$ start at word
/// $`jd`$ of `y`, below $`2p`$, and are first centred. With $`h`$ the sum of their halves,
/// $`a=\lfloor6\lfloor h/2^{16}\rfloor/2^{15}\rceil`$, within $`2\cdot10^{-4}`$ of
/// $`\lfloor6h/2^{31}\rceil`$ before the rounding.
#[inline]
#[target_feature(enable = "avx2")]
fn reconstruct_double<const N: usize>(t: &[Plan], crt: &Double, y: &[u64], out: &mut [u128]) {
    let d = out.len();
    let (zero, sign) = (_mm256_setzero_si256(), _mm256_set1_epi64x(i64::MIN));
    let (q0, q1) = (crt.q as i64, (crt.q >> 64) as i64);
    let (q0, q1) = (_mm256_set1_epi64x(q0), _mm256_set1_epi64x(q1));
    // The columns `l` plus the lanes `y`, even ones and odd ones, times the digits `w`.
    let add64 = |x: V, y: V| _mm256_add_epi64(x, y);
    let times = |l: &mut [[V; 2]; 4], y: V, w: &[i32; 4]| {
        let y1 = odd(y);
        for (l, w) in l[..N].iter_mut().zip(w) {
            let w = _mm256_set1_epi32(*w);
            l[0] = add64(l[0], _mm256_mul_epi32(y, w));
            l[1] = add64(l[1], _mm256_mul_epi32(y1, w));
        }
    };
    let last = (&crt.words[t.len()], _mm256_set1_epi32(crt.ratios[t.len()]));
    let (out, _) = out.as_chunks_mut::<8>();
    for (i, out) in out.iter_mut().enumerate() {
        let mut l = [[zero; 2]; 4];
        let mut f = [_mm256_set1_epi64x(1 << 31); 2];
        let mut halves = zero;
        let constants = crt.words.iter().zip(&crt.ratios);
        for ((plan, y), (w, ratio)) in t.iter().zip(y.chunks_exact(d)).zip(constants) {
            let (p, half) = (splat(plan.p), splat(plan.p / 2));
            let y = csub(load(&y.as_chunks::<4>().0[i]), p);
            let y = sub(y, _mm256_and_si256(_mm256_cmpgt_epi32(y, half), p));
            halves = add(halves, _mm256_srai_epi32::<1>(y));
            times(&mut l, y, w);
            let ratio = _mm256_set1_epi32(*ratio);
            f[0] = add64(f[0], _mm256_mul_epi32(y, ratio));
            f[1] = add64(f[1], _mm256_mul_epi32(odd(y), ratio));
        }
        let six = _mm256_madd_epi16(_mm256_srai_epi32::<16>(halves), _mm256_set1_epi32(6));
        let a = _mm256_srai_epi32::<15>(add(six, _mm256_set1_epi32(1 << 14)));
        times(&mut l, a, last.0);
        f[0] = add64(f[0], _mm256_mul_epi32(a, last.1));
        f[1] = add64(f[1], _mm256_mul_epi32(odd(a), last.1));
        // Each column leaves its low 32 bits and moves the rest on.
        for column in 1..N {
            for half in 0..2 {
                let from = l[column - 1][half];
                l[column][half] = add64(l[column][half], upper(from));
                l[column - 1][half] = _mm256_blend_epi32::<0b1010_1010>(from, zero);
            }
        }
        // -c for c the nearest integers to f / 2^32.
        times(&mut l, sub(zero, high_words(f[0], f[1])), &crt.q_digits);
        let mut parts = [[zero; 2]; 2];
        for (half, parts) in parts.iter_mut().enumerate() {
            let join = |low: V, high: V| {
                _mm256_blend_epi32::<0b1010_1010>(low, _mm256_slli_epi64::<32>(high))
            };
            let next = add64(l[1][half], upper(l[0][half]));
            let low = join(l[0][half], next);
            let mut high = add64(l[2][half], upper(next));
            if N == 4 {
                high = join(high, add64(l[3][half], upper(high)));
            }
            // Plus q if negative, with the carry of the low words.
            let negative = _mm256_cmpgt_epi64(zero, high);
            let sum = add64(low, _mm256_and_si256(negative, q0));
            let carry =
                _mm256_cmpgt_epi64(_mm256_xor_si256(low, sign), _mm256_xor_si256(sum, sign));
            let high = add64(high, _mm256_and_si256(negative, q1));
            let high = _mm256_sub_epi64(high, carry);
            *parts = [
                _mm256_unpacklo_epi64(sum, high),
                _mm256_unpackhi_epi64(sum, high),
            ];
        }
        // Coefficients (0, 4) and (2, 6), then (1, 5) and (3, 7).
        let [[x0, x2], [x1, x3]] = parts;
        let pairs = [
            _mm256_permute2x128_si256::<0x20>(x0, x1),
            _mm256_permute2x128_si256::<0x20>(x2, x3),
            _mm256_permute2x128_si256::<0x31>(x0, x1),
            _mm256_permute2x128_si256::<0x31>(x2, x3),
        ];
        for (out, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(pairs) {
            let mut words = [0; 4];
            store(&mut words, x);
            let [l0, h0, l1, h1] = words.map(u128::from);
            *out = [l0 | h0 << 64, l1 | h1 << 64];
        }
    }
}

/// [`super::Lanes::finish_double`].
#[target_feature(enable = "avx2")]
pub(super) fn finish_double(t: &[Plan], crt: &Double, sums: &mut [u64], out: &mut [u128]) {
    let d = out.len();
    for (plan, block) in t.iter().zip(sums.chunks_exact_mut(d)) {
        montgomery(plan, block);
        inverse(plan, &mut block[..d / 2]);
    }
    if crt.three_digits() {
        reconstruct_double::<3>(t, crt, sums, out);
    } else {
        reconstruct_double::<4>(t, crt, sums, out);
    }
}
