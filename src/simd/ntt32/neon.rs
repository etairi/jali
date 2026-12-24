//! The kernels of [`super::Lanes`] with NEON, in signed lanes.
//!
//! Let $`p<2^{31}/3`$ be one of the primes, so $`\kappa=p/2^{32}<1/6`$, and let
//! $`\varepsilon=1-3p/2^{31}<4\cdot10^{-4}`$. `SQRDMULH` returns
//! $`\lfloor ab/2^{31}\rceil`$, ties up. Two reductions follow, both exact modulo $`2^{32}`$ as
//! their results are below $`2^{31}`$ in magnitude, for every lane $`|x|<2^{31}`$:
//!
//! - [`mul`]: with a centred $`c`$ and $`c'=\lfloor c2^{31}/p\rceil`$, the quotient
//!   $`h=\lfloor xc'/2^{31}\rceil`$ is within $`\frac12+|x|/2^{32}`$ of $`xc/p`$, so
//!   $`|xc-hp|\le(\frac12+\kappa a)p`$ for $`|x|\le ap`$.
//! - [`reduce1`]: $`h=\lfloor3x/2^{31}\rceil`$ is within $`\frac12+\varepsilon a`$ of $`x/p`$, so
//!   $`|x-hp|\le(\frac12+\varepsilon a)p`$, below $`0.5013p`$ for every lane.
//!
//! In units of $`p`$, a radix-4 pass takes lanes up to $`3`$ to $`2.251`$, $`2.105`$ and then
//! $`2.077`$ at most: $`a_0`$ and $`a_1`$ reduced, $`a_2`$ and $`a_3`$ multiplied, so the inner
//! values are at most $`0.5012+1.0002`$, multiplied again and added. A transform ends in
//! [`reduce1`], at most $`0.501`$, so a product of two is at most $`0.251p^2`$. The inverse keeps
//! its lanes at most $`1.002`$ between passes and at most $`2.01`$ within one, and its last pass
//! multiplies every lane, which leaves at most $`0.78`$, or $`0.834`$ after the radix-2 stage
//! that ends it for an odd $`\log_2d`$.
use super::{Double, Prime, Word, centred, p_inv};
use core::arch::aarch64::*;

/// Four lanes.
type V = int32x4_t;

/// A sum of 47 products of $`0.251p^2`$ is at most $`11.8p^2`$, within $`2^{63}>18p^2`$, and
/// [`montgomery`] takes it to at most $`(11.8\kappa+\frac12)p<2.5p`$.
pub(super) const LIMIT: u32 = 47;
/// [`reduce`] leaves a high word of at most $`0.5013p`$, a sum below
/// $`0.5013\cdot6.003p^2+2^{32}<12\cdot0.251p^2`$.
pub(super) const REDUCED: u32 = 12;

pub(super) fn detected() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

/// A centred twiddle and its constant $`\lfloor c2^{31}/p\rceil`$.
fn pair(w: u32, p: u32) -> [i32; 2] {
    let (c, p) = (centred(w, p), i64::from(p));
    [c, ((i64::from(c) << 32) + p).div_euclid(2 * p) as i32]
}

/// The twiddles of a block of sixteen coefficients: the first pass's three pairs in lanes, then
/// for the second pass the constants and the ratios of each of its three twiddles, a lane for
/// each group.
#[derive(Debug)]
#[repr(align(64))]
struct Block([[i32; 4]; 8]);

/// The twiddles of a transform in one direction: the passes on whole vectors, group after group,
/// a leading radix-2 stage as a group of one twiddle, then the blocks.
#[derive(Debug)]
pub(super) struct Tables {
    passes: Vec<[[i32; 4]; 2]>,
    blocks: Vec<Block>,
}

impl Tables {
    pub(super) fn new(zetas: &[u32], p: u32) -> Self {
        let d = zetas.len();
        // zeta_k and zeta_2k in one vector, zeta_(2k+1) in the next.
        let triple = |k: usize| {
            let ([a, a1], [b, b1]) = (pair(zetas[k], p), pair(zetas[2 * k], p));
            let [c, c1] = pair(zetas[2 * k + 1], p);
            [[a, a1, b, b1], [c, c1, 0, 0]]
        };
        let (mut passes, mut groups) = (Vec::new(), 1);
        if d.trailing_zeros() % 2 == 1 {
            let [a, a1] = pair(zetas[1], p);
            passes.push([[a, a1, 0, 0], [0; 4]]);
            groups = 2;
        }
        while groups < d / 16 {
            passes.extend((groups..2 * groups).map(triple));
            groups *= 4;
        }
        let blocks = (d / 16..d / 8)
            .map(|k| {
                let mut block = [[0; 4]; 8];
                [block[0], block[1]] = triple(k);
                for lane in 0..4 {
                    let [[a, a1, b, b1], [c, c1, ..]] = triple(4 * k + lane);
                    for (vector, x) in block[2..].iter_mut().zip([a, a1, b, b1, c, c1]) {
                        vector[lane] = x;
                    }
                }
                Block(block)
            })
            .collect();
        Self { passes, blocks }
    }
}

/// The constants of one prime.
#[derive(Debug)]
pub(super) struct Plan {
    p: i32,
    /// $`p^{-1}\bmod2^{32}`$.
    p_inv: i32,
    prime: &'static Prime,
    /// The scaling factor $`\sigma`$ of the inverse and $`\sigma\zeta_1^{-1}`$, then
    /// $`\zeta_2^{-1}`$ and $`\zeta_3^{-1}`$.
    last: [[i32; 4]; 2],
    /// $`2^{32}\bmod p`$ centred with its constant, for the residues of wide coefficients, then
    /// $`-p`$.
    lift: [i32; 4],
    double: Residues,
}

/// The constants of [`lift_double`]: $`2^{32}`$, $`2^{64}`$ and $`2^{96}`$ modulo $`p`$, centred,
/// each with its constant for [`mul`], and the centred residues of the offset $`O`$ and of
/// $`O-q`$, for three digits and for four.
#[derive(Debug)]
struct Residues {
    powers: [[i32; 4]; 2],
    offsets: [[i32; 2]; 2],
}

impl Residues {
    fn new(p: u32, q_mod_p: u32) -> Self {
        let modulus = u64::from(p);
        let power = |i: u32| (0..i).fold(1u64, |acc, _| (acc << 32) % modulus);
        let ([a, a1], [b, b1]) = (pair(power(1) as u32, p), pair(power(2) as u32, p));
        let [c, c1] = pair(power(3) as u32, p);
        // 2^31 at each digit but the last.
        let offsets = |digits: u32| {
            let sum: u64 = (0..digits - 1).map(|i| (power(i) << 31) % modulus).sum();
            let with = sum % modulus;
            let without = (with + modulus - u64::from(q_mod_p)) % modulus;
            [centred(with as u32, p), centred(without as u32, p)]
        };
        Self {
            powers: [[a, a1, b, b1], [c, c1, 0, 0]],
            offsets: [offsets(3), offsets(4)],
        }
    }
}

impl Plan {
    pub(super) fn new(prime: &'static Prime, scale: u32, q_mod_p: u32) -> Self {
        let (p, [z1, z2, z3]) = (prime.p, prime.last);
        let scaled = u64::from(scale) * u64::from(z1) % u64::from(p);
        let ([s, s1], [r, r1]) = (pair(scale, p), pair(scaled as u32, p));
        let ([z2, z21], [z3, z31]) = (pair(z2, p), pair(z3, p));
        let [w, w1] = pair(((1u64 << 32) % u64::from(p)) as u32, p);
        Self {
            p: p as i32,
            p_inv: p_inv(p) as i32,
            prime,
            last: [[s, s1, r, r1], [z2, z21, z3, z31]],
            lift: [w, w1, -(p as i32), 0],
            double: Residues::new(p, q_mod_p),
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[u64; 2]) -> V {
    // SAFETY: sixteen readable bytes, and the load needs no alignment.
    unsafe { vreinterpretq_s32_u64(vld1q_u64(x.as_ptr())) }
}
#[inline]
#[target_feature(enable = "neon")]
fn store(x: &mut [u64; 2], v: V) {
    // SAFETY: sixteen writable bytes, and the store needs no alignment.
    unsafe { vst1q_u64(x.as_mut_ptr(), vreinterpretq_u64_s32(v)) }
}
#[inline]
#[target_feature(enable = "neon")]
fn vector(x: &[i32; 4]) -> V {
    // SAFETY: as in `load`.
    unsafe { vld1q_s32(x.as_ptr()) }
}
/// Two 64-bit lanes.
#[inline]
#[target_feature(enable = "neon")]
fn load64(x: &[u64; 2]) -> int64x2_t {
    vreinterpretq_s64_s32(load(x))
}
#[inline]
#[target_feature(enable = "neon")]
fn store64(x: &mut [u64; 2], v: int64x2_t) {
    store(x, vreinterpretq_s32_s64(v));
}

/// $`x-hp`$ with $`h=\lfloor3x/2^{31}\rceil`$. As everywhere below, `np` is $`-p`$: the
/// compiler fuses an addition of a product, not a subtraction, with the product before it.
#[inline]
#[target_feature(enable = "neon")]
fn reduce1(x: V, np: V) -> V {
    vmlaq_s32(x, vqrdmulhq_s32(x, vdupq_n_s32(3)), np)
}
/// The product by the twiddle in the lanes $`W`$ and $`W+1=R`$ of `t`.
#[inline]
#[target_feature(enable = "neon")]
fn mul_lane<const W: i32, const R: i32>(x: V, t: V, np: V) -> V {
    vmlaq_s32(
        vmulq_laneq_s32::<W>(x, t),
        vqrdmulhq_laneq_s32::<R>(x, t),
        np,
    )
}
/// The products by the twiddles `t[0]` with their constants `t[1]`, lane by lane.
#[inline]
#[target_feature(enable = "neon")]
fn mul(x: V, t: &[[i32; 4]], np: V) -> V {
    vmlaq_s32(
        vmulq_s32(x, vector(&t[0])),
        vqrdmulhq_s32(x, vector(&t[1])),
        np,
    )
}
/// $`(x+y,x-y)`$.
#[inline]
#[target_feature(enable = "neon")]
fn butterfly(x: V, y: V) -> (V, V) {
    (vaddq_s32(x, y), vsubq_s32(x, y))
}

/// Two forward stages of one group, whose twiddles are `t` and `u` (`Tables::new`).
#[inline]
#[target_feature(enable = "neon")]
fn forward4(a: [V; 4], t: V, u: V, np: V) -> [V; 4] {
    let (b0, b2) = butterfly(reduce1(a[0], np), mul_lane::<0, 1>(a[2], t, np));
    let (b1, b3) = butterfly(reduce1(a[1], np), mul_lane::<0, 1>(a[3], t, np));
    let (c0, c1) = butterfly(b0, mul_lane::<2, 3>(b1, t, np));
    let (c2, c3) = butterfly(b2, mul_lane::<0, 1>(b3, u, np));
    [c0, c1, c2, c3]
}
/// Two inverse stages of one group.
#[inline]
#[target_feature(enable = "neon")]
fn inverse4(a: [V; 4], t: V, u: V, np: V) -> [V; 4] {
    let ((s0, d0), (s1, d1)) = (butterfly(a[0], a[1]), butterfly(a[2], a[3]));
    let (c0, c2) = butterfly(reduce1(s0, np), reduce1(s1, np));
    let (c1, c3) = butterfly(mul_lane::<2, 3>(d0, t, np), mul_lane::<0, 1>(d1, u, np));
    [
        c0,
        reduce1(c1, np),
        mul_lane::<0, 1>(c2, t, np),
        mul_lane::<0, 1>(c3, t, np),
    ]
}
/// The rows of a 4×4 matrix to its columns.
#[inline]
#[target_feature(enable = "neon")]
fn transpose(a: [V; 4]) -> [V; 4] {
    let wide = |x| vreinterpretq_s64_s32(x);
    let (x0, x1) = (wide(vtrn1q_s32(a[0], a[1])), wide(vtrn2q_s32(a[0], a[1])));
    let (x2, x3) = (wide(vtrn1q_s32(a[2], a[3])), wide(vtrn2q_s32(a[2], a[3])));
    let narrow = |x| vreinterpretq_s32_s64(x);
    [
        narrow(vtrn1q_s64(x0, x2)),
        narrow(vtrn1q_s64(x1, x3)),
        narrow(vtrn2q_s64(x0, x2)),
        narrow(vtrn2q_s64(x1, x3)),
    ]
}

/// The four quarters of `x`.
fn quarters(x: &mut [[u64; 2]]) -> [&mut [[u64; 2]]; 4] {
    let (low, high) = x.split_at_mut(x.len() / 2);
    let (q0, q1) = low.split_at_mut(low.len() / 2);
    let (q2, q3) = high.split_at_mut(high.len() / 2);
    [q0, q1, q2, q3]
}
/// `f` on the vectors at each index of the four quarters of `x`.
#[inline]
#[target_feature(enable = "neon")]
fn pass(x: &mut [[u64; 2]], f: impl Fn([V; 4]) -> [V; 4]) {
    let [q0, q1, q2, q3] = quarters(x);
    for (((x0, x1), x2), x3) in q0.iter_mut().zip(q1).zip(q2).zip(q3) {
        let c = f([load(x0), load(x1), load(x2), load(x3)]);
        store(x0, c[0]);
        store(x1, c[1]);
        store(x2, c[2]);
        store(x3, c[3]);
    }
}

/// The transform modulo one prime of lanes $`|x|<2^{31}`$, in place.
#[target_feature(enable = "neon")]
fn transform(t: &Plan, a: &mut [u64]) {
    let np = vdupq_n_s32(-t.p);
    let (v, _) = a.as_chunks_mut::<2>();
    let (mut passes, mut groups) = (&t.prime.forward.passes[..], 1);
    if v.len().trailing_zeros() % 2 == 1 {
        let ([w, _], rest) = passes.split_first().expect("the radix-2 stage");
        let w = vector(w);
        let (low, high) = v.split_at_mut(v.len() / 2);
        for (x, y) in low.iter_mut().zip(high) {
            let (a, b) = butterfly(reduce1(load(x), np), mul_lane::<0, 1>(load(y), w, np));
            store(x, a);
            store(y, b);
        }
        (passes, groups) = (rest, 2);
    }
    while !passes.is_empty() {
        let (twiddles, rest) = passes.split_at(groups);
        for (group, [w, u]) in v.chunks_exact_mut(v.len() / groups).zip(twiddles) {
            let (w, u) = (vector(w), vector(u));
            pass(group, |a| forward4(a, w, u, np));
        }
        (passes, groups) = (rest, 4 * groups);
    }
    for (x, Block(w)) in v
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&t.prime.forward.blocks)
    {
        let a = [load(&x[0]), load(&x[1]), load(&x[2]), load(&x[3])];
        let a = transpose(forward4(a, vector(&w[0]), vector(&w[1]), np));
        let (b0, b2) = butterfly(reduce1(a[0], np), mul(a[2], &w[2..4], np));
        let (b1, b3) = butterfly(reduce1(a[1], np), mul(a[3], &w[2..4], np));
        let (c0, c1) = butterfly(b0, mul(b1, &w[4..6], np));
        let (c2, c3) = butterfly(b2, mul(b3, &w[6..8], np));
        for (o, c) in x.iter_mut().zip([c0, c1, c2, c3]) {
            store(o, reduce1(c, np));
        }
    }
}

/// The inverse of [`transform`] for lanes of at most $`0.5013p`$, times the factor $`\sigma`$ of
/// [`Plan::last`], in place.
#[target_feature(enable = "neon")]
fn inverse(t: &Plan, a: &mut [u64]) {
    let np = vdupq_n_s32(-t.p);
    let (v, _) = a.as_chunks_mut::<2>();
    for (x, Block(w)) in v
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&t.prime.inverse.blocks)
    {
        let ((s0, d0), (s1, d1)) = (
            butterfly(load(&x[0]), load(&x[1])),
            butterfly(load(&x[2]), load(&x[3])),
        );
        let (c0, c2) = butterfly(reduce1(s0, np), reduce1(s1, np));
        let (c1, c3) = butterfly(mul(d0, &w[4..6], np), mul(d1, &w[6..8], np));
        let (c2, c3) = (mul(c2, &w[2..4], np), mul(c3, &w[2..4], np));
        let a = transpose([c0, reduce1(c1, np), c2, c3]);
        let a = inverse4(a, vector(&w[0]), vector(&w[1]), np);
        for (o, c) in x.iter_mut().zip(a) {
            store(o, c);
        }
    }
    // The passes in reverse, down to the one that scales.
    let (mut passes, mut groups) = (&t.prime.inverse.passes[..], v.len() / 16);
    while groups > 1 {
        let (rest, twiddles) = passes.split_at(passes.len() - groups);
        for (group, [w, u]) in v.chunks_exact_mut(v.len() / groups).zip(twiddles) {
            let (w, u) = (vector(w), vector(u));
            pass(group, |a| inverse4(a, w, u, np));
        }
        (passes, groups) = (rest, groups / 4);
    }
    let (s, w) = (vector(&t.last[0]), vector(&t.last[1]));
    if groups == 0 {
        let (low, high) = v.split_at_mut(v.len() / 2);
        for (x, y) in low.iter_mut().zip(high) {
            let (a, b) = butterfly(load(x), load(y));
            store(x, mul_lane::<0, 1>(a, s, np));
            store(y, mul_lane::<2, 3>(b, s, np));
        }
        return;
    }
    pass(v, |a| {
        let ((s0, d0), (s1, d1)) = (butterfly(a[0], a[1]), butterfly(a[2], a[3]));
        let (c0, c2) = butterfly(reduce1(s0, np), reduce1(s1, np));
        let (c1, c3) = butterfly(mul_lane::<0, 1>(d0, w, np), mul_lane::<2, 3>(d1, w, np));
        [
            mul_lane::<0, 1>(c0, s, np),
            mul_lane::<0, 1>(c1, s, np),
            mul_lane::<2, 3>(c2, s, np),
            mul_lane::<2, 3>(c3, s, np),
        ]
    });
}

/// The centred representatives of the coefficients `a` for each prime, into its block of `out`:
/// themselves for $`q<2^{32}`$, below $`2^{31}`$ in magnitude, and otherwise a residue of at
/// most $`1.26p`$. For $`c=l+h2^{32}`$ (`super::split`, $`|h|\le2^{30}`$) that is
/// $`l+hw-(\lfloor hw'/2^{31}\rceil+\lfloor3l/2^{31}\rceil)p`$ with $`w`$ the centred
/// $`2^{32}\bmod p`$: at most $`(\frac12+2^{-2})p`$ from the first product and
/// $`0.5013p`$ from the second.
#[inline]
#[target_feature(enable = "neon")]
fn lift<const K: usize>(t: &[Plan], q: u64, a: &[u64], out: &mut [u64]) {
    let half = q / 2;
    let mut blocks = out.chunks_exact_mut(a.len() / 2);
    let mut blocks: [_; K] = core::array::from_fn(|_| {
        let block = blocks.next().expect("a block for each prime");
        block.as_chunks_mut::<2>().0.iter_mut()
    });
    let (a, _) = a.as_chunks::<4>();
    if q < 1 << 32 {
        let (q, half) = (vdupq_n_u32(q as u32), vdupq_n_u32(half as u32));
        for x in a {
            let v = vuzp1q_s32(load(&[x[0], x[1]]), load(&[x[2], x[3]]));
            let v = vreinterpretq_u32_s32(v);
            let c = vsubq_u32(v, vandq_u32(vcgtq_u32(v, half), q));
            for out in blocks.iter_mut().flat_map(Iterator::next) {
                store(out, vreinterpretq_s32_u32(c));
            }
        }
        return;
    }
    let constants: [V; K] = core::array::from_fn(|j| vector(&t[j].lift));
    let (q, half) = (vdupq_n_u64(q), vdupq_n_u64(half));
    let centre = |x: [u64; 2]| {
        let v = vreinterpretq_u64_s32(load(&x));
        vreinterpretq_s32_u64(vsubq_u64(v, vandq_u64(vcgtq_u64(v, half), q)))
    };
    for x in a {
        let (c0, c1) = (centre([x[0], x[1]]), centre([x[2], x[3]]));
        let low = vuzp1q_s32(c0, c1);
        let high = vsubq_s32(vuzp2q_s32(c0, c1), vshrq_n_s32::<31>(low));
        let h = vqrdmulhq_s32(low, vdupq_n_s32(3));
        for (block, k) in blocks.iter_mut().zip(&constants) {
            let h = vaddq_s32(h, vqrdmulhq_laneq_s32::<1>(high, *k));
            let r = vmlaq_laneq_s32::<2>(vmlaq_laneq_s32::<0>(low, high, *k), h, *k);
            store(block.next().expect("as many vectors as `a`"), r);
        }
    }
}

/// [`super::Lanes::forward`].
#[target_feature(enable = "neon")]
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

/// The low words of `x` and `y`, then their high words.
#[inline]
#[target_feature(enable = "neon")]
fn unzip(x: V, y: V) -> (V, V) {
    (vuzp1q_s32(x, y), vuzp2q_s32(x, y))
}

/// Residues of the centred representatives of coefficients of $`N`$ digits for each prime, into
/// its block of `out`, at most $`2.76p`$ in magnitude.
///
/// The digits $`c_i`$ but the last one enter as $`s_i=c_i-2^{31}`$, which adds
/// $`O=\sum_{i<N-1}2^{32i+31}`$ to what they stand for. With $`w_i`$ the centred residue of
/// $`2^{32i}`$, the residue is $`\sum_is_iw_i`$ less $`p`$ times the sum of the quotients of its
/// terms, at most $`0.5013p`$ for the first one ([`reduce1`]), $`p`$ for the next, with
/// $`|s_i|\le2^{31}`$, and $`\frac34p`$ for the last, below $`2^{30}`$ ([`mul`]). A fourth digit
/// enters after a reduction of the first three to $`0.5013p`$. The centred residue of $`O`$, or
/// of $`O-q`$ for a coefficient above $`q/2`$, adds $`\frac12p`$.
#[inline]
#[target_feature(enable = "neon")]
fn lift_double<const N: usize>(t: &[Plan], q: u128, a: &[u128], out: &mut [u64]) {
    let half = q / 2;
    let (low, high) = (vdupq_n_u64(half as u64), vdupq_n_u64((half >> 64) as u64));
    let (three, sign) = (vdupq_n_s32(3), vdupq_n_s32(i32::MIN));
    let words = |x: &u128| load(&[*x as u64, (*x >> 64) as u64]);
    let above = |l: V, h: V| {
        let (l, h) = (vreinterpretq_u64_s32(l), vreinterpretq_u64_s32(h));
        let equal = vandq_u64(vceqq_u64(h, high), vcgtq_u64(l, low));
        vreinterpretq_s32_u64(vorrq_u64(vcgtq_u64(h, high), equal))
    };
    let narrow = |x: V, y: V| {
        let (x, y) = (vreinterpretq_u64_s32(x), vreinterpretq_u64_s32(y));
        (
            vreinterpretq_s32_u64(vuzp1q_u64(x, y)),
            vreinterpretq_s32_u64(vuzp2q_u64(x, y)),
        )
    };
    for (i, [x0, x1, x2, x3]) in a.as_chunks::<4>().0.iter().enumerate() {
        let (l0, h0) = narrow(words(x0), words(x1));
        let (l1, h1) = narrow(words(x2), words(x3));
        let negative = vreinterpretq_u32_s32(vuzp1q_s32(above(l0, h0), above(l1, h1)));
        let ((c0, c1), (c2, c3)) = (unzip(l0, l1), unzip(h0, h1));
        let (c0, c1) = (veorq_s32(c0, sign), veorq_s32(c1, sign));
        let c2 = if N == 4 { veorq_s32(c2, sign) } else { c2 };
        let first = vqrdmulhq_s32(c0, three);
        for (plan, block) in t.iter().zip(out.chunks_exact_mut(a.len() / 2)) {
            let Residues { powers, offsets } = &plan.double;
            let (np, w) = (vdupq_n_s32(-plan.p), vector(&powers[0]));
            let mut r = vmlaq_laneq_s32::<0>(c0, c1, w);
            let mut h = vaddq_s32(first, vqrdmulhq_laneq_s32::<1>(c1, w));
            r = vmlaq_laneq_s32::<2>(r, c2, w);
            h = vaddq_s32(h, vqrdmulhq_laneq_s32::<3>(c2, w));
            if N == 4 {
                let w = vector(&powers[1]);
                r = vmlaq_s32(r, h, np);
                h = vaddq_s32(vqrdmulhq_s32(r, three), vqrdmulhq_laneq_s32::<1>(c3, w));
                r = vmlaq_laneq_s32::<0>(r, c3, w);
            }
            let [with, without] = offsets[N - 3];
            let offset = vbslq_s32(negative, vdupq_n_s32(without), vdupq_n_s32(with));
            let r = vaddq_s32(vmlaq_s32(r, h, np), offset);
            store(&mut block.as_chunks_mut::<2>().0[i], r);
        }
    }
}

/// [`super::Lanes::forward_double`].
#[target_feature(enable = "neon")]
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

/// [`super::Lanes::mac`]: products of 32-bit lanes added into 64-bit lanes.
#[target_feature(enable = "neon")]
pub(super) fn mac(sums: &mut [u64], a: &[u64], b: &[u64]) {
    let (a, b) = (a.as_chunks::<2>().0, b.as_chunks::<2>().0);
    for ((s, x), y) in sums.as_chunks_mut::<4>().0.iter_mut().zip(a).zip(b) {
        let (x, y) = (load(x), load(y));
        let [s0, s1] = s.as_chunks_mut::<2>().0 else {
            unreachable!("four words")
        };
        let (low, high) = (vget_low_s32(x), vget_low_s32(y));
        store64(s0, vmlal_s32(load64(s0), low, high));
        store64(s1, vmlal_high_s32(load64(s1), x, y));
    }
}

/// [`super::Lanes::reduce`]: [`reduce1`] on the high words, which takes a multiple of
/// $`2^{32}p`$ from each sum.
#[target_feature(enable = "neon")]
pub(super) fn reduce(t: &[Plan], sums: &mut [u64]) {
    let three = vector(&[0, 3, 0, 3]);
    let words = sums.len() / t.len();
    for (plan, block) in t.iter().zip(sums.chunks_exact_mut(words)) {
        let np = vdupq_n_s32(-plan.p);
        for s in block.as_chunks_mut::<2>().0 {
            let v = load(s);
            store(s, vmlaq_s32(v, vqrdmulhq_s32(v, three), np));
        }
    }
}

/// The sums $`s`$ of one prime to $`s2^{-32}\bmod p`$ in lanes of at most $`0.5013p`$, into the
/// first half of the slice: $`(s-mp)/2^{32}`$ with $`m=sp^{-1}\bmod2^{32}`$ centred, at most
/// $`|s|/2^{32}+p/2`$, then [`reduce1`].
#[inline]
#[target_feature(enable = "neon")]
fn montgomery(t: &Plan, sums: &mut [u64]) {
    let (p, np, p_inv) = (vdupq_n_s32(t.p), vdupq_n_s32(-t.p), vdupq_n_s32(t.p_inv));
    let (v, _) = sums.as_chunks_mut::<2>();
    for i in 0..v.len() / 2 {
        let (s0, s1) = (load(&v[2 * i]), load(&v[2 * i + 1]));
        let m = vmulq_s32(vuzp1q_s32(s0, s1), p_inv);
        let (s0, s1) = (vreinterpretq_s64_s32(s0), vreinterpretq_s64_s32(s1));
        let r0 = vmlsl_s32(s0, vget_low_s32(m), vget_low_s32(p));
        let r1 = vmlsl_high_s32(s1, m, p);
        let high = vuzp2q_s32(vreinterpretq_s32_s64(r0), vreinterpretq_s32_s64(r1));
        store(&mut v[i], reduce1(high, np));
    }
}

/// The CRT of the module: the lanes $`y_j`$ of prime $`j`$ start at word $`jd`$ of `y`. From
/// four primes on they are first reduced to $`0.501p`$, so that their sum stays below
/// $`2^{31}`$ ($`3\cdot0.834p`$ and $`5\cdot0.501p`$).
#[inline]
#[target_feature(enable = "neon")]
fn reconstruct<const K: usize>(t: &[Plan], crt: &Word, y: &[u64], out: &mut [u64]) {
    let (Word { q, q_split, terms }, d) = (crt, out.len());
    let word = |j: usize| vector(&[terms[j][0], terms[j][1], terms[j][2], 0]);
    let words: [V; K] = core::array::from_fn(word);
    let last = word(K);
    let np: [V; K] = core::array::from_fn(|j| vdupq_n_s32(-t[j].p));
    let columns: [&[[u64; 2]]; K] =
        core::array::from_fn(|j| y[j * d..j * d + d / 2].as_chunks::<2>().0);
    let q_words = vector(&[q_split.0, q_split.1, 0, 0]);
    let q = vdupq_n_s64(*q as i64);
    let zero = vdupq_n_s64(0);
    for (i, o) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let mut sum = vdupq_n_s32(0);
        // The low words of S in two halves, its high words, and the sums of y_j F_j.
        let (mut l0, mut l1, mut h) = (zero, zero, vdupq_n_s32(0));
        let (mut f0, mut f1) = (zero, zero);
        let mut add = |y: V, w: V| {
            l0 = vmlal_laneq_s32::<0>(l0, vget_low_s32(y), w);
            l1 = vmlal_high_laneq_s32::<0>(l1, y, w);
            h = vmlaq_laneq_s32::<1>(h, y, w);
            f0 = vmlal_laneq_s32::<2>(f0, vget_low_s32(y), w);
            f1 = vmlal_high_laneq_s32::<2>(f1, y, w);
        };
        for j in 0..K {
            let mut y = load(&columns[j][i]);
            if K > 3 {
                y = reduce1(y, np[j]);
            }
            sum = vaddq_s32(sum, y);
            add(y, words[j]);
        }
        add(vqrdmulhq_s32(sum, vdupq_n_s32(3)), last);
        let c = vrshrn_high_n_s64::<32>(vrshrn_n_s64::<32>(f0), f1);
        l0 = vmlsl_laneq_s32::<0>(l0, vget_low_s32(c), q_words);
        l1 = vmlsl_high_laneq_s32::<0>(l1, c, q_words);
        h = vmlsq_laneq_s32::<1>(h, c, q_words);
        let zeros = vdupq_n_s32(0);
        let r0 = vaddq_s64(l0, vreinterpretq_s64_s32(vzip1q_s32(zeros, h)));
        let r1 = vaddq_s64(l1, vreinterpretq_s64_s32(vzip2q_s32(zeros, h)));
        let canonical = |r| vaddq_s64(r, vandq_s64(vshrq_n_s64::<63>(r), q));
        let [o0, o1] = o.as_chunks_mut::<2>().0 else {
            unreachable!("four words")
        };
        store64(o0, canonical(r0));
        store64(o1, canonical(r1));
    }
}

/// [`super::Lanes::finish`].
#[target_feature(enable = "neon")]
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

/// The CRT of `super::double` for $`N`$ digits: the lanes $`y_j`$ of prime $`j`$ start at word
/// $`jd`$ of `y`, at most $`0.834p`$ in magnitude, and are first reduced to $`0.501p`$.
#[inline]
#[target_feature(enable = "neon")]
fn reconstruct_double<const N: usize>(t: &[Plan], crt: &Double, y: &[u64], out: &mut [u128]) {
    let d = out.len();
    let (three, zero) = (vdupq_n_s32(3), vdupq_n_s64(0));
    let low = vdupq_n_s64(0xffff_ffff);
    let (q0, q1) = (vdupq_n_s64(crt.q as i64), vdupq_n_s64((crt.q >> 64) as i64));
    let q_digits = vector(&crt.q_digits);
    // The columns `l` plus `y` times the digits `w`.
    let add = |l: &mut [[int64x2_t; 2]; 4], y: V, w: V| {
        l[0][0] = vmlal_laneq_s32::<0>(l[0][0], vget_low_s32(y), w);
        l[0][1] = vmlal_high_laneq_s32::<0>(l[0][1], y, w);
        l[1][0] = vmlal_laneq_s32::<1>(l[1][0], vget_low_s32(y), w);
        l[1][1] = vmlal_high_laneq_s32::<1>(l[1][1], y, w);
        l[2][0] = vmlal_laneq_s32::<2>(l[2][0], vget_low_s32(y), w);
        l[2][1] = vmlal_high_laneq_s32::<2>(l[2][1], y, w);
        if N == 4 {
            l[3][0] = vmlal_laneq_s32::<3>(l[3][0], vget_low_s32(y), w);
            l[3][1] = vmlal_high_laneq_s32::<3>(l[3][1], y, w);
        }
    };
    let last = (vector(&crt.words[t.len()]), crt.ratios[t.len()]);
    for (i, out) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let mut l = [[zero; 2]; 4];
        let (mut f0, mut f1, mut halves) = (zero, zero, vdupq_n_s32(0));
        let constants = crt.words.iter().zip(&crt.ratios);
        for ((plan, y), (w, ratio)) in t.iter().zip(y.chunks_exact(d)).zip(constants) {
            let y = load(&y.as_chunks::<2>().0[i]);
            let y = vmlaq_n_s32(y, vqrdmulhq_s32(y, three), -plan.p);
            halves = vsraq_n_s32::<1>(halves, y);
            add(&mut l, y, vector(w));
            f0 = vmlal_n_s32(f0, vget_low_s32(y), *ratio);
            f1 = vmlal_high_n_s32(f1, y, *ratio);
        }
        let a = vqrdmulhq_n_s32(halves, 6);
        add(&mut l, a, last.0);
        f0 = vmlal_n_s32(f0, vget_low_s32(a), last.1);
        f1 = vmlal_high_n_s32(f1, a, last.1);
        // Each column leaves its low 32 bits and moves the rest on.
        for column in 1..N {
            for half in 0..2 {
                l[column][half] = vsraq_n_s64::<32>(l[column][half], l[column - 1][half]);
                l[column - 1][half] = vandq_s64(l[column - 1][half], low);
            }
        }
        // -c for c the nearest integers to f / 2^32.
        let c = vrshrn_high_n_s64::<32>(vrshrn_n_s64::<32>(f0), f1);
        add(&mut l, vnegq_s32(c), q_digits);
        for half in 0..2 {
            let next = vsraq_n_s64::<32>(l[1][half], l[0][half]);
            let mut high = vsraq_n_s64::<32>(l[2][half], next);
            let low = vsliq_n_s64::<32>(l[0][half], next);
            if N == 4 {
                let top = vsraq_n_s64::<32>(l[3][half], high);
                high = vsliq_n_s64::<32>(high, top);
            }
            // Plus q if negative, with the carry of the low words.
            let negative = vshrq_n_s64::<63>(high);
            let sum = vaddq_s64(low, vandq_s64(negative, q0));
            let carry = vcgtq_u64(vreinterpretq_u64_s64(low), vreinterpretq_u64_s64(sum));
            let high = vaddq_s64(high, vandq_s64(negative, q1));
            let high = vsubq_s64(high, vreinterpretq_s64_u64(carry));
            for (k, x) in [vzip1q_s64(sum, high), vzip2q_s64(sum, high)]
                .into_iter()
                .enumerate()
            {
                let mut words = [0; 2];
                store64(&mut words, x);
                out[2 * half + k] = u128::from(words[0]) | u128::from(words[1]) << 64;
            }
        }
    }
}

/// [`super::Lanes::finish_double`].
#[target_feature(enable = "neon")]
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
