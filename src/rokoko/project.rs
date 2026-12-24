//! The random projections of a round (paper §5) with the reference's batching.
//!
//! $`J`$ is a $`H\times\rho H`$ matrix of entries in $`\{-1,0,1\}`$ ([`TernaryMatrix`]),
//! $`H=256`$. The coarse image of a witness $`W\in\mathcal R_q^{h\times w}`$ is
//! $`V=(I_{h/\rho H}\otimes J)W`$ over ring elements. The fine image projects coefficients: block
//! $`c`$ of a column holds $`\rho H/128`$ ring elements, whose $`\rho H`$ coefficients $`J`$ maps
//! to $`H`$ integers, packed as the coefficients of $`H/128=2`$ ring elements of $`V'`$. Its
//! consistency is proven through two batched rows $`B_b=\sum_cc_{0,b}[c]\sum_mW[c\cdot iw+m]
//! \,j_b[m]`$ with $`j_b[m]=\sigma\bigl(\sum_{t<128}(c_{1,b}^TJ)[128m+t]X^t\bigr)`$, so that
//! $`\mathrm{ct}(B_b)=(c_{0,b}\otimes c_{1,b})^TV_{\mathrm{tr}}`$.
//!
//! The prover projects the coefficients of the witness as small integers (its digits), the rows
//! of $`J`$ as bit planes ([`apply`]); the verifier combines the rows of $`J`$ by tables over its
//! bytes ([`combine2`]).
use super::{
    field::F2,
    gadgets::R,
    ring::{D, add, conj_coeffs, lift_any, reduce64, sub, to_slots},
    sample::TernaryMatrix,
};

/// Lanes per slice of [`apply`]: one vector of 16 `i32` (AVX-512), four with NEON.
pub(crate) const SLICE: usize = 16;

/// Signed sums per group of four inputs: entry $`\sum_c3^ct_c`$ is $`\sum_c(t_c-1)x_c`$.
const SUMS: usize = 81;

/// A ternary matrix as the selections of [`apply`]: for row `k` and block `b` of 16 columns,
/// `sel[(b * rows + k) * 4 + g]` is the entry of the four columns `16b + 4g..16b + 4g + 4` in
/// the signed sums of group `g`, offset by `81 g`: $`81g+\sum_c3^c(1+J_{k,16b+4g+c})`$.
pub(crate) struct Selections {
    rows: usize,
    cols: usize,
    sel: Vec<u16>,
}

impl Selections {
    /// The selections of `j`, whose columns are a multiple of 64.
    pub(crate) fn of(j: &TernaryMatrix) -> Self {
        let (rows, cols) = (j.rows, j.cols);
        assert!(cols % 64 == 0, "64 columns per word");
        // Base-3 index of four entries from their bits: entry c is 1 + pos_c - neg_c.
        let index: [u16; 256] = std::array::from_fn(|m| {
            (0..4).rev().fold(0u16, |acc, c| {
                let (p, n) = ((m >> c) & 1, (m >> (4 + c)) & 1);
                3 * acc + (1 + p - n) as u16
            })
        });
        let (pos, neg) = j.planes();
        let words = cols / 64;
        let blocks = cols / 16;
        let mut sel = vec![0u16; blocks * rows * 4];
        for k in 0..rows {
            for w in 0..words {
                let (p, n) = (pos[k * words + w], neg[k * words + w]);
                for q in 0..16 {
                    let m = ((p >> (4 * q)) & 15) | (((n >> (4 * q)) & 15) << 4);
                    let (b, g) = (4 * w + q / 4, q % 4);
                    sel[(b * rows + k) * 4 + g] = 81 * g as u16 + index[m as usize];
                }
            }
        }
        Self { rows, cols, sel }
    }
}

/// The inputs of [`apply`] by slices of [`SLICE`] lanes: the 16 vectors of a block of inputs.
pub(crate) trait Inputs {
    /// The number of slices.
    fn slices(&self) -> usize;
    /// Inputs `16 b..16 b + 16` of slice `s` into `w`, [`SLICE`] lanes each.
    fn block(&self, s: usize, b: usize, w: &mut [[i32; SLICE]; 16]);
    /// The inputs as data, offsets and stride where their lanes are contiguous (for the SIMD
    /// kernels).
    #[cfg_attr(not(feature = "simd"), allow(dead_code))]
    fn strided(&self) -> Option<(&[i32], &[usize], usize)> {
        None
    }
}

/// Inputs whose lanes are contiguous: input `i` of slice `s` at `data[offsets[s] + i * stride..]`.
pub(crate) struct Strided<'a> {
    pub(crate) data: &'a [i32],
    pub(crate) offsets: Vec<usize>,
    pub(crate) stride: usize,
}

impl Inputs for Strided<'_> {
    fn slices(&self) -> usize {
        self.offsets.len()
    }

    fn strided(&self) -> Option<(&[i32], &[usize], usize)> {
        Some((self.data, &self.offsets, self.stride))
    }

    #[inline(always)]
    fn block(&self, s: usize, b: usize, w: &mut [[i32; SLICE]; 16]) {
        let base = self.offsets[s] + 16 * b * self.stride;
        for (i, w) in w.iter_mut().enumerate() {
            w.copy_from_slice(&self.data[base + i * self.stride..][..SLICE]);
        }
    }
}

#[cfg(test)]
/// Inputs whose lanes are apart and whose inputs are contiguous: lane `l` of slice `s` reads
/// input `i` at `data[bases[s][l] + i]`, and lanes without a base are zero.
pub(crate) struct Gathered<'a> {
    pub(crate) data: &'a [i32],
    pub(crate) bases: Vec<[Option<usize>; SLICE]>,
}

#[cfg(test)]
impl Inputs for Gathered<'_> {
    fn slices(&self) -> usize {
        self.bases.len()
    }

    #[inline(always)]
    fn block(&self, s: usize, b: usize, w: &mut [[i32; SLICE]; 16]) {
        for (l, base) in self.bases[s].iter().enumerate() {
            match base {
                Some(base) => {
                    let row: &[i32; 16] = self.data[base + 16 * b..][..16]
                        .try_into()
                        .expect("16 inputs");
                    for i in 0..16 {
                        w[i][l] = row[i];
                    }
                }
                None => {
                    for w in w.iter_mut() {
                        w[l] = 0;
                    }
                }
            }
        }
    }
}

/// `out[(s * rows + k) * SLICE + l] = sum_i J[k][i] x_i[l]` over the inputs of slice `s`, in
/// wrapping `i32` arithmetic, compiled for the widest vectors the processor has
/// ([`crate::vectorize::vectorize_wide`]).
///
/// By the method of four Russians over signed groups: for each block of 16 inputs the 81 signed
/// sums of each group of four, then each row adds the four sums it selects. A slice's sums and
/// rows (21 and 16 KiB) stay in the first-level cache.
pub(crate) fn apply<I: Inputs>(sel: &Selections, inputs: &I) -> Vec<i32> {
    #[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
    if let Some((data, offsets, stride)) = inputs.strided()
        && let Some(out) =
            crate::simd::rokoko_project(&sel.sel, sel.rows, sel.cols, data, offsets, stride)
    {
        return out;
    }
    crate::vectorize::vectorize_wide(Apply { sel, inputs })
}

struct Apply<'a, I> {
    sel: &'a Selections,
    inputs: &'a I,
}

impl<I: Inputs> crate::vectorize::Vectorize for Apply<'_, I> {
    type Output = Vec<i32>;

    #[inline(always)]
    fn run(self) -> Vec<i32> {
        let Apply { sel, inputs } = self;
        let (rows, blocks) = (sel.rows, sel.cols / 16);
        let slices = inputs.slices();
        let mut out = vec![0i32; slices * rows * SLICE];
        let mut tables = vec![[0i32; SLICE]; 4 * SUMS];
        let mut acc = vec![[0i32; SLICE]; rows];
        let mut w = [[0i32; SLICE]; 16];
        for s in 0..slices {
            for a in acc.iter_mut() {
                *a = [0; SLICE];
            }
            for b in 0..blocks {
                inputs.block(s, b, &mut w);
                for (g, t) in tables.as_chunks_mut::<SUMS>().0.iter_mut().enumerate() {
                    signed_sums(t, &w[4 * g], &w[4 * g + 1], &w[4 * g + 2], &w[4 * g + 3]);
                }
                let chosen = &sel.sel[b * rows * 4..(b + 1) * rows * 4];
                for (a, c) in acc.iter_mut().zip(chosen.as_chunks::<4>().0) {
                    let t0 = &tables[usize::from(c[0])];
                    let t1 = &tables[usize::from(c[1])];
                    let t2 = &tables[usize::from(c[2])];
                    let t3 = &tables[usize::from(c[3])];
                    for l in 0..SLICE {
                        let x = t0[l]
                            .wrapping_add(t1[l])
                            .wrapping_add(t2[l].wrapping_add(t3[l]));
                        a[l] = a[l].wrapping_add(x);
                    }
                }
            }
            for (o, a) in out[s * rows * SLICE..(s + 1) * rows * SLICE]
                .as_chunks_mut::<SLICE>()
                .0
                .iter_mut()
                .zip(&acc)
            {
                o.copy_from_slice(a);
            }
        }
        out
    }
}

/// The 81 signed sums of `w0..w3` into `t`, each level built around the previous one in the
/// middle third of its range (entry 40 is the empty sum).
#[inline(always)]
fn signed_sums(
    t: &mut [[i32; SLICE]; SUMS],
    w0: &[i32; SLICE],
    w1: &[i32; SLICE],
    w2: &[i32; SLICE],
    w3: &[i32; SLICE],
) {
    for l in 0..SLICE {
        t[40][l] = 0;
        t[39][l] = 0i32.wrapping_sub(w0[l]);
        t[41][l] = w0[l];
    }
    for j in 0..3 {
        let m = t[39 + j];
        for l in 0..SLICE {
            t[36 + j][l] = m[l].wrapping_sub(w1[l]);
            t[42 + j][l] = m[l].wrapping_add(w1[l]);
        }
    }
    for j in 0..9 {
        let m = t[36 + j];
        for l in 0..SLICE {
            t[27 + j][l] = m[l].wrapping_sub(w2[l]);
            t[45 + j][l] = m[l].wrapping_add(w2[l]);
        }
    }
    for j in 0..27 {
        let m = t[27 + j];
        for l in 0..SLICE {
            t[j][l] = m[l].wrapping_sub(w3[l]);
            t[54 + j][l] = m[l].wrapping_add(w3[l]);
        }
    }
}

/// $`V=(I\otimes J)W`$ in slots, `height / ratio` rows by columns, from the coefficients of
/// $`W`$ (`height` rows by columns, 128 per element). Every block, column and coefficient is a
/// lane of one [`apply`].
pub(crate) fn coarse_image(j: &TernaryMatrix, coef: &[i32], height: usize) -> Vec<u64> {
    let width = coef.len() / (height * D);
    let (hh, cols) = (j.rows, j.cols);
    let blocks = height / cols;
    let out_h = blocks * hh;
    let per = D / SLICE;
    // Slice (blk, c, q): coefficients 16q..16q + 16 of the elements of block blk of column c.
    let mut offsets = Vec::with_capacity(blocks * width * per);
    for blk in 0..blocks {
        for c in 0..width {
            for q in 0..per {
                offsets.push((c * height + blk * cols) * D + q * SLICE);
            }
        }
    }
    let out = apply(
        &Selections::of(j),
        &Strided {
            data: coef,
            offsets,
            stride: D,
        },
    );
    let mut v = vec![0u64; out_h * width * D];
    for blk in 0..blocks {
        for c in 0..width {
            let first = (blk * width + c) * per;
            for k in 0..hh {
                let mut e = [0u64; D];
                for q in 0..per {
                    let src = &out[((first + q) * hh + k) * SLICE..][..SLICE];
                    for (d, &s) in e[q * SLICE..(q + 1) * SLICE].iter_mut().zip(src) {
                        *d = lift_any(i64::from(s));
                    }
                }
                to_slots(&e, &mut v[(c * out_h + blk * hh + k) * D..][..D]);
            }
        }
    }
    v
}

/// The fine image $`V'`$: in slots and as coefficients, `height / ratio` rows by columns, from
/// the coefficients of $`W`$ (`height` rows by columns). Every block and column is a lane of
/// one [`apply`].
pub(crate) fn fine_image(j: &TernaryMatrix, coef: &[i32], height: usize) -> (Vec<u64>, Vec<i32>) {
    let width = coef.len() / (height * D);
    let (hh, cols) = (j.rows, j.cols);
    let in_len = cols / D;
    let out_len = hh / D;
    let blocks = height / in_len;
    let out_h = blocks * out_len;
    let lanes = blocks * width;
    // Lane blk * width + c: the cols coefficients of block blk of column c, contiguous in
    // `coef`, moved into slices: input i of lane 16 s + l at x[(s * cols + i) * 16 + l].
    let slices = lanes.div_ceil(SLICE);
    let mut x = vec![0i32; slices * cols * SLICE];
    for lane in 0..lanes {
        let (blk, c) = (lane / width, lane % width);
        let src = &coef[(c * height + blk * in_len) * D..][..cols];
        let (s, l) = (lane / SLICE, lane % SLICE);
        for (dst, &v) in x[s * cols * SLICE..(s + 1) * cols * SLICE]
            .as_chunks_mut::<SLICE>()
            .0
            .iter_mut()
            .zip(src)
        {
            dst[l] = v;
        }
    }
    let offsets = (0..slices).map(|s| s * cols * SLICE).collect();
    let out = apply(
        &Selections::of(j),
        &Strided {
            data: &x,
            offsets,
            stride: SLICE,
        },
    );
    let mut v = vec![0u64; out_h * width * D];
    let mut vc = vec![0i32; out_h * width * D];
    for c in 0..width {
        for blk in 0..blocks {
            let lane = blk * width + c;
            let (s, l) = (lane / SLICE, lane % SLICE);
            for r in 0..out_len {
                let mut e = [0u64; D];
                let base = (c * out_h + blk * out_len + r) * D;
                for t in 0..D {
                    let val = out[(s * hh + r * D + t) * SLICE + l];
                    vc[base + t] = val;
                    e[t] = lift_any(i64::from(val));
                }
                to_slots(&e, &mut v[base..base + D]);
            }
        }
    }
    (v, vc)
}

/// $`(w_0^TJ,w_1^TJ)`$ for weights $`w_0,w_1\in\mathbb Z_q^{256}`$: as $`J=A-B`$ for bit
/// matrices, tables of the sums over each byte of 8 rows, 32 lookups for $`A`$ and 32 for $`B`$
/// per column.
pub(crate) fn combine2(j: &TernaryMatrix, w0: &[u64], w1: &[u64]) -> (Vec<u64>, Vec<u64>) {
    const G: usize = 32;
    debug_assert_eq!(j.rows, 8 * G);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        // The AVX-512 kernels, with the matrix's own bytes or generating them (verifiers never
        // store the matrix): the same residues.
        let tables = nibble_tables(w0, w1);
        let (mut out0, mut out1) = (vec![0u64; j.cols], vec![0u64; j.cols]);
        let done = match j.drawn() {
            Some(bytes) => {
                crate::simd::rokoko_combine2_bytes(bytes, j.cols, &tables, &mut out0, &mut out1)
            }
            None => {
                let (key, domain) = j.stream();
                crate::simd::rokoko_combine2_stream(
                    key, domain, j.cols, &tables, &mut out0, &mut out1,
                ) || crate::simd::rokoko_combine2_bytes(
                    j.bytes(),
                    j.cols,
                    &tables,
                    &mut out0,
                    &mut out1,
                )
            }
        };
        if done {
            return (out0, out1);
        }
    }
    combine2_scalar(j.bytes(), j.cols, w0, w1)
}

/// [`combine2`] by byte tables, without the SIMD kernels.
fn combine2_scalar(bytes: &[u8], cols: usize, w0: &[u64], w1: &[u64]) -> (Vec<u64>, Vec<u64>) {
    const G: usize = 32;
    let mut tables = vec![[0u64; 2]; G * 256];
    for g in 0..G {
        let t = &mut tables[g * 256..(g + 1) * 256];
        for byte in 1..256usize {
            let low = byte.trailing_zeros() as usize;
            let prev = t[byte & (byte - 1)];
            let k = 8 * g + low;
            t[byte] = [add(prev[0], w0[k]), add(prev[1], w1[k])];
        }
    }
    // Each entry is below q, 32 of them sum below 2^55.
    let mut out0 = vec![0u64; cols];
    let mut out1 = vec![0u64; cols];
    for (i, col) in bytes
        .as_chunks::<{ 2 * G }>()
        .0
        .iter()
        .take(cols)
        .enumerate()
    {
        let (mut a0, mut a1, mut b0, mut b1) = (0u64, 0u64, 0u64, 0u64);
        for g in 0..G {
            let ea = tables[g * 256 + col[g] as usize];
            let eb = tables[g * 256 + col[G + g] as usize];
            a0 += ea[0];
            a1 += ea[1];
            b0 += eb[0];
            b1 += eb[1];
        }
        out0[i] = sub(reduce64(a0), reduce64(b0));
        out1[i] = sub(reduce64(a1), reduce64(b1));
    }
    (out0, out1)
}

/// The sums of the nibble tables of the AVX-512 kernels: entry `(2n + w) * 16 + m` is the sum
/// of the weights `w` of rows `4n + t` for the bits `t` of `m`, modulo $`q`$.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn nibble_tables(w0: &[u64], w1: &[u64]) -> Vec<u64> {
    let mut tables = vec![0u64; 64 * 2 * 16];
    for (n, pair) in tables.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        for (w, weights) in [w0, w1].into_iter().enumerate() {
            let t = &mut pair[16 * w..16 * w + 16];
            for m in 1..16usize {
                t[m] = add(t[m & (m - 1)], weights[4 * n + m.trailing_zeros() as usize]);
            }
        }
    }
    tables
}

/// $`c^TJ`$ for $`c\in\mathbb Z_q^H`$.
#[cfg(test)]
pub(crate) fn row_combination(j: &TernaryMatrix, c: &[u64]) -> Vec<u64> {
    combine2(j, c, c).0
}

/// $`\phi^TJ`$ for $`\phi\in\mathbb F^H`$.
pub(crate) fn row_combination_f(j: &TernaryMatrix, phi: &[F2]) -> Vec<F2> {
    let c0: Vec<u64> = phi.iter().map(|f| f.c0).collect();
    let c1: Vec<u64> = phi.iter().map(|f| f.c1).collect();
    let (a, b) = combine2(j, &c0, &c1);
    a.into_iter().zip(b).map(|(x, y)| F2::new(x, y)).collect()
}

/// The vectors $`j[m]=\sigma\bigl(\sum_t(c^TJ)[128m+t]X^t\bigr)`$, in slots, from $`c^TJ`$.
pub(crate) fn jb_from(comb: &[u64]) -> Vec<R> {
    comb.as_chunks::<D>()
        .0
        .iter()
        .map(|chunk| {
            let mut s = [0u64; D];
            conj_coeffs(chunk, &mut s);
            let mut out = [0u64; D];
            to_slots(&s, &mut out);
            out
        })
        .collect()
}

/// $`j\_b`$ for both batches at once.
pub(crate) fn jb2(j: &TernaryMatrix, c1a: &[u64], c1b: &[u64]) -> (Vec<R>, Vec<R>) {
    let (a, b) = combine2(j, c1a, c1b);
    (jb_from(&a), jb_from(&b))
}

/// $`\sigma\bigl(\sum_te_1[t]X^t\bigr)`$ in slots.
pub(crate) fn conj_poly(e1: &[u64]) -> R {
    let mut s = [0u64; D];
    conj_coeffs(e1, &mut s);
    let mut out = [0u64; D];
    to_slots(&s, &mut out);
    out
}

/// The tensor $`\bigotimes_t(1-l_t,l_t)`$ of residues, the first layer most significant.
pub(crate) fn tensor_zq(layers: &[u64]) -> Vec<u64> {
    let mut v = vec![1u64];
    for &l in layers {
        let om = sub(1, l);
        v = v
            .iter()
            .flat_map(|&x| [super::ring::mul(x, om), super::ring::mul(x, l)])
            .collect();
    }
    v
}

/// The tensor of field layers.
pub(crate) fn tensor_f(layers: &[F2]) -> Vec<F2> {
    let mut v = vec![F2::ONE];
    for &l in layers {
        let om = l.one_minus();
        v = v.iter().flat_map(|&x| [x * om, x * l]).collect();
    }
    v
}

/// The batched row $`B_b[\mathit{col}]=\sum_cc_0[c]\sum_mW[c\cdot iw+m]\,j_b[m]`$ of a witness of
/// `height` rows by columns (slots).
pub(crate) fn batched_row(w: &[u64], height: usize, c0: &[u64], jb: &[R]) -> Vec<u64> {
    use super::commit::Acc;
    let width = w.len() / (height * D);
    let iw = jb.len();
    let blocks = height / iw;
    debug_assert_eq!(c0.len(), blocks);
    let mut out = vec![0u64; width * D];
    let jf = jb.concat();
    for col in 0..width {
        let mut total = [0u64; D];
        for (c, &c0c) in c0.iter().enumerate().take(blocks) {
            let mut acc = Acc::new();
            acc.mac_many(&w[(col * height + c * iw) * D..], D, &jf, D, iw);
            let mut s = [0u64; D];
            acc.reduce_into(&mut s);
            let ss = super::ring::shoup(c0c);
            for t in 0..D {
                total[t] = add(total[t], super::ring::mul_shoup(s[t], c0c, ss));
            }
        }
        out[col * D..(col + 1) * D].copy_from_slice(&total);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{
        gadgets::rmul,
        ring::{ct_slots, from_slots, lift, mul, tests::TestRng},
    };
    use super::*;

    fn small_witness(rng: &mut TestRng, height: usize, width: usize) -> (Vec<u64>, Vec<i32>) {
        let coef: Vec<i32> = (0..height * width * D)
            .map(|_| (rng.next() % 101) as i32 - 50)
            .collect();
        let mut ws = vec![0u64; coef.len()];
        for (a, b) in coef
            .as_chunks::<D>()
            .0
            .iter()
            .zip(ws.as_chunks_mut::<D>().0)
        {
            let c: Vec<u64> = a.iter().map(|&x| lift(i64::from(x))).collect();
            to_slots(&c, b);
        }
        (ws, coef)
    }

    /// The row combinations of a matrix that is drawn later (generated by the kernel where
    /// it runs) and of one drawn first equal those of the byte tables and the entries, at edge
    /// weights too.
    #[test]
    fn row_combinations_agree() {
        use super::super::ring::Q;
        let mut rng = TestRng(63);
        for (t, &(seed, index, cols)) in [
            ([9u8; 32], 0u32, 256usize),
            ([1u8; 32], 7, 8192),
            ([200u8; 32], 3, 64),
        ]
        .iter()
        .enumerate()
        {
            let (w0, w1): (Vec<u64>, Vec<u64>) = match t {
                0 => (
                    vec![Q - 1; 256],
                    (0..256)
                        .map(|k| if k % 3 == 0 { Q - 1 } else { 0 })
                        .collect(),
                ),
                _ => (
                    (0..256).map(|_| rng.residue()).collect(),
                    (0..256).map(|_| rng.residue()).collect(),
                ),
            };
            let later = TernaryMatrix::sample(&seed, index, 256, cols).unwrap();
            let fresh = combine2(&later, &w0, &w1);
            let first = TernaryMatrix::sample(&seed, index, 256, cols).unwrap();
            let scalar = combine2_scalar(first.bytes(), cols, &w0, &w1);
            assert_eq!(combine2(&first, &w0, &w1), scalar, "cols {cols}");
            assert_eq!(fresh, scalar, "cols {cols}");
            for i in [0, 1, cols / 2, cols - 1] {
                let (mut s0, mut s1) = (0u64, 0u64);
                for k in 0..256 {
                    match first.get(k, i) {
                        1 => (s0, s1) = (add(s0, w0[k]), add(s1, w1[k])),
                        -1 => (s0, s1) = (sub(s0, w0[k]), sub(s1, w1[k])),
                        _ => {}
                    }
                }
                assert_eq!((scalar.0[i], scalar.1[i]), (s0, s1));
            }
        }
    }

    /// [`apply`] on both input layouts against the sums over the entries, with padding lanes and
    /// with sums that wrap.
    #[test]
    fn projection_kernel_matches_the_entries() {
        let mut rng = TestRng(62);
        let (cols, lanes) = (192usize, 37usize);
        let j = TernaryMatrix::sample(&[7u8; 32], 3, 256, cols).unwrap();
        let sel = Selections::of(&j);
        for big in [false, true] {
            // Input i of lane t at x[t * cols + i].
            let x: Vec<i32> = (0..lanes * cols)
                .map(|_| {
                    if big {
                        rng.next() as i32
                    } else {
                        (rng.next() % 2001) as i32 - 1000
                    }
                })
                .collect();
            let want = |k: usize, t: usize| {
                (0..cols).fold(0i32, |s, i| {
                    s.wrapping_add((j.get(k, i) as i32).wrapping_mul(x[t * cols + i]))
                })
            };
            let slices = lanes.div_ceil(SLICE);
            let bases = (0..slices)
                .map(|s| {
                    std::array::from_fn(|l| (s * SLICE + l < lanes).then(|| (s * SLICE + l) * cols))
                })
                .collect();
            let got = apply(&sel, &Gathered { data: &x, bases });
            // The same inputs with contiguous lanes: input i of lane t at y[i * stride + t].
            let stride = slices * SLICE;
            let mut y = vec![0i32; cols * stride];
            for t in 0..lanes {
                for i in 0..cols {
                    y[i * stride + t] = x[t * cols + i];
                }
            }
            let offsets = (0..slices).map(|s| s * SLICE).collect();
            let strided = apply(
                &sel,
                &Strided {
                    data: &y,
                    offsets,
                    stride,
                },
            );
            for k in 0..256 {
                for t in 0..lanes {
                    let at = ((t / SLICE) * 256 + k) * SLICE + t % SLICE;
                    assert_eq!(got[at], want(k, t), "k={k} t={t} big={big}");
                    assert_eq!(strided[at], got[at]);
                }
            }
        }
    }

    #[test]
    fn kernels_match_the_definitions() {
        let mut rng = TestRng(61);
        let j = TernaryMatrix::sample(&[6u8; 32], 0, 256, 512).unwrap();
        assert_eq!(j.planes().0.len(), 256 * 8);
        // combine2 against entry-wise sums.
        let w0: Vec<u64> = (0..256).map(|_| rng.residue()).collect();
        let w1: Vec<u64> = (0..256).map(|_| rng.residue()).collect();
        let (a, b) = combine2(&j, &w0, &w1);
        for i in [0usize, 1, 63, 64, 300, 511] {
            let (mut s0, mut s1) = (0u64, 0u64);
            for k in 0..256 {
                match j.get(k, i) {
                    1 => {
                        s0 = add(s0, w0[k]);
                        s1 = add(s1, w1[k]);
                    }
                    -1 => {
                        s0 = sub(s0, w0[k]);
                        s1 = sub(s1, w1[k]);
                    }
                    _ => {}
                }
            }
            assert_eq!((a[i], b[i]), (s0, s1), "column {i}");
        }
        // The coarse image against ring sums.
        let (ws, coef) = small_witness(&mut rng, 1024, 2);
        let v = coarse_image(&j, &coef, 1024);
        for (c, blk, k) in [(0usize, 0usize, 0usize), (1, 1, 255), (0, 1, 17)] {
            let mut want = [0u64; D];
            for i in 0..512 {
                let x = &ws[(c * 1024 + blk * 512 + i) * D..][..D];
                match j.get(k, i) {
                    1 => super::super::ring::add_assign(&mut want, x),
                    -1 => super::super::ring::sub_assign(&mut want, x),
                    _ => {}
                }
            }
            assert_eq!(&v[(c * 512 + blk * 256 + k) * D..][..D], &want[..]);
        }
        // The fine image against coefficient sums.
        let (vs, vc) = fine_image(&j, &coef, 1024);
        let (c, blk, r) = (1usize, 3usize, 1usize);
        let mut want = [0u64; D];
        for (t, w) in want.iter_mut().enumerate() {
            let k = r * D + t;
            let mut s = 0i64;
            for i in 0..512 {
                let e = &coef[(c * 1024 + blk * 4 + i / D) * D..][..D];
                s += i64::from(j.get(k, i)) * i64::from(e[i % D]);
            }
            *w = lift_any(s);
        }
        let out_h = 1024 / 4 * 2;
        let mut got = [0u64; D];
        from_slots(&vs[(c * out_h + blk * 2 + r) * D..][..D], &mut got);
        assert_eq!(got, want);
        assert_eq!(
            lift_any(i64::from(vc[(c * out_h + blk * 2 + r) * D + 5])),
            want[5]
        );
    }

    #[test]
    fn batched_rows_have_the_projected_constant_terms() {
        let mut rng = TestRng(60);
        let (ratio, height, width) = (4usize, 16usize, 2usize);
        let j = TernaryMatrix::sample(&[5u8; 32], 0, 256, ratio * 256).unwrap();
        let (ws, coef) = small_witness(&mut rng, height, width);
        let (v, _) = fine_image(&j, &coef, height);
        let iw = ratio * 256 / D;
        let blocks = height / iw;
        let out_len = 2;
        let c0 = tensor_zq(
            &(0..blocks.trailing_zeros())
                .map(|_| rng.residue())
                .collect::<Vec<_>>(),
        );
        let e0l: Vec<u64> = vec![rng.residue()];
        let e1l: Vec<u64> = (0..7).map(|_| rng.residue()).collect();
        let c1 = tensor_zq(&[e0l.clone(), e1l.clone()].concat());
        let jbv = jb_from(&row_combination(&j, &c1));
        let b = batched_row(&ws, height, &c0, &jbv);
        let e0 = tensor_zq(&e0l);
        let e1 = tensor_zq(&e1l);
        let e = conj_poly(&e1);
        for col in 0..width {
            let mut s = [0u64; D];
            for c in 0..blocks {
                for m in 0..out_len {
                    let x = &v[(col * blocks * out_len + c * out_len + m) * D..][..D];
                    let k = mul(c0[c], e0[m]);
                    for t in 0..D {
                        s[t] = add(s[t], mul(x[t], k));
                    }
                }
            }
            let rhs = ct_slots(&rmul(&e, &s));
            assert_eq!(ct_slots(&b[col * D..(col + 1) * D]), rhs, "col {col}");
        }
    }
}

#[cfg(test)]
mod speed {
    use super::super::ring::tests::TestRng;
    use super::*;

    /// The verifier's row combinations alone: generated by the kernel, from stored bytes, and
    /// by the byte tables, per column.
    #[test]
    #[ignore = "timing"]
    fn combine2_speed() {
        let mut rng = TestRng(92);
        let cols = 32768;
        let reps = 200;
        let w0: Vec<u64> = (0..256).map(|_| rng.residue()).collect();
        let w1: Vec<u64> = (0..256).map(|_| rng.residue()).collect();
        let t = std::time::Instant::now();
        for r in 0..reps {
            let j = TernaryMatrix::sample(&[1u8; 32], r, 256, cols).unwrap();
            std::hint::black_box(combine2(&j, &w0, &w1));
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / (reps as usize * cols) as f64;
        eprintln!("combine2, drawn by the kernel: {ns:.2} ns per column");
        let j = TernaryMatrix::sample(&[1u8; 32], 0, 256, cols).unwrap();
        j.bytes();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(combine2(&j, &w0, &w1));
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / (reps as usize * cols) as f64;
        eprintln!("combine2, from bytes: {ns:.2} ns per column");
        let t = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(combine2_scalar(j.bytes(), cols, &w0, &w1));
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / (reps as usize * cols) as f64;
        eprintln!("combine2, byte tables: {ns:.2} ns per column");
        let t = std::time::Instant::now();
        for r in 0..reps {
            std::hint::black_box(
                TernaryMatrix::sample(&[1u8; 32], r, 256, cols)
                    .unwrap()
                    .bytes()
                    .len(),
            );
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / (reps as usize * cols) as f64;
        eprintln!("drawing the bytes: {ns:.2} ns per column");
    }

    #[test]
    #[ignore = "timing"]
    fn projection_speed() {
        let mut rng = TestRng(91);
        let cols = 32768;
        let t = std::time::Instant::now();
        let reps = 20;
        for _ in 0..reps {
            std::hint::black_box(TernaryMatrix::sample(&[1u8; 32], 0, 256, cols).unwrap());
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        eprintln!(
            "sample 256 x {cols}: {ms:.3} ms ({:.2} GB/s)",
            (64 * cols) as f64 / ms / 1e6
        );
        let j = TernaryMatrix::sample(&[1u8; 32], 0, 256, cols).unwrap();
        let w0: Vec<u64> = (0..256).map(|_| rng.residue()).collect();
        let w1: Vec<u64> = (0..256).map(|_| rng.residue()).collect();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(combine2(&j, &w0, &w1));
        }
        eprintln!(
            "combine2 256 x {cols}: {:.3} ms",
            t.elapsed().as_secs_f64() * 1e3 / reps as f64
        );
        // The prover's kernel, coarse shape (8192 inputs, 1024 lanes) and fine shape.
        for &(c, len) in &[(8192usize, 1024usize), (16384, 256)] {
            let jj = TernaryMatrix::sample(&[2u8; 32], 0, 256, c).unwrap();
            let x: Vec<i32> = (0..c * len).map(|i| (i % 255) as i32 - 127).collect();
            let t = std::time::Instant::now();
            let sel = Selections::of(&jj);
            let ts = t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            let offsets = (0..len / SLICE).map(|s| s * SLICE).collect();
            let out = apply(
                &sel,
                &Strided {
                    data: &x,
                    offsets,
                    stride: len,
                },
            );
            std::hint::black_box(&out);
            eprintln!(
                "apply {c} x {len}: selections {ts:.3} ms, strided {:.3} ms",
                t.elapsed().as_secs_f64() * 1e3
            );
            let t = std::time::Instant::now();
            let bases = (0..len / SLICE)
                .map(|s| std::array::from_fn(|l| Some((s * SLICE + l) * c)))
                .collect();
            let out = apply(&sel, &Gathered { data: &x, bases });
            std::hint::black_box(&out);
            eprintln!(
                "apply {c} x {len}: gathered {:.3} ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        let comb = combine2(&j, &w0, &w1).0;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(jb_from(&comb));
        }
        eprintln!(
            "jb_from {cols}: {:.3} ms",
            t.elapsed().as_secs_f64() * 1e3 / reps as f64
        );
    }
}
