//! Commitment keys and commitments.
//!
//! Row $`j`$ of the key for vectors of length $`2^m`$ is the tensor
//! $`\bigotimes_{t<m}(1-a_{j,t},a_{j,t})`$ of the last $`m`$ of [`LAYERS`] uniform ring elements
//! $`a_{j,0},\dots`$ drawn from the public-parameter seed, the first factor indexing the most
//! significant bit (the row-tensor vSIS keys of the paper, with the reference's factors). A prover
//! expands the rows it needs ([`ProverKeys`]), a verifier evaluates their multilinear extensions
//! from the layers ([`Keys::layers`]).
//!
//! The basic commitment of a matrix $`W`$ is $`Y=FW`$ for the first `rank` rows $`F`$ of the key
//! of its height. A recursive commitment ([`commit_tree`]) decomposes its input rows into digit
//! planes, commits the vector of planes with a key, and commits that commitment in turn: the
//! commitment scheme of the paper's Fig. 1, laid out as in [`super::layout::LevelShape`].
use super::{
    decompose::{decompose_coeffs_to_slots_coef, decompose_slots_coef},
    field::{F2, embedded},
    layout::LevelShape,
    params::{POLY_BASE_LOG, POLY_CHUNKS},
    ring::{D, mul_slots, reduce128, sub},
    sample::{Uniform, purpose},
};
use crate::{Error, rand::PublicAes};
use std::collections::HashMap;

/// Layers per key row: keys up to length $`2^{20}`$.
pub(crate) const LAYERS: usize = 20;
/// Key rows.
pub(crate) const ROWS: usize = 16;

/// The layers of every key row, from the public-parameter seed.
#[derive(Clone)]
pub(crate) struct Keys {
    /// Layer $`t`$ of row $`j`$ at `layers[(j * LAYERS + t) * D..]`, in slots.
    layers: Vec<u64>,
}

impl Keys {
    pub(crate) fn new(pp_seed: &[u8; 32]) -> Result<Self, Error> {
        let aes = PublicAes::new(pp_seed);
        let mut layers = vec![0u64; ROWS * LAYERS * D];
        for j in 0..ROWS {
            for t in 0..LAYERS {
                let mut u = Uniform::new(&aes, purpose::KEY_LAYER, ((j << 16) | t) as u32);
                u.fill(&mut layers[(j * LAYERS + t) * D..][..D])?;
            }
        }
        Ok(Self { layers })
    }

    /// The layers of row `j` for length $`2^m`$, most significant first.
    pub(crate) fn layers(&self, j: usize, m: usize) -> impl Iterator<Item = &[u64]> {
        assert!(j < ROWS && m <= LAYERS, "key shape");
        (LAYERS - m..LAYERS).map(move |t| &self.layers[(j * LAYERS + t) * D..][..D])
    }

    /// Row `j` of the key for length $`2^m`$, expanded.
    pub(crate) fn expand(&self, j: usize, m: usize) -> Vec<u64> {
        let one = embedded(F2::ONE);
        let mut v = one.to_vec();
        for a in self.layers(j, m) {
            let mut one_minus = [0u64; D];
            for ((o, &x), &u) in one_minus.iter_mut().zip(a).zip(&one) {
                *o = sub(u, x);
            }
            let mut next = vec![0u64; 2 * v.len()];
            for (i, src) in v.as_chunks::<D>().0.iter().enumerate() {
                let (e0, e1) = next[2 * i * D..(2 * i + 2) * D].split_at_mut(D);
                mul_slots(src, &one_minus, e0);
                mul_slots(src, a, e1);
            }
            v = next;
        }
        v
    }
}

/// The expanded key rows a prover uses, by (length exponent, row).
pub(crate) struct ProverKeys {
    pub(crate) keys: Keys,
    rows: HashMap<(usize, usize), Vec<u64>>,
}

impl ProverKeys {
    pub(crate) fn new(keys: Keys) -> Self {
        Self {
            keys,
            rows: HashMap::new(),
        }
    }

    /// Expand rows `0..rank` for length `len` if they are not yet.
    pub(crate) fn prepare(&mut self, len: usize, rank: usize) {
        let m = len.trailing_zeros() as usize;
        assert!(len.is_power_of_two(), "key lengths are powers of two");
        for j in 0..rank {
            if !self.rows.contains_key(&(m, j)) {
                let row = self.keys.expand(j, m);
                self.rows.insert((m, j), row);
            }
        }
    }

    /// Row `j` for length `len`, expanded by [`ProverKeys::prepare`].
    pub(crate) fn row(&self, len: usize, j: usize) -> &[u64] {
        let m = len.trailing_zeros() as usize;
        self.rows.get(&(m, j)).expect("key row prepared")
    }
}

/// Accumulators of a sum of slot products, reduced once at the end.
pub(crate) struct Acc(pub(crate) [u128; D]);

impl Acc {
    pub(crate) fn new() -> Self {
        Self([0; D])
    }

    /// `+= a b` for slot vectors: each product is below $`2^{102}`$, so $`2^{25}`$ of them fit.
    #[inline(always)]
    pub(crate) fn mac(&mut self, a: &[u64], b: &[u64]) {
        let h = D / 2;
        for j in 0..h {
            let (a0, a1, b0, b1) = (a[j], a[h + j], b[j], b[h + j]);
            self.0[j] += a0 as u128 * b0 as u128 + 3 * (a1 as u128 * b1 as u128);
            self.0[h + j] += a0 as u128 * b1 as u128 + a1 as u128 * b0 as u128;
        }
    }

    /// `+= sum_t a_t b_t` for `n` slot vectors at strides `sa` and `sb` (in words): the IFMA
    /// kernel where it runs.
    pub(crate) fn mac_many(&mut self, a: &[u64], sa: usize, b: &[u64], sb: usize, n: usize) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if crate::simd::rokoko_mac(&mut self.0, a, sa, b, sb, n) {
            return;
        }
        for t in 0..n {
            self.mac(&a[t * sa..t * sa + D], &b[t * sb..t * sb + D]);
        }
    }

    pub(crate) fn reduce_into(&self, out: &mut [u64]) {
        for (o, &x) in out.iter_mut().zip(&self.0) {
            *o = reduce128(x);
        }
    }
}

/// `out[i][c] = sum_k rows[i][k] m[k][c]` for a matrix `m` of `height` rows stored by columns
/// (element $`(k,c)`$ at `m[(c * height + k) * D..]`), `out` by rows (`(i * width + c) * D`).
/// Blocks of [`ROWS_BLOCK`] positions: a block of every row stays in cache while all columns
/// read it.
pub(crate) fn rows_times_matrix(rows: &[&[u64]], m: &[u64], height: usize, out: &mut [u64]) {
    let width = m.len() / (height * D);
    debug_assert_eq!(out.len(), rows.len() * width * D);
    let mut accs: Vec<Acc> = (0..rows.len() * width).map(|_| Acc::new()).collect();
    for k0 in (0..height).step_by(ROWS_BLOCK) {
        let kn = ROWS_BLOCK.min(height - k0);
        for c in 0..width {
            let col = &m[(c * height + k0) * D..(c * height + k0 + kn) * D];
            for (i, r) in rows.iter().enumerate() {
                accs[i * width + c].mac_many(&r[k0 * D..(k0 + kn) * D], D, col, D, kn);
            }
        }
    }
    for (i, acc) in accs.iter().enumerate() {
        acc.reduce_into(&mut out[i * D..(i + 1) * D]);
    }
}

/// The slots of a matrix of `height` elements by columns.
pub(crate) enum Slots {
    /// Stored: element $`(k,c)`$ at `[(c * height + k) * D..]`.
    Stored(Vec<u64>),
    /// The digits in base $`2^{16}`$ of the residues `poly` (`height / POLY_CHUNKS` elements by
    /// columns), computed where they are read: element $`(\ell k+d,c)`$ is digit $`d`$ of
    /// element $`(k,c)`$ of `poly`, $`\ell=`$ [`POLY_CHUNKS`]. The committed polynomial's
    /// matrix, which is read twice more and not worth storing in slots.
    Digits(Vec<u64>),
}

/// A matrix by columns whose blocks of elements can be read in slots.
pub(crate) trait Blocks {
    /// Elements `k0..k0 + kn` of column `col` of a matrix of `height` elements in slots, stored
    /// or computed into `buf`, and the largest centred magnitude of the coefficients decomposed
    /// for them (0 if stored).
    fn block<'a>(
        &'a self,
        height: usize,
        col: usize,
        k0: usize,
        kn: usize,
        buf: &'a mut Vec<u64>,
    ) -> (&'a [u64], u64);
}

impl Blocks for [u64] {
    fn block<'a>(
        &'a self,
        height: usize,
        col: usize,
        k0: usize,
        kn: usize,
        _: &'a mut Vec<u64>,
    ) -> (&'a [u64], u64) {
        (
            &self[(col * height + k0) * D..(col * height + k0 + kn) * D],
            0,
        )
    }
}

impl Blocks for Slots {
    fn block<'a>(
        &'a self,
        height: usize,
        col: usize,
        k0: usize,
        kn: usize,
        buf: &'a mut Vec<u64>,
    ) -> (&'a [u64], u64) {
        Slots::block(self, height, col, k0, kn, buf)
    }
}

impl Slots {
    /// The number of columns of a matrix of `height` elements.
    pub(crate) fn width(&self, height: usize) -> usize {
        match self {
            Slots::Stored(w) => w.len() / (height * D),
            Slots::Digits(p) => p.len() * POLY_CHUNKS / (height * D),
        }
    }

    /// Elements `k0..k0 + kn` of column `col` in slots, stored or computed into `buf`, and the
    /// largest centred magnitude of the coefficients decomposed for them (0 if stored).
    pub(crate) fn block<'a>(
        &'a self,
        height: usize,
        col: usize,
        k0: usize,
        kn: usize,
        buf: &'a mut Vec<u64>,
    ) -> (&'a [u64], u64) {
        match self {
            Slots::Stored(w) => (&w[(col * height + k0) * D..(col * height + k0 + kn) * D], 0),
            Slots::Digits(p) => {
                let l = POLY_CHUNKS;
                assert!(
                    k0.is_multiple_of(l) && kn.is_multiple_of(l),
                    "whole elements of the polynomial"
                );
                let h0 = height / l;
                buf.resize(kn * D, 0);
                let mut largest = 0;
                for r in 0..kn / l {
                    let src = &p[(col * h0 + k0 / l + r) * D..][..D];
                    let m = decompose_coeffs_to_slots_coef(
                        src,
                        POLY_BASE_LOG,
                        l,
                        &mut buf[l * r * D..],
                        None,
                        D,
                    );
                    largest = largest.max(m);
                }
                (&buf[..kn * D], largest)
            }
        }
    }

    /// The whole matrix in slots.
    pub(crate) fn to_vec(&self, height: usize) -> Vec<u64> {
        match self {
            Slots::Stored(w) => w.clone(),
            Slots::Digits(_) => {
                let width = self.width(height);
                let mut out = Vec::with_capacity(height * width * D);
                let mut buf = Vec::new();
                for c in 0..width {
                    out.extend_from_slice(self.block(height, c, 0, height, &mut buf).0);
                }
                out
            }
        }
    }
}

/// [`rows_times_matrix`] for a matrix given by its [`Slots`], each block of digits computed
/// once for all rows. Returns the largest centred magnitude of the decomposed coefficients.
pub(crate) fn rows_times_slots(rows: &[&[u64]], m: &Slots, height: usize, out: &mut [u64]) -> u64 {
    let Slots::Digits(_) = m else {
        let Slots::Stored(w) = m else { unreachable!() };
        rows_times_matrix(rows, w, height, out);
        return 0;
    };
    let width = m.width(height);
    debug_assert_eq!(out.len(), rows.len() * width * D);
    let mut accs: Vec<Acc> = (0..rows.len() * width).map(|_| Acc::new()).collect();
    let mut buf = Vec::new();
    let mut largest = 0;
    for k0 in (0..height).step_by(ROWS_BLOCK) {
        let kn = ROWS_BLOCK.min(height - k0);
        for c in 0..width {
            let (col, l) = m.block(height, c, k0, kn, &mut buf);
            largest = largest.max(l);
            for (i, r) in rows.iter().enumerate() {
                accs[i * width + c].mac_many(&r[k0 * D..(k0 + kn) * D], D, col, D, kn);
            }
        }
    }
    for (i, acc) in accs.iter().enumerate() {
        acc.reduce_into(&mut out[i * D..(i + 1) * D]);
    }
    largest
}

/// Positions per block of [`rows_times_matrix`]: 16 rows of 64 positions are 1 MiB, in L2.
const ROWS_BLOCK: usize = 64;

/// `sum_k v[k] w[k]` for slot vectors.
pub(crate) fn dot(v: &[u64], w: &[u64], out: &mut [u64]) {
    let mut acc = Acc::new();
    acc.mac_many(v, D, w, D, v.len().min(w.len()) / D);
    acc.reduce_into(out);
}

/// One level of a recursive commitment as committed: the vector of digit planes and its
/// commitment.
#[derive(Clone, Debug)]
pub(crate) struct LevelData {
    pub(crate) shape: LevelShape,
    /// `shape.committed_len` elements: digit `plane` of element `col` of row `row` at
    /// [`LevelShape::committed_index`], zeros at padding rows and planes.
    pub(crate) committed: Vec<u64>,
    /// The coefficients of `committed`, 128 per element.
    pub(crate) committed_coef: Vec<i32>,
    /// The `rank` elements of the commitment.
    pub(crate) commitment: Vec<u64>,
}

/// Commit to `input` (`shapes[0].rows` rows of `row_len` elements, by rows) with the levels
/// `shapes`: each level's commitment is the next level's input. The root is the last level's
/// commitment.
pub(crate) fn commit_tree(
    keys: &ProverKeys,
    shapes: &[LevelShape],
    input: &[u64],
) -> Vec<LevelData> {
    let mut out: Vec<LevelData> = Vec::with_capacity(shapes.len());
    let mut current = input.to_vec();
    for s in shapes {
        debug_assert_eq!(current.len(), s.rows * s.row_len * D);
        let mut committed = vec![0u64; s.committed_len * D];
        let mut committed_coef = vec![0i32; s.committed_len * D];
        for row in 0..s.rows {
            let start = s.committed_index(row, 0, 0) * D;
            let src = &current[row * s.row_len * D..(row + 1) * s.row_len * D];
            for (col, e) in src.as_chunks::<D>().0.iter().enumerate() {
                decompose_slots_coef(
                    e,
                    s.base_log,
                    s.chunks,
                    &mut committed[start + col * D..],
                    Some(&mut committed_coef[start + col * D..]),
                    s.row_len * D,
                );
            }
        }
        let mut commitment = vec![0u64; s.rank * D];
        for i in 0..s.rank {
            dot(
                keys.row(s.committed_len, i),
                &committed,
                &mut commitment[i * D..(i + 1) * D],
            );
        }
        current = commitment.clone();
        out.push(LevelData {
            shape: s.clone(),
            committed,
            committed_coef,
            commitment,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::{
        decompose::recompose_slots,
        layout::tree_shapes,
        params::Level,
        ring::{Q, tests::TestRng},
    };
    use super::*;

    #[test]
    fn expanded_rows_are_tensors_of_the_last_layers() {
        let keys = Keys::new(&[1u8; 32]).unwrap();
        let m = 4;
        let row = keys.expand(3, m);
        let layers: Vec<&[u64]> = keys.layers(3, m).collect();
        for x in 0..1usize << m {
            let mut want = embedded(F2::ONE);
            for (t, a) in layers.iter().enumerate() {
                let bit = (x >> (m - 1 - t)) & 1;
                let mut f = [0u64; D];
                if bit == 1 {
                    f.copy_from_slice(a);
                } else {
                    let one = embedded(F2::ONE);
                    for k in 0..D {
                        f[k] = sub(one[k], a[k]);
                    }
                }
                let mut p = [0u64; D];
                mul_slots(&want, &f, &mut p);
                want = p;
            }
            assert_eq!(&row[x * D..(x + 1) * D], &want[..], "x={x}");
        }
    }

    /// The kernel's sums against the scalar loop, across the flush boundary and with edge values.
    #[test]
    fn mac_many_matches_the_scalar_loop() {
        let mut rng = TestRng(31);
        for &n in &[1usize, 7, 1023, 1024, 1025, 3000] {
            for &(sa, sb) in &[(D, D), (3 * D, D), (D, 5 * D)] {
                let a: Vec<u64> = (0..n * sa)
                    .map(|i| match i % 97 {
                        0 => Q - 1,
                        1 => 0,
                        _ => rng.residue(),
                    })
                    .collect();
                let b: Vec<u64> = (0..n * sb)
                    .map(|i| if i % 89 == 0 { Q - 1 } else { rng.residue() })
                    .collect();
                let mut fast = Acc::new();
                fast.mac_many(&a, sa, &b, sb, n);
                let mut slow = Acc::new();
                for t in 0..n {
                    slow.mac(&a[t * sa..t * sa + D], &b[t * sb..t * sb + D]);
                }
                let (mut x, mut y) = ([0u64; D], [0u64; D]);
                fast.reduce_into(&mut x);
                slow.reduce_into(&mut y);
                assert_eq!(x, y, "n={n} sa={sa} sb={sb}");
            }
        }
    }

    #[test]
    fn tree_commitments_open() {
        let mut keys = ProverKeys::new(Keys::new(&[2u8; 32]).unwrap());
        let mut rng = TestRng(30);
        let top = Level::new(7, 8, 2, Some(Level::new(5, 11, 1, None)));
        let shapes = tree_shapes(&top, 3, 4);
        for s in &shapes {
            keys.prepare(s.committed_len, s.rank);
        }
        let input: Vec<u64> = (0..3 * 4 * D).map(|_| rng.residue()).collect();
        let data = commit_tree(&keys, &shapes, &input);
        assert_eq!(data.len(), 2);
        // Level 0's planes recompose to the input, padding is zero.
        let s = &data[0].shape;
        assert_eq!((s.segments, s.planes, s.committed_len), (4, 8, 4 * 8 * 4));
        for row in 0..3 {
            for col in 0..4 {
                let mut planes = vec![0u64; s.chunks * D];
                for p in 0..s.chunks {
                    let idx = s.committed_index(row, p, col) * D;
                    planes[p * D..(p + 1) * D].copy_from_slice(&data[0].committed[idx..idx + D]);
                }
                let mut back = [0u64; D];
                recompose_slots(&planes, s.base_log, s.chunks, D, &mut back);
                assert_eq!(&back[..], &input[(row * 4 + col) * D..][..D]);
            }
        }
        assert!(
            data[0].committed[s.committed_index(3, 0, 0) * D..]
                .iter()
                .all(|&x| x == 0)
        );
        // Level 1 commits level 0's commitment, the root has one element.
        assert_eq!(data[1].shape.row_len, 2);
        assert_eq!(data[1].commitment.len(), D);
        let mut want = [0u64; D];
        dot(keys.row(s.committed_len, 1), &data[0].committed, &mut want);
        assert_eq!(&data[0].commitment[D..], &want[..]);
    }
}

#[cfg(test)]
mod speed {
    use super::super::ring::{from_slots, mul_slots, tests::TestRng, to_slots};
    use super::*;

    #[test]
    #[ignore = "timing"]
    fn kernel_speed() {
        let mut rng = TestRng(90);
        for &n in &[256usize, 8192, 65536] {
            let a: Vec<u64> = (0..n * D).map(|_| rng.residue()).collect();
            let b: Vec<u64> = (0..n * D).map(|_| rng.residue()).collect();
            let mut out = [0u64; D];
            let reps = (1 << 20) / n;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                dot(&a, &b, &mut out);
                std::hint::black_box(&out);
            }
            let ns = t.elapsed().as_nanos() as f64 / (reps * n) as f64;
            eprintln!("dot of {n:>6}: {ns:.1} ns per ring MAC");
        }
        let a: Vec<u64> = (0..D).map(|_| rng.residue()).collect();
        let b: Vec<u64> = (0..D).map(|_| rng.residue()).collect();
        let mut o = [0u64; D];
        let reps = 200_000;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            mul_slots(std::hint::black_box(&a), &b, &mut o);
            std::hint::black_box(&o);
        }
        eprintln!(
            "mul_slots: {:.1} ns",
            t.elapsed().as_nanos() as f64 / reps as f64
        );
        let t = std::time::Instant::now();
        for _ in 0..reps {
            to_slots(std::hint::black_box(&a), &mut o);
            std::hint::black_box(&o);
        }
        eprintln!(
            "to_slots: {:.1} ns",
            t.elapsed().as_nanos() as f64 / reps as f64
        );
        let t = std::time::Instant::now();
        for _ in 0..reps {
            from_slots(std::hint::black_box(&a), &mut o);
            std::hint::black_box(&o);
        }
        eprintln!(
            "from_slots: {:.1} ns",
            t.elapsed().as_nanos() as f64 / reps as f64
        );
    }
}
