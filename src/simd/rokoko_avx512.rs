//! RoKoko's ternary projections with AVX-512F: `out[k] = sum_i J[k][i] x_i` for the 256 rows of
//! a matrix $`J`$ with entries in $`\{-1,0,1\}`$, on 16 lanes of `i32` at a time, in wrapping
//! arithmetic (`rokoko::project`).
//!
//! By the method of four Russians over signed groups: for each block of 16 inputs, the 81
//! signed sums $`\sum_c(t_c-1)x_c`$ of each group of four inputs, indexed by $`\sum_c3^ct_c`$,
//! then each row adds the four sums it selects. The sums of a block and the rows' accumulators
//! (21 and 16 KiB) stay in the first-level cache.
use core::arch::x86_64::*;

/// Signed sums per group of four inputs.
const SUMS: usize = 81;

/// The selections below this bound address the four groups' sums.
pub(super) const SELECTIONS: u16 = 4 * SUMS as u16;

/// Sixteen lanes at `p`.
///
/// # Safety
///
/// `p` is valid for reading 16 `i32`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load16(p: *const i32) -> __m512i {
    // SAFETY: as the caller guarantees.
    unsafe { _mm512_loadu_si512(p.cast()) }
}

/// The 81 signed sums of `w` into `t`, each level built around the previous one in the middle
/// third of its range (entry 40 is the empty sum).
#[inline]
#[target_feature(enable = "avx512f")]
fn signed_sums(t: &mut [__m512i; SUMS], w: [__m512i; 4]) {
    let zero = _mm512_setzero_si512();
    t[40] = zero;
    t[39] = _mm512_sub_epi32(zero, w[0]);
    t[41] = w[0];
    for j in 0..3 {
        let m = t[39 + j];
        t[36 + j] = _mm512_sub_epi32(m, w[1]);
        t[42 + j] = _mm512_add_epi32(m, w[1]);
    }
    for j in 0..9 {
        let m = t[36 + j];
        t[27 + j] = _mm512_sub_epi32(m, w[2]);
        t[45 + j] = _mm512_add_epi32(m, w[2]);
    }
    for j in 0..27 {
        let m = t[27 + j];
        t[j] = _mm512_sub_epi32(m, w[3]);
        t[54 + j] = _mm512_add_epi32(m, w[3]);
    }
}

/// `out[(s * rows + k) * 16 + l] = sum_i J[k][i] data[offsets[s] + i * stride + l]`, with
/// $`J`$ given by its selections: `sel[(b * rows + k) * 4 + g]` is the sum of group `g` of
/// inputs `16 b..16 b + 16` that row `k` adds, `81 g` plus its index.
///
/// # Safety
///
/// Every selection is below [`SELECTIONS`], `cols` is a multiple of 16, `sel` holds
/// `cols / 16 * rows * 4` selections, `out` holds `offsets.len() * rows * 16` lanes, and every
/// offset leaves `(cols - 1) * stride + 16` lanes of `data` from it.
#[target_feature(enable = "avx512f")]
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
    let zero = _mm512_setzero_si512();
    let mut tables = vec![zero; 4 * SUMS];
    let mut acc = vec![zero; rows];
    let t = tables.as_mut_ptr();
    for (s, &off) in offsets.iter().enumerate() {
        acc.fill(zero);
        for b in 0..blocks {
            // SAFETY: input 16 b + i < cols of this slice is at off + (16 b + i) stride, below
            // the bound the caller guarantees.
            let base = unsafe { data.as_ptr().add(off + 16 * b * stride) };
            for g in 0..4 {
                let first = 4 * g * stride;
                // SAFETY: as above.
                let w = unsafe {
                    [
                        load16(base.add(first)),
                        load16(base.add(first + stride)),
                        load16(base.add(first + 2 * stride)),
                        load16(base.add(first + 3 * stride)),
                    ]
                };
                let group: &mut [__m512i; SUMS] = (&mut tables[g * SUMS..(g + 1) * SUMS])
                    .try_into()
                    .expect("81 sums");
                signed_sums(group, w);
            }
            let chosen = &sel[b * rows * 4..(b + 1) * rows * 4];
            for (a, c) in acc.iter_mut().zip(chosen.as_chunks::<4>().0) {
                // SAFETY: every selection is below SELECTIONS = tables.len(), as the caller
                // guarantees, and the four groups' sums were written above.
                let x = unsafe {
                    let s0 = *t.add(usize::from(c[0]));
                    let s1 = *t.add(usize::from(c[1]));
                    let s2 = *t.add(usize::from(c[2]));
                    let s3 = *t.add(usize::from(c[3]));
                    _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3))
                };
                *a = _mm512_add_epi32(*a, x);
            }
        }
        for (k, a) in acc.iter().enumerate() {
            let o: &mut [i32; 16] = (&mut out[(s * rows + k) * 16..][..16])
                .try_into()
                .expect("16 lanes");
            // SAFETY: 16 writable lanes.
            unsafe { _mm512_storeu_si512(o.as_mut_ptr().cast(), *a) };
        }
    }
}

// The row combinations of the projection matrices, (w_0^T J, w_1^T J).
//
// J is stored by columns, 64 bytes each (bit t of byte g < 32 is a_{8g+t}, of byte 32 + g is
// b_{8g+t}, the entry a - b), the keystream of AES-256 in counter mode (`rand::PublicStream`).
// Eight columns are eight vectors, which an 8 by 8 transpose of 64-bit lanes turns into eight
// words per column, lane c holding column c. Each nibble of a word indexes the 16 sums of its
// group of 4 rows, held in two vectors, by `vpermt2q` (which reads the low four bits of each
// lane), and the sums of a tile's 32 columns stay in registers.

/// Columns per tile of [`combine2_bytes`] and [`combine2_stream`].
pub(super) const TILE: usize = 32;

/// The 8 by 8 transpose of 64-bit lanes: lane `c` of output `k` is lane `k` of input `c`.
#[inline]
#[target_feature(enable = "avx512f")]
fn transpose8(x: [__m512i; 8]) -> [__m512i; 8] {
    let idx = |a: [i64; 8]| _mm512_setr_epi64(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    let (lo1, hi1) = (
        idx([0, 8, 2, 10, 4, 12, 6, 14]),
        idx([1, 9, 3, 11, 5, 13, 7, 15]),
    );
    let (lo2, hi2) = (
        idx([0, 1, 8, 9, 4, 5, 12, 13]),
        idx([2, 3, 10, 11, 6, 7, 14, 15]),
    );
    let (lo4, hi4) = (
        idx([0, 1, 2, 3, 8, 9, 10, 11]),
        idx([4, 5, 6, 7, 12, 13, 14, 15]),
    );
    let zero = _mm512_setzero_si512();
    let mut a = [zero; 8];
    for i in 0..4 {
        a[2 * i] = _mm512_permutex2var_epi64(x[2 * i], lo1, x[2 * i + 1]);
        a[2 * i + 1] = _mm512_permutex2var_epi64(x[2 * i], hi1, x[2 * i + 1]);
    }
    let mut b = [zero; 8];
    for i in 0..2 {
        for j in 0..2 {
            b[4 * i + j] = _mm512_permutex2var_epi64(a[4 * i + j], lo2, a[4 * i + 2 + j]);
            b[4 * i + 2 + j] = _mm512_permutex2var_epi64(a[4 * i + j], hi2, a[4 * i + 2 + j]);
        }
    }
    let mut c = [zero; 8];
    for j in 0..4 {
        c[j] = _mm512_permutex2var_epi64(b[j], lo4, b[4 + j]);
        c[4 + j] = _mm512_permutex2var_epi64(b[j], hi4, b[4 + j]);
    }
    c
}

/// The signed sums of a tile: lane `c` of `acc[b][w]` is, for column `8b + c`, the sum of the
/// lookups of plane a minus those of plane b with the tables of weight `w`, in wrapping 64-bit
/// arithmetic (each plane's sum is below $`64q`$). `tables[(2n + w) * 16 + m]` is the sum of the
/// weights `w` of rows `4n + t` for the bits `t` of `m`.
///
/// # Safety
///
/// `tables` holds 2048 entries.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn tile_sums(words: &[[__m512i; 8]; 4], tables: &[u64]) -> [[__m512i; 2]; 4] {
    let zero = _mm512_setzero_si512();
    let mut acc = [[zero; 2]; 4];
    let t = tables.as_ptr();
    // SAFETY: entry (2n + w) 16 + 16 <= 2048 for n < 64, as the caller guarantees.
    let pair = |n: usize, w: usize| unsafe {
        let p = t.add((2 * n + w) * 16);
        (
            _mm512_loadu_si512(p.cast()),
            _mm512_loadu_si512(p.add(8).cast()),
        )
    };
    for g in 0..32 {
        // Byte g of each plane: rows 8g..8g + 4 (low nibble, group 2g) and 8g + 4..8g + 8.
        let (k, i) = (g / 8, g % 8);
        let lo = _mm512_set1_epi64((8 * i) as i64);
        let hi = _mm512_set1_epi64((8 * i + 4) as i64);
        let tl = [pair(2 * g, 0), pair(2 * g, 1)];
        let th = [pair(2 * g + 1, 0), pair(2 * g + 1, 1)];
        for (b, acc) in acc.iter_mut().enumerate() {
            let (wa, wb) = (words[b][k], words[b][4 + k]);
            let (ial, iah) = (_mm512_srlv_epi64(wa, lo), _mm512_srlv_epi64(wa, hi));
            let (ibl, ibh) = (_mm512_srlv_epi64(wb, lo), _mm512_srlv_epi64(wb, hi));
            for w in 0..2 {
                let ((l0, l1), (h0, h1)) = (tl[w], th[w]);
                let pa = _mm512_add_epi64(
                    _mm512_permutex2var_epi64(l0, ial, l1),
                    _mm512_permutex2var_epi64(h0, iah, h1),
                );
                let pb = _mm512_add_epi64(
                    _mm512_permutex2var_epi64(l0, ibl, l1),
                    _mm512_permutex2var_epi64(h0, ibh, h1),
                );
                acc[w] = _mm512_add_epi64(acc[w], _mm512_sub_epi64(pa, pb));
            }
        }
    }
    acc
}

/// The residues modulo $`q`$ of signed sums within $`\pm64q`$: $`x+64q<2^{57}`$ folded once by
/// $`2^{50}\equiv2687`$, below $`2q`$, then reduced.
#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn residues(acc: __m512i) -> __m512i {
    const Q: i64 = (1 << 50) - 2687;
    let x = _mm512_add_epi64(acc, _mm512_set1_epi64(64 * Q));
    let low = _mm512_and_si512(x, _mm512_set1_epi64((1 << 50) - 1));
    let r = _mm512_add_epi64(
        low,
        _mm512_mullo_epi64(_mm512_srli_epi64::<50>(x), _mm512_set1_epi64(2687)),
    );
    _mm512_min_epu64(r, _mm512_sub_epi64(r, _mm512_set1_epi64(Q)))
}

/// Store a tile's sums as residues at `out0[c0..c0 + 32]` and `out1[c0..c0 + 32]`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn store_tile(acc: &[[__m512i; 2]; 4], out0: &mut [u64], out1: &mut [u64], c0: usize) {
    for (b, acc) in acc.iter().enumerate() {
        for (w, out) in [&mut *out0, &mut *out1].into_iter().enumerate() {
            let o: &mut [u64; 8] = (&mut out[c0 + 8 * b..c0 + 8 * b + 8])
                .try_into()
                .expect("8 lanes");
            // SAFETY: 8 writable lanes.
            unsafe { _mm512_storeu_si512(o.as_mut_ptr().cast(), residues(acc[w])) };
        }
    }
}

/// `out_w[i] = sum_k J[k][i] w_w[k] mod q` for the columns of `bytes`, by the nibble tables of
/// the weights (see [`tile_sums`]).
///
/// # Safety
///
/// `cols` is a multiple of [`TILE`], `bytes` holds `64 * cols` bytes, `tables` 2048 entries,
/// and `out0` and `out1` `cols` lanes each.
#[target_feature(enable = "avx512f,avx512dq")]
pub(super) unsafe fn combine2_bytes(
    bytes: &[u8],
    cols: usize,
    tables: &[u64],
    out0: &mut [u64],
    out1: &mut [u64],
) {
    debug_assert!(cols.is_multiple_of(TILE) && bytes.len() >= 64 * cols && tables.len() == 2048);
    let p = bytes.as_ptr();
    for c0 in (0..cols).step_by(TILE) {
        let words: [[__m512i; 8]; 4] = std::array::from_fn(|b| {
            // SAFETY: columns c0 + 8b + c < cols are within `bytes`.
            transpose8(std::array::from_fn(|c| unsafe {
                _mm512_loadu_si512(p.add(64 * (c0 + 8 * b + c)).cast())
            }))
        });
        // SAFETY: `tables` holds 2048 entries.
        let acc = unsafe { tile_sums(&words, tables) };
        store_tile(&acc, out0, out1, c0);
    }
}

/// The round keys of AES-256 for `key` (FIPS 197), by AES-NI.
#[target_feature(enable = "aes,sse2")]
fn expand_key(key: &[u8; 32]) -> [__m128i; 15] {
    // The prefix XOR of the four words of `t`, then `x` added to each.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn mix(t: __m128i, x: __m128i) -> __m128i {
        let t = _mm_xor_si128(t, _mm_slli_si128::<4>(t));
        let t = _mm_xor_si128(t, _mm_slli_si128::<8>(t));
        _mm_xor_si128(t, x)
    }
    // SAFETY: 32 readable bytes.
    let (k0, k1) = unsafe {
        (
            _mm_loadu_si128(key.as_ptr().cast()),
            _mm_loadu_si128(key.as_ptr().add(16).cast()),
        )
    };
    let mut rk = [k0; 15];
    rk[1] = k1;
    // Even keys add SubWord(RotWord(w)) ^ rcon of the previous key's last word w, odd keys
    // SubWord(w).
    macro_rules! even {
        ($i:expr, $rcon:expr) => {
            rk[$i] = mix(
                rk[$i - 2],
                _mm_shuffle_epi32::<0xff>(_mm_aeskeygenassist_si128::<$rcon>(rk[$i - 1])),
            )
        };
    }
    macro_rules! odd {
        ($i:expr) => {
            rk[$i] = mix(
                rk[$i - 2],
                _mm_shuffle_epi32::<0xaa>(_mm_aeskeygenassist_si128::<0>(rk[$i - 1])),
            )
        };
    }
    even!(2, 0x01);
    odd!(3);
    even!(4, 0x02);
    odd!(5);
    even!(6, 0x04);
    odd!(7);
    even!(8, 0x08);
    odd!(9);
    even!(10, 0x10);
    odd!(11);
    even!(12, 0x20);
    odd!(13);
    even!(14, 0x40);
    rk
}

/// [`combine2_bytes`] for the matrix of the keystream of AES-256 under `key` with the IV
/// `LE64(domain) || 0^8` as the big-endian counter (`rand::PublicStream`): column `c` is the
/// blocks `4c..4c + 4`, encrypted in one vector by VAES and transposed without being stored.
///
/// # Safety
///
/// As [`combine2_bytes`] without `bytes`, on a processor with VAES and AES-NI (`cols` a
/// multiple of 8 suffices here).
#[target_feature(enable = "avx512f,avx512dq,avx512bw,vaes,aes")]
pub(super) unsafe fn combine2_stream(
    key: &[u8; 32],
    domain: u64,
    cols: usize,
    tables: &[u64],
    out0: &mut [u64],
    out1: &mut [u64],
) {
    debug_assert!(cols.is_multiple_of(TILE) && tables.len() == 2048);
    let rk: [__m512i; 15] = expand_key(key).map(|k| _mm512_broadcast_i32x4(k));
    // Block t of a vector: the low word is the domain, the high word the counter t, stored big
    // endian: the shuffle reverses bytes 8..16 of each block.
    let swap = 0x0809_0a0b_0c0d_0e0f_i64;
    let keep = 0x0706_0504_0302_0100_i64;
    let control = _mm512_set_epi64(swap, keep, swap, keep, swap, keep, swap, keep);
    let d = domain as i64;
    let mut ctr = _mm512_set_epi64(3, d, 2, d, 1, d, 0, d);
    let step = _mm512_set_epi64(4, 0, 4, 0, 4, 0, 4, 0);
    let zero = _mm512_setzero_si512();
    // The counters of the next eight columns, whitened by the first round key.
    let mut start = || {
        std::array::from_fn::<__m512i, 8, _>(|_| {
            let v = _mm512_xor_si512(_mm512_shuffle_epi8(ctr, control), rk[0]);
            ctr = _mm512_add_epi64(ctr, step);
            v
        })
    };
    let mut x = start();
    for k in &rk[1..14] {
        for v in x.iter_mut() {
            *v = _mm512_aesenc_epi128(*v, *k);
        }
    }
    for v in x.iter_mut() {
        *v = _mm512_aesenclast_epi128(*v, rk[14]);
    }
    let mut words = transpose8(x);
    let t = tables.as_ptr();
    for c0 in (0..cols).step_by(8) {
        // The lookups of these eight columns, with the 14 rounds of the next eight in between
        // (four per word, the last batch's next block thrown away), so that both kinds of
        // instruction run together. The bytes of a word are unrolled, so that the shifts are
        // immediates.
        let mut y = start();
        let mut acc = [zero; 2];
        for k in 0..4 {
            let (wa, wb) = (words[k], words[4 + k]);
            macro_rules! byte {
                ($i:expr) => {{
                    let g = 8 * k + $i;
                    let (ial, iah) = (
                        _mm512_srli_epi64::<{ 8 * $i }>(wa),
                        _mm512_srli_epi64::<{ 8 * $i + 4 }>(wa),
                    );
                    let (ibl, ibh) = (
                        _mm512_srli_epi64::<{ 8 * $i }>(wb),
                        _mm512_srli_epi64::<{ 8 * $i + 4 }>(wb),
                    );
                    for (w, acc) in acc.iter_mut().enumerate() {
                        // SAFETY: entries (2n + w) 16 + 16 <= 2048 for the groups n = 2g, 2g + 1
                        // < 64. Each permute gets its own load of the low half, which it may
                        // overwrite.
                        let look = |n: usize, idx: __m512i| unsafe {
                            let p = t.add((2 * n + w) * 16);
                            _mm512_permutex2var_epi64(
                                _mm512_loadu_si512(p.cast()),
                                idx,
                                _mm512_loadu_si512(p.add(8).cast()),
                            )
                        };
                        let pa = _mm512_add_epi64(look(2 * g, ial), look(2 * g + 1, iah));
                        let pb = _mm512_add_epi64(look(2 * g, ibl), look(2 * g + 1, ibh));
                        *acc = _mm512_add_epi64(*acc, _mm512_sub_epi64(pa, pb));
                    }
                }};
            }
            macro_rules! round {
                ($j:expr) => {{
                    let slot = 4 * k + $j;
                    if slot < 13 {
                        for v in y.iter_mut() {
                            *v = _mm512_aesenc_epi128(*v, rk[slot + 1]);
                        }
                    } else if slot == 13 {
                        for v in y.iter_mut() {
                            *v = _mm512_aesenclast_epi128(*v, rk[14]);
                        }
                    }
                }};
            }
            byte!(0);
            byte!(1);
            round!(0);
            byte!(2);
            byte!(3);
            round!(1);
            byte!(4);
            byte!(5);
            round!(2);
            byte!(6);
            byte!(7);
            round!(3);
        }
        for (w, out) in [&mut *out0, &mut *out1].into_iter().enumerate() {
            let o: &mut [u64; 8] = (&mut out[c0..c0 + 8]).try_into().expect("8 lanes");
            // SAFETY: 8 writable lanes.
            unsafe { _mm512_storeu_si512(o.as_mut_ptr().cast(), residues(acc[w])) };
        }
        words = transpose8(y);
    }
}
