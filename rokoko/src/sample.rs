//! Pseudorandom public data: uniform residues and ring elements, projection matrices and folding
//! challenges, each from an AES-256-CTR keystream ([`PublicAes`]) under a 32-byte seed and a
//! domain $`(\mathit{purpose},\mathit{index})`$. The seeds are the public-parameter seed or
//! squeezes of the transcript, so every value is a function of public data.
use super::ring::{D, Q, lift};
use crate::{
    Error,
    rand::{ByteStream, PublicAes, PublicStream, domain},
};
use std::sync::OnceLock;

/// Purposes of the streams, the high words of their domains.
pub(crate) mod purpose {
    /// A layer of the commitment keys, index $`\mathit{row}\cdot2^{16}+\mathit{layer}`$.
    pub(crate) const KEY_LAYER: u32 = 0x4b45_5953; // "KEYS"
    /// The projection matrix of a round, two bit planes.
    pub(crate) const PROJECTION: u32 = 0x4a4d_4154; // "JMAT"
    /// The batching coefficients $`\gamma`$ and the map $`\Phi`$ of a round's sumcheck.
    pub(crate) const BATCHING: u32 = 0x4741_4d41; // "GAMA"
    /// The folding challenges of a round.
    pub(crate) const FOLDING: u32 = 0x464f_4c44; // "FOLD"
}

/// Uniform residues modulo $`q`$ from a keystream: little-endian 7-byte words, their low 50
/// bits, the words at or above $`q`$ skipped (probability $`2687/2^{50}`$).
pub(crate) struct Uniform<'a> {
    stream: PublicStream<'a>,
    buf: Vec<u8>,
    pos: usize,
}

const WORD: usize = 7;
const UNIFORM_BUFFER: usize = WORD * 1024;

impl<'a> Uniform<'a> {
    pub(crate) fn new(aes: &'a PublicAes, purpose: u32, index: u32) -> Self {
        Self {
            stream: aes.stream(domain(purpose, index)),
            buf: vec![0; UNIFORM_BUFFER],
            pos: UNIFORM_BUFFER,
        }
    }

    /// The next residue.
    pub(crate) fn next(&mut self) -> Result<u64, Error> {
        loop {
            if self.pos == self.buf.len() {
                self.stream.fill(&mut self.buf)?;
                self.pos = 0;
            }
            let mut le = [0u8; 8];
            le[..WORD].copy_from_slice(&self.buf[self.pos..self.pos + WORD]);
            self.pos += WORD;
            let v = u64::from_le_bytes(le) & ((1 << 50) - 1);
            if v < Q {
                return Ok(v);
            }
        }
    }

    /// Fill `out` with the next residues.
    pub(crate) fn fill(&mut self, out: &mut [u64]) -> Result<(), Error> {
        for x in out.iter_mut() {
            *x = self.next()?;
        }
        Ok(())
    }
}

/// A matrix with entries in $`\{-1,0,1\}`$, $`P(0)=\frac12`$, $`P(\pm1)=\frac14`$: entry
/// $`(k,i)`$ is $`a_{k,i}-b_{k,i}`$ for independent uniform bits. Column $`i`$ is 64 keystream
/// bytes: byte $`g<32`$ holds $`a_{8g+t,i}`$ in bit $`t`$, byte $`32+g`$ holds $`b_{8g+t,i}`$.
/// A verifier combines rows by tables over the bytes ([`super::project::combine2`]); a prover
/// transposes them into bit planes by rows ([`TernaryMatrix::planes`]).
#[derive(Clone, Debug)]
pub(crate) struct TernaryMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// The stream's key and domain, for the kernels that generate the columns themselves.
    seed: [u8; 32],
    domain: u64,
    /// The bytes, drawn when first read.
    bytes: std::sync::OnceLock<Vec<u8>>,
}

/// Rows of the matrices: 256, 32 bytes of each bit matrix per column.
pub(crate) const MATRIX_ROWS: usize = 256;
const GROUPS: usize = MATRIX_ROWS / 8;

impl TernaryMatrix {
    /// The matrix of 256 rows and `cols` columns (a multiple of 64) from the stream of `seed`
    /// under the projection purpose and `index`.
    pub(crate) fn sample(
        seed: &[u8; 32],
        index: u32,
        rows: usize,
        cols: usize,
    ) -> Result<Self, Error> {
        if cols % 64 != 0 || rows != MATRIX_ROWS {
            return Err(Error::Parameter("projection matrix shape"));
        }
        Ok(Self {
            rows,
            cols,
            seed: *seed,
            domain: domain(purpose::PROJECTION, index),
            bytes: std::sync::OnceLock::new(),
        })
    }

    /// The bytes by columns, drawn from the stream on the first call.
    pub(crate) fn bytes(&self) -> &[u8] {
        self.bytes.get_or_init(|| {
            let aes = PublicAes::new(&self.seed);
            let mut bytes = vec![0u8; 2 * GROUPS * self.cols];
            aes.stream(self.domain)
                .fill(&mut bytes)
                .expect("a public stream does not fail");
            bytes
        })
    }

    /// The bytes if they have been drawn.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn drawn(&self) -> Option<&[u8]> {
        self.bytes.get().map(|b| &b[..])
    }

    /// The key and domain of the stream.
    #[cfg_attr(not(all(feature = "simd", target_arch = "x86_64")), allow(dead_code))]
    pub(crate) fn stream(&self) -> (&[u8; 32], u64) {
        (&self.seed, self.domain)
    }

    #[cfg(test)]
    /// Entry $`(k,i)`$.
    pub(crate) fn get(&self, k: usize, i: usize) -> i8 {
        let col = &self.bytes()[i * 2 * GROUPS..(i + 1) * 2 * GROUPS];
        let a = (col[k / 8] >> (k % 8)) & 1;
        let b = (col[GROUPS + k / 8] >> (k % 8)) & 1;
        a as i8 - b as i8
    }

    /// The bit planes by rows: bit $`i`$ of word `k * cols / 64 + i / 64` of the first vector is
    /// set where entry $`(k,i)`$ is $`+1`$, of the second where it is $`-1`$.
    pub(crate) fn planes(&self) -> (Vec<u64>, Vec<u64>) {
        let words = self.cols / 64;
        let mut pos = vec![0u64; self.rows * words];
        let mut neg = vec![0u64; self.rows * words];
        let stride = 2 * GROUPS;
        let bytes = self.bytes();
        for word in 0..words {
            for g in 0..GROUPS {
                // Bit t of the bytes g (a) and 32 + g (b) of the 64 columns of this word.
                let mut a = [0u64; 8];
                let mut b = [0u64; 8];
                for chunk in 0..8 {
                    let (mut xa, mut xb) = (0u64, 0u64);
                    for k in 0..8 {
                        let col = (word * 64 + chunk * 8 + k) * stride;
                        xa |= u64::from(bytes[col + g]) << (8 * k);
                        xb |= u64::from(bytes[col + GROUPS + g]) << (8 * k);
                    }
                    for t in 0..8 {
                        a[t] |= gather_bits(xa >> t) << (8 * chunk);
                        b[t] |= gather_bits(xb >> t) << (8 * chunk);
                    }
                }
                for t in 0..8 {
                    let k = 8 * g + t;
                    pos[k * words + word] = a[t] & !b[t];
                    neg[k * words + word] = !a[t] & b[t];
                }
            }
        }
        (pos, neg)
    }
}

/// The low bits of the 8 bytes of `x`, as 8 bits (byte `k` to bit `k`).
#[inline(always)]
fn gather_bits(x: u64) -> u64 {
    let x = x & 0x0101_0101_0101_0101;
    (x.wrapping_mul(0x0102_0408_1020_4080) >> 56) & 0xff
}

/// The weight of a folding challenge: exactly 22 coefficients are $`\pm1`$.
pub(crate) const CHALLENGE_WEIGHT: usize = 22;
/// The bound on the operator norm of a folding challenge.
pub(crate) const OP_NORM_BOUND: f64 = 9.8;
/// The most attempts for one challenge (each succeeds with probability about 0.46).
const MAX_ATTEMPTS: usize = 1 << 12;

/// $`(\cos,\sin)(\pi m/128)`$ for $`m<256`$, from exactly rounded operations only (square roots,
/// products, quotients and sums in a fixed order), so the same on every IEEE-754 platform.
fn trig() -> &'static [(f64, f64); 256] {
    static T: OnceLock<[(f64, f64); 256]> = OnceLock::new();
    T.get_or_init(|| {
        // Rotations by π 2^k / 128 for k = 0..8, by halving π/2.
        let mut rot = [(0f64, 0f64); 8];
        rot[7] = (-1.0, 0.0);
        rot[6] = (0.0, 1.0);
        let (mut c, mut s) = (0.0f64, 1.0f64);
        for k in (0..6).rev() {
            let c2 = ((1.0 + c) / 2.0).sqrt();
            let s2 = s / (2.0 * c2);
            c = c2;
            s = s2;
            rot[k] = (c, s);
        }
        let mut t = [(0f64, 0f64); 256];
        for (m, e) in t.iter_mut().enumerate() {
            let (mut re, mut im) = (1.0f64, 0.0f64);
            for (k, r) in rot.iter().enumerate().rev() {
                if (m >> k) & 1 == 1 {
                    let nre = re * r.0 - im * r.1;
                    let nim = re * r.1 + im * r.0;
                    re = nre;
                    im = nim;
                }
            }
            *e = (re, im);
        }
        t
    })
}

/// For each position $`p<128`$, $`\cos`$ and $`\sin`$ of $`\pi(2j+1)p/128`$ for $`j<64`$: the
/// entries of [`trig`] that the operator norm reads, contiguous by position.
/// The cosines and sines of the slots by position.
type Trig = (Vec<[f64; 64]>, Vec<[f64; 64]>);

fn by_position() -> &'static Trig {
    static T: OnceLock<Trig> = OnceLock::new();
    T.get_or_init(|| {
        let t = trig();
        let mut cos = vec![[0f64; 64]; 128];
        let mut sin = vec![[0f64; 64]; 128];
        for p in 0..128 {
            for j in 0..64 {
                let (c, s) = t[((2 * j + 1) * p) % 256];
                cos[p][j] = c;
                sin[p][j] = s;
            }
        }
        (cos, sin)
    })
}

/// $`\max_j|c(\omega^{2j+1})|^2`$ over $`j<64`$ for $`\omega=e^{i\pi/128}`$: the squared
/// operator norm of multiplication by $`c=\sum_is_iX^{p_i}`$ (the negacyclic matrix of
/// $`c`$ is normal with these eigenvalues and their conjugates). Each sum adds the terms in
/// their order, so every platform rounds alike.
pub(crate) fn op_norm_sq(positions: &[u8], signs: &[i8]) -> f64 {
    // The lanes are the slots: wider vectors change no sum's order, so no rounding.
    crate::vectorize::vectorize_wide(OpNorm { positions, signs })
}

struct OpNorm<'a> {
    positions: &'a [u8],
    signs: &'a [i8],
}

impl crate::vectorize::Vectorize for OpNorm<'_> {
    type Output = f64;

    #[inline(always)]
    fn run(self) -> f64 {
        let OpNorm { positions, signs } = self;
        let (cos, sin) = by_position();
        let mut re = [0f64; 64];
        let mut im = [0f64; 64];
        for (&p, &s) in positions.iter().zip(signs) {
            let (c, sn) = (&cos[p as usize], &sin[p as usize]);
            if s > 0 {
                for j in 0..64 {
                    re[j] += c[j];
                    im[j] += sn[j];
                }
            } else {
                for j in 0..64 {
                    re[j] -= c[j];
                    im[j] -= sn[j];
                }
            }
        }
        let mut max = 0f64;
        for j in 0..64 {
            let v = re[j] * re[j] + im[j] * im[j];
            if v > max {
                max = v;
            }
        }
        max
    }
}

/// A stream of bytes for the challenges of one round.
pub(crate) struct ChallengeBytes<'a> {
    stream: PublicStream<'a>,
    buf: [u8; 256],
    pos: usize,
}

impl<'a> ChallengeBytes<'a> {
    pub(crate) fn new(aes: &'a PublicAes, index: u32) -> Self {
        Self {
            stream: aes.stream(domain(purpose::FOLDING, index)),
            buf: [0; 256],
            pos: 256,
        }
    }

    fn byte(&mut self) -> Result<u8, Error> {
        if self.pos == self.buf.len() {
            self.stream.fill(&mut self.buf)?;
            self.pos = 0;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }
}

/// A folding challenge: 22 distinct positions by the first 22 steps of a Fisher–Yates shuffle
/// of $`0..128`$ (each step reads bytes until one is below the largest multiple of the range),
/// 22 signs from the bits of 3 more bytes, least significant first ($`1\mapsto+1`$), repeated
/// until the operator norm is at most 9.8. Returns the coefficients (residues).
pub(crate) fn folding_challenge(bytes: &mut ChallengeBytes<'_>) -> Result<[u64; D], Error> {
    let bound = OP_NORM_BOUND * OP_NORM_BOUND;
    for _ in 0..MAX_ATTEMPTS {
        let mut perm = [0u8; D];
        for (i, p) in perm.iter_mut().enumerate() {
            *p = i as u8;
        }
        for i in 0..CHALLENGE_WEIGHT {
            let range = (D - i) as u32;
            let cutoff = 256 - (256 % range);
            let b = loop {
                let b = bytes.byte()? as u32;
                if b < cutoff {
                    break b;
                }
            };
            perm.swap(i, i + (b % range) as usize);
        }
        let mut signs = [0i8; CHALLENGE_WEIGHT];
        let mut sb = [0u8; 3];
        for x in sb.iter_mut() {
            *x = bytes.byte()?;
        }
        for (i, s) in signs.iter_mut().enumerate() {
            *s = if (sb[i / 8] >> (i % 8)) & 1 == 1 {
                1
            } else {
                -1
            };
        }
        let positions = &perm[..CHALLENGE_WEIGHT];
        if op_norm_sq(positions, &signs) <= bound {
            let mut c = [0u64; D];
            for (&p, &s) in positions.iter().zip(&signs) {
                c[p as usize] = lift(i64::from(s));
            }
            return Ok(c);
        }
    }
    Err(Error::Randomness)
}

#[cfg(test)]
mod tests {
    use super::super::ring::center;
    use super::*;

    #[test]
    fn trig_table_is_accurate() {
        for (m, &(c, s)) in trig().iter().enumerate() {
            let a = std::f64::consts::PI * m as f64 / 128.0;
            assert!(
                (c - a.cos()).abs() < 1e-14 && (s - a.sin()).abs() < 1e-14,
                "m={m}"
            );
        }
    }

    #[test]
    fn operator_norm_matches_a_dense_evaluation() {
        let aes = PublicAes::new(&[7u8; 32]);
        let mut bytes = ChallengeBytes::new(&aes, 0);
        for _ in 0..50 {
            let c = folding_challenge(&mut bytes).unwrap();
            let nz: Vec<(usize, i64)> = (0..D)
                .filter(|&i| c[i] != 0)
                .map(|i| (i, center(c[i])))
                .collect();
            assert_eq!(nz.len(), CHALLENGE_WEIGHT);
            // Direct evaluation at all 128 odd powers of e^{iπ/128}, by libm.
            let mut max = 0f64;
            for j in 0..128 {
                let (mut re, mut im) = (0f64, 0f64);
                for &(p, s) in &nz {
                    let a = std::f64::consts::PI * ((2 * j + 1) * p) as f64 / 128.0;
                    re += s as f64 * a.cos();
                    im += s as f64 * a.sin();
                }
                max = max.max(re * re + im * im);
            }
            assert!(max <= OP_NORM_BOUND * OP_NORM_BOUND + 1e-9);
            let (p, s): (Vec<u8>, Vec<i8>) = nz.iter().map(|&(p, s)| (p as u8, s as i8)).unzip();
            assert!((op_norm_sq(&p, &s) - max).abs() < 1e-9);
        }
    }

    #[test]
    fn planes_match_the_entries() {
        let m = TernaryMatrix::sample(&[8u8; 32], 2, 256, 192).unwrap();
        let (pos, neg) = m.planes();
        let words = 3;
        for k in 0..256 {
            for i in 0..192 {
                let bit = 1u64 << (i % 64);
                let p = pos[k * words + i / 64] & bit != 0;
                let n = neg[k * words + i / 64] & bit != 0;
                let want = m.get(k, i);
                assert_eq!((p, n), (want == 1, want == -1), "k={k} i={i}");
            }
        }
    }

    #[test]
    fn ternary_matrix_frequencies() {
        let m = TernaryMatrix::sample(&[3u8; 32], 1, 256, 1024).unwrap();
        let (mut zero, mut plus, mut minus) = (0, 0, 0);
        for k in 0..64 {
            for i in 0..1024 {
                match m.get(k, i) {
                    0 => zero += 1,
                    1 => plus += 1,
                    _ => minus += 1,
                }
            }
        }
        let n = 64.0 * 1024.0;
        assert!((zero as f64 / n - 0.5).abs() < 0.01);
        assert!((plus as f64 / n - 0.25).abs() < 0.01);
        assert!((minus as f64 / n - 0.25).abs() < 0.01);
    }

    #[test]
    fn uniform_residues() {
        let aes = PublicAes::new(&[9u8; 32]);
        let mut u = Uniform::new(&aes, 1, 2);
        let mut v = vec![0u64; 10_000];
        u.fill(&mut v).unwrap();
        assert!(v.iter().all(|&x| x < Q));
        let mean = v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64;
        assert!((mean / Q as f64 - 0.5).abs() < 0.02);
    }
}
