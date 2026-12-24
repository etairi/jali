//! The weighted sums of the projection's columns.
//!
//! The aggregated projection constraints (BS23 Fig. 2, $`\varphi''`$) need, for every column
//! $`\pi\in\{-1,0,1\}^{256}`$ of the projection, the residues
//! $`\sum_j\omega^{(k)}_j\pi_j\bmod q`$ for all $`k<\lambda`$. [`ProjectionTable`] gives the λ
//! residues of a column together, by 64 lookups and additions:
//!
//! - The entries are read in 64 groups of four, those of one byte of the column. A group has 81
//!   sign patterns ([`PATTERN`]), and for each of them the table holds the λ weighted sums of its
//!   four entries as residues in $`[0,q)`$.
//! - The λ residues $`v_k`$ are packed into the integer $`\sum_kv_k2^{wk}`$, with
//!   $`w=\lceil\log_2q\rceil+6`$ bits each. 64 residues sum to at most $`64(q-1)<2^w`$, so the
//!   integers add up without a sum reaching the bits of the next.
//! - Those integers have at most 204 bits for every supported modulus, and are stored as eight
//!   limbs of 26 bits in 32-bit lanes. 64 limbs sum to less than $`64\cdot2^{26}=2^{32}`$, so
//!   the lanes add up without carries, which are propagated once for each column.
//!
//! An entry has 256 bits, whatever the modulus: one addition with AVX2 and two with NEON or
//! SSE2. The projection and the weights are public, and so are the addresses.
use super::super::{params, ring::Rq};
#[cfg(doc)]
use crate::math::ternary::PATTERN;

/// The largest λ: $`\lceil128/\lfloor\log_2q\rfloor\rceil`$ for the moduli above $`2^{16}`$
/// (`ring::MIN_MODULUS`).
pub(super) const MAX_LAMBDA: usize = 8;

/// The bits of a limb.
const LIMB: u32 = 26;

/// The width $`w`$ of a packed residue.
const fn width(q: u64) -> u32 {
    64 - (q - 1).leading_zeros() + 6
}

/// The packed residues of every supported modulus fit eight limbs.
const _: () = {
    let mut log = 16;
    while log < super::super::ring::MAX_MODULUS_BITS {
        let largest = (1u64 << (log + 1)) - 1;
        assert!(params::lambda(largest) <= MAX_LAMBDA);
        assert!(params::lambda(largest) as u32 * width(largest) <= 8 * LIMB);
        log += 1;
    }
};

/// λ packed residues.
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Packed([u32; 8]);

impl Packed {
    /// The residues `values` with `width` bits each.
    fn new(values: &[u64], width: u32) -> Self {
        let mut words = [0u64; 4];
        for (k, v) in values.iter().enumerate() {
            let at = k * width as usize;
            let v = u128::from(*v) << (at % 64);
            words[at / 64] |= v as u64;
            words[at / 64 + 1] |= (v >> 64) as u64;
        }
        Self(core::array::from_fn(|i| {
            let at = i * LIMB as usize;
            let word = |j: usize| u128::from(words.get(j).copied().unwrap_or(0));
            let bits = word(at / 64) | word(at / 64 + 1) << 64;
            (bits >> (at % 64)) as u32 & ((1 << LIMB) - 1)
        }))
    }
}

/// The table for one ring and λ vectors of 256 weights.
pub(super) struct ProjectionTable {
    lambda: usize,
    width: u32,
    /// The entry of pattern $`p`$ in group $`g`$ is `rows[p][g]`. There are 128 rows, so that
    /// an index of 7 bits needs no check, of which the 81 patterns are used.
    rows: Vec<[Packed; 64]>,
}

impl ProjectionTable {
    /// The table of the weights `omega`, λ vectors of 256 residues.
    pub(super) fn new(ring: &Rq, omega: &[Vec<u64>]) -> Self {
        assert!(omega.len() <= params::lambda(ring.modulus()));
        Self::packed(ring, omega, width(ring.modulus()))
    }

    /// [`ProjectionTable::new`] with `width` bits for each residue.
    fn packed(ring: &Rq, omega: &[Vec<u64>], width: u32) -> Self {
        let lambda = omega.len();
        let mut rows = vec![[Packed([0; 8]); 64]; 128];
        for g in 0..64 {
            let mut sums = [[0u64; MAX_LAMBDA]; 81];
            for (k, omega) in omega.iter().enumerate() {
                let weights = &omega[4 * g..4 * g + 4];
                // Pattern 0 has the entries -1. One more in digit e of a pattern is one more
                // in entry e, another weight.
                sums[0][k] = weights.iter().fold(0, |sum, w| ring.sub(sum, *w));
                let mut step = 1;
                for w in weights {
                    for p in step..3 * step {
                        sums[p][k] = ring.add(sums[p - step][k], *w);
                    }
                    step *= 3;
                }
            }
            for (row, sums) in rows.iter_mut().zip(&sums) {
                row[g] = Packed::new(&sums[..lambda], width);
            }
        }
        Self {
            lambda,
            width,
            rows,
        }
    }

    /// λ.
    pub(super) fn lambda(&self) -> usize {
        self.lambda
    }

    /// For each of `columns` its λ residues.
    #[inline(always)]
    pub(super) fn sums<const N: usize>(
        &self,
        ring: &Rq,
        columns: &[[u8; 64]; N],
    ) -> [[u64; MAX_LAMBDA]; N] {
        let rows: &[[Packed; 64]; 128] = self.rows.first_chunk().expect("128 rows");
        let mut patterns = [[0u8; 64]; N];
        for (patterns, column) in patterns.iter_mut().zip(columns) {
            *patterns = sign_patterns(column);
        }
        let mut sums = [[0u32; 8]; N];
        for g in (0..64).step_by(8) {
            for (sums, patterns) in sums.iter_mut().zip(&patterns) {
                // Eight patterns by one load.
                let eight = patterns[g..].first_chunk().expect("eight patterns");
                let eight = u64::from_le_bytes(*eight);
                for i in 0..8 {
                    let entry = &rows[(eight >> (8 * i)) as usize & 127][g + i];
                    for (sum, limb) in sums.iter_mut().zip(&entry.0) {
                        *sum += *limb;
                    }
                }
            }
        }
        let mut out = [[0; MAX_LAMBDA]; N];
        for (out, sums) in out.iter_mut().zip(&sums) {
            self.residues(ring, sums, out);
        }
        out
    }

    /// The residues of the λ sums that `limbs` packs, each below $`2^w`$, into `out`.
    #[inline(always)]
    fn residues(&self, ring: &Rq, limbs: &[u32; 8], out: &mut [u64; MAX_LAMBDA]) {
        // Digits of 52 bits from pairs of limbs, whose carries move up, then words.
        let pair = |i: usize| u64::from(limbs[2 * i]) + (u64::from(limbs[2 * i + 1]) << LIMB);
        let mask = |bits: u32| u64::MAX >> (64 - bits);
        let a = pair(0);
        let b = pair(1) + (a >> 52);
        let c = pair(2) + (b >> 52);
        let d = pair(3) + (c >> 52);
        let words = [
            a & mask(52) | b << 52,
            (b & mask(52)) >> 12 | c << 40,
            (c & mask(52)) >> 24 | d << 28,
            d >> 36,
            0,
            0,
            0,
            0,
        ];
        // The 64 bits from position `at` < 256 on.
        let read = |at: u32| {
            let (word, shift) = ((at / 64) as usize & 3, at % 64);
            words[word] >> shift | words[word + 1] << 1 << (63 - shift)
        };
        for (k, out) in out.iter_mut().enumerate().take(self.lambda) {
            let at = k as u32 * self.width;
            *out = if self.width <= 64 {
                ring.reduce_word(read(at) & mask(self.width))
            } else {
                let high = read(at + 64) & mask(self.width - 64);
                ring.reduce_wide(u128::from(high) << 64 | u128::from(read(at)))
            };
        }
    }
}

/// The pattern ([`PATTERN`]) of each byte, by arithmetic on bytes that the compiler vectorizes.
#[inline(always)]
fn sign_patterns(column: &[u8; 64]) -> [u8; 64] {
    let mut patterns = [0; 64];
    for (pattern, b) in patterns.iter_mut().zip(column) {
        // The digits 1 + b_{2e} - b_{2e+1} in two bits each, those of two entries joined to
        // three times the second plus the first, below 9, and the two such numbers to one.
        let digits = (b & 0x55) + 0x55 - (b >> 1 & 0x55);
        let nines = (digits & 0x33) + 3 * (digits >> 2 & 0x33);
        *pattern = (nines & 15) + 9 * (nines >> 4);
    }
    patterns
}

#[cfg(test)]
mod tests;
