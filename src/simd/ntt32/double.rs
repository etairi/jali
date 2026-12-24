//! The constants of [`super::Lanes`] for coefficients of two words, modulo
//! $`2^{63}\le q<2^{126}`$, and the bounds that its kernels share.
//!
//! Values are split into $`n`$ digits of 32 bits, three for $`q<2^{94}`$ and four from there on.
//! The digits $`c_i`$ of a coefficient are unsigned, the last one below $`2^{30}`$. Those of a
//! centred constant $`W`$, $`|W|\le2^{32n-3}`$, are $`-2^{31}\le w_i<2^{31}`$ with
//! $`W=\sum_iw_i2^{32i}`$ ([`digits`]).
//!
//! The CRT of the module above, on lanes $`|y_j|\le0.501p_j`$ of up to ten primes. Their sum may
//! exceed a lane, so $`a`$ comes from halves: $`\frac6{2^{31}}\sum_j\lfloor y_j/2\rfloor`$ is
//! within $`2\cdot10^{-3}`$ of $`\sum_jy_j/p_j`$. The columns $`\sum_{j\le k}y_jw_{ji}`$ of the
//! digits $`w_{ji}`$ of $`W_j`$ and the sum of the $`y_jF_j`$ are at most
//! $`5.02\cdot2^{31}p<2^{63}`$ in magnitude. A column moves all but its low 32 bits to the next one,
//! so that $`-c`$ times a digit of $`q`$ fits beside the rest, and then again, which leaves
//! $`S-cq`$ modulo $`2^{128}`$ in two words.
use crate::math::{U256, int, mod128::Mod128};
use crypto_bigint::NonZero;

/// The constants of one modulus over some primes.
#[derive(Debug)]
pub(super) struct Double {
    pub(super) q: u128,
    /// The digits of $`q`$.
    pub(super) q_digits: [i32; 4],
    /// The digits of $`W_j`$ for each prime, then for $`j=k`$.
    pub(super) words: Vec<[i32; 4]>,
    /// $`F_j`$ for the same $`j`$.
    pub(super) ratios: Vec<i32>,
}

/// The digits of $`x`$ between $`-2^{31}`$ and $`2^{31}`$, for $`|x|<2^{127}`$.
fn digits(x: i128) -> [i32; 4] {
    let mut rest = x;
    core::array::from_fn(|_| {
        let digit = rest as i32;
        rest = (rest - i128::from(digit)) >> 32;
        digit
    })
}

impl Double {
    pub(super) fn new(modulus: &Mod128, primes: &[(u32, u32)]) -> Self {
        let q = modulus.modulus();
        let product = |skip: Option<u32>| {
            let factors = primes.iter().map(|(p, _)| *p).filter(|p| Some(*p) != skip);
            factors.fold(1, |acc, p| modulus.mul(acc, p.into()))
        };
        // The centred W and F, the nearest integer to W 2^32 / q, from the residue of W. The upper
        // end 2^31 of F, for W next to q/2, takes W - q instead, which gives -2^31.
        let term = |w: u128| {
            let (magnitude, negative) = if w > q / 2 { (q - w, true) } else { (w, false) };
            let twice = NonZero::new(U256::from_u128(2 * q)).expect("nonzero");
            let ratio = U256::from_u128(magnitude)
                .shl_vartime(33)
                .wrapping_add(&U256::from_u128(q))
                .div_rem_vartime(&twice)
                .0;
            let ratio = int::low_u64(&ratio) as i64;
            let (w, ratio) = match (negative, ratio) {
                (true, _) => (-(magnitude as i128), -ratio),
                (false, 0x8000_0000) => (magnitude as i128 - q as i128, -ratio),
                (false, _) => (magnitude as i128, ratio),
            };
            (digits(w), i32::try_from(ratio).expect("within a lane"))
        };
        let residues = primes.iter().map(|(p, _)| product(Some(*p)));
        let (words, ratios) = residues.chain([(q - product(None)) % q]).map(term).unzip();
        Self {
            q,
            q_digits: digits(q as i128),
            words,
            ratios,
        }
    }

    /// Whether values take three digits.
    pub(super) fn three_digits(&self) -> bool {
        self.q < 1 << 94
    }
}
