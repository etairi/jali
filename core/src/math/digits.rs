//! Balanced digits, the decomposition of LaBRADOR (BS23 §5.2 to §5.4) and of RoKoko's
//! commitments: $`x=\sum_{k<t}x_kb^k`$ over the integers, with every lower digit
//! $`x_k\in[-\lfloor b/2\rfloor,\lceil b/2\rceil-1]`$ for $`k<t-1`$ and the top digit
//! $`x_{t-1}`$ the rest. The digits are unique. The number of digits $`t`$ is a public
//! parameter, so the top digit leaves the balanced range when $`x`$ is too large for $`t`$
//! balanced digits: the identity stays exact without a further digit, and the proofs bound the
//! top digit through the norm of the whole vector, not through its range.
//!
//! Two routines give these digits: [`balanced`] for any base, one value at a time by centred
//! remainders, and [`Pow2`] for a base $`2^b`$, through an offset that makes every digit a field
//! of bits of one integer, the form that vectorizes over many values. The tests check that they
//! agree wherever both apply.

/// The balanced digits of `x` in base `b` (at least 2), `out.len()` of them (at least one).
#[inline]
pub fn balanced(mut x: i64, b: u64, out: &mut [i64]) {
    debug_assert!(b >= 2 && !out.is_empty());
    let b = b as i64;
    let half = (b + 1) / 2;
    let last = out.len() - 1;
    for digit in &mut out[..last] {
        let mut r = x.rem_euclid(b);
        if r >= half {
            r -= b;
        }
        *digit = r;
        x = (x - r) / b;
    }
    out[last] = x;
}

/// Balanced digits in base $`2^b`$, `count` of them, for $`b\cdot\mathit{count}\le62`$. The
/// offset $`K=2^{b-1}\sum_{i<\mathit{count}}2^{bi}`$ makes lower digit $`i`$ of $`c`$ the field
/// of bits $`[bi,bi+b)`$ of $`c+K`$ less $`2^{b-1}`$, and the top digit $`c+K`$ shifted down by
/// $`b(\mathit{count}-1)`$ bits less $`2^{b-1}`$. For $`|c|<2^{62}`$ the sum fits 64 bits, and
/// the digits are those of [`balanced`] in base $`2^b`$. A caller that decomposes many values
/// shifts each once ([`Pow2::shift`]) and reads its digits plane by plane ([`Pow2::lower`],
/// [`Pow2::top`]), in loops that the compiler vectorizes.
#[derive(Clone, Copy, Debug)]
pub struct Pow2 {
    b: u32,
    count: usize,
    offset: i64,
}

impl Pow2 {
    /// The digits of base $`2^b`$, `count` of them.
    #[inline]
    pub fn new(b: u32, count: usize) -> Self {
        debug_assert!(b >= 1 && count >= 1 && b as usize * count <= 62);
        let half = 1i64 << (b - 1);
        let offset = (0..count).map(|i| half << (b as usize * i)).sum();
        Self { b, count, offset }
    }

    /// `c` plus the offset, whose bits [`Pow2::lower`] and [`Pow2::top`] read.
    #[inline(always)]
    pub fn shift(&self, c: i64) -> i64 {
        c.wrapping_add(self.offset)
    }

    /// Lower digit `i` (below `count - 1`) of the value whose [`Pow2::shift`] is `s`.
    #[inline(always)]
    pub fn lower(&self, s: i64, i: usize) -> i64 {
        ((s >> (self.b as usize * i)) & ((1i64 << self.b) - 1)) - (1i64 << (self.b - 1))
    }

    /// The top digit, `i` being `count - 1`, of the value whose [`Pow2::shift`] is `s`. It takes
    /// the index, as [`Pow2::lower`] does, so that a loop over the planes compiles to the same
    /// code for both.
    #[inline(always)]
    pub fn top(&self, s: i64, i: usize) -> i64 {
        debug_assert_eq!(i, self.count - 1);
        (s >> (self.b as usize * i)) - (1i64 << (self.b - 1))
    }

    /// The digits of `c` into `out[..count]`.
    #[inline]
    pub fn digits(&self, c: i64, out: &mut [i64]) {
        let s = self.shift(c);
        for (i, d) in out.iter_mut().enumerate().take(self.count - 1) {
            *d = self.lower(s, i);
        }
        out[self.count - 1] = self.top(s, self.count - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64, for test data.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// A value of up to `bits` bits in magnitude, of either sign.
        fn signed(&mut self, bits: u32) -> i64 {
            let v = (self.next() >> (64 - bits)) as i64;
            if self.next() & 1 == 0 { v } else { -v }
        }
    }

    fn recompose(d: &[i64], b: u64) -> i128 {
        d.iter()
            .rev()
            .fold(0i128, |acc, &x| acc * i128::from(b) + i128::from(x))
    }

    #[test]
    fn digits_recompose_and_the_lower_ones_are_balanced() {
        let mut rng = Rng(5);
        for b in [2u64, 3, 5, 7, 16, 255, 257, 1 << 12, (1 << 31) - 1, 1 << 31] {
            for t in 1..6 {
                for _ in 0..2000 {
                    let x = rng.signed(40);
                    let mut out = vec![0i64; t];
                    balanced(x, b, &mut out);
                    assert_eq!(recompose(&out, b), i128::from(x), "b={b} t={t} x={x}");
                    for &d in &out[..t - 1] {
                        assert!(
                            d >= -((b / 2) as i64) && d < b.div_ceil(2) as i64,
                            "b={b} t={t} x={x} d={d}"
                        );
                    }
                }
            }
        }
    }

    /// The top digit takes what $`t`$ balanced digits cannot hold, in base 5 with two digits:
    /// $`37=2+5\cdot7`$, a top digit outside $`[-2,2]`$.
    #[test]
    fn the_top_digit_takes_the_rest() {
        let mut out = [0i64; 2];
        balanced(37, 5, &mut out);
        assert_eq!(out, [2, 7]);
        Pow2::new(2, 2).digits(37, &mut out);
        assert_eq!(out, [1, 9]);
        assert_eq!(1 + 4 * 9, 37);
    }

    /// For every base $`2^b`$ and number of digits with $`b\cdot t\le62`$, on values up to
    /// $`2^{61}`$ in magnitude (their top digits often out of range) and at the edges, the
    /// offset form gives the digits of the centred remainders, and zero has zero digits.
    #[test]
    fn the_offset_form_agrees_with_centred_remainders() {
        let mut rng = Rng(6);
        let mut checked = 0u64;
        for b in 1u32..=31 {
            for t in 1..=(62 / b as usize) {
                let p = Pow2::new(b, t);
                let window = b as usize * t;
                let edges = [
                    0i64,
                    1,
                    -1,
                    (1i64 << (b - 1)) - 1,
                    -(1i64 << (b - 1)),
                    (1i64 << (window.min(61) - 1)) - 1,
                    -(1i64 << (window.min(61) - 1)),
                    (1i64 << 61) - 1,
                    -(1i64 << 61) + 1,
                ];
                let mut a = [0i64; 62];
                let mut c = [0i64; 62];
                for n in 0..500 {
                    let x = if n < edges.len() {
                        edges[n]
                    } else {
                        let bits = 1 + (rng.next() % 61) as u32;
                        rng.signed(bits)
                    };
                    p.digits(x, &mut a);
                    balanced(x, 1 << b, &mut c[..t]);
                    assert_eq!(a[..t], c[..t], "b={b} t={t} x={x}");
                    if x == 0 {
                        assert!(a[..t].iter().all(|&d| d == 0));
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 100_000);
    }
}
