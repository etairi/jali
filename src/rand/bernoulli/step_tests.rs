//! Two claims of the enclosure's proof that the sampler's outputs do not pin: steps 1 and 2,
//! $`X^-\le x2^{64}\le X^+`$, checked exactly with big integers on sampler inputs, and the
//! decision rule of [`decide`], which takes exactly the decisions the proof covers. With
//! $`X^-`$ computed with $`K^+`$, or with a reject threshold of $`h\ge2U`$, every other test
//! passes (checked by mutation), as no tested decision changes, but the proof would no longer
//! cover the result.
use super::{decide, exp_bounds, x_bounds};
use num_bigint::BigUint;

/// The operands $`(a,v)`$ of the trial for offset `u`, base sample `k` and sign `b` at width
/// exponent $`t\ge1`$, as the sampler forms them: at scale $`2^{t-1}`$.
fn operands(u: u128, k: i128, b: i128, t: u32) -> (u128, u128) {
    let k = if b == 1 { k + 1 } else { -k };
    let scale = 1i128 << (t - 1);
    (
        (k * scale - u as i128).unsigned_abs(),
        ((k - b) * scale).unsigned_abs(),
    )
}

/// Sampler inputs at width exponent $`t\ge1`$: every base sample (0 to 58, the largest of the
/// table of width 3.1) and sign, with every offset in $`[0,2^{t-1})`$ when $`t\le`$ `all`, and
/// otherwise with the offsets at the ends, the middle and `random` random ones.
fn inputs(t: u32, all: u32, random: usize, state: &mut u64) -> Vec<(u128, u128)> {
    let top = (1u128 << (t - 1)) - 1;
    let remainders: Vec<u128> = if t <= all {
        (0..=top).collect()
    } else {
        let mut next = || {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *state
        };
        let mut r = vec![0, top, top / 2 + 1];
        r.extend((0..random).map(|_| (u128::from(next()) << 64 | u128::from(next())) & top));
        r
    };
    let mut out = Vec::new();
    for k in 0..=58 {
        for b in 0..=1 {
            out.extend(remainders.iter().map(|u| operands(*u, k, b, t)));
        }
    }
    out
}

#[test]
fn x_bounds_enclose_x_exactly() {
    let mut state = 1;
    for t in 1..=crate::rand::MAX_LOG_SIGMA {
        for (a, v) in inputs(t, 11, 300, &mut state) {
            let (low, high) = x_bounds(a, v, t).expect("sampler inputs");
            // x 2^64 = 200 (a - v)(a + v) 2^64 / (961 4^t), compared cross-multiplied.
            let scaled = (BigUint::from(200u32) * (a - v) * (a + v)) << 64u32;
            let denominator = BigUint::from(961u32) << (2 * t);
            assert!(
                BigUint::from(low) * &denominator <= scaled,
                "X- at t {t}, a {a}, v {v}"
            );
            assert!(
                scaled <= BigUint::from(high) * &denominator,
                "X+ at t {t}, a {a}, v {v}"
            );
        }
    }
}

/// Accept exactly when $`h+2\le2L`$ and reject exactly when $`h\ge2U+1`$, at and around both
/// thresholds and at the ends of the range: outside these the proof covers no decision, and
/// inside them a missed decision runs the exact test more often than for the documented
/// $`2(U-L)+2`$ top words.
#[test]
fn decide_takes_exactly_the_decisions_the_proof_covers() {
    let mut state = 2;
    for t in 1..=crate::rand::MAX_LOG_SIGMA {
        for (a, v) in inputs(t, 7, 40, &mut state) {
            let [lower, upper] = exp_bounds(a, v, t).expect("sampler inputs");
            let mut words = vec![0, 1, 2, u128::from(u64::MAX)];
            for threshold in [2 * lower, 2 * upper] {
                words.extend((0..4).flat_map(|d| [threshold.saturating_sub(d), threshold + d]));
            }
            for h in words.into_iter().filter(|h| *h <= u128::from(u64::MAX)) {
                let covered = if h + 2 <= 2 * lower {
                    Some(true)
                } else if h > 2 * upper {
                    Some(false)
                } else {
                    None
                };
                assert_eq!(
                    decide(a, v, t, h as u64),
                    covered,
                    "t {t}, a {a}, v {v}, h {h}"
                );
            }
        }
    }
}

/// The constants of the constant-time enclosure and its 128-bit product, against big
/// integers.
#[test]
fn the_constant_time_constants_and_products_are_exact() {
    use super::{K128_HIGH, K128_LOW, RECIPROCALS, mul_wide};
    let two128 = BigUint::from(1u8) << 128;
    assert_eq!(
        BigUint::from(K128_LOW),
        (BigUint::from(200u8) << 128) / 961u32
    );
    assert_eq!(K128_HIGH, K128_LOW + 1);
    // 961 does not divide 200 2^128, so K128_LOW < 200 2^128 / 961 < K128_HIGH.
    assert_ne!((BigUint::from(200u8) << 128) % 961u32, BigUint::from(0u8));
    for (k, r) in RECIPROCALS.iter().enumerate().skip(2) {
        assert_eq!(BigUint::from(*r), &two128 / (k * (k - 1)), "k {k}");
    }
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let edges = [
        0,
        1,
        u128::from(u64::MAX),
        1 << 64,
        u128::MAX,
        u128::MAX - 1,
        1 << 127,
    ];
    let mut cases: Vec<(u128, u128)> = Vec::new();
    for x in edges {
        for y in edges {
            cases.push((x, y));
        }
    }
    for _ in 0..10_000 {
        let x = u128::from(next()) << 64 | u128::from(next());
        let y = u128::from(next()) << 64 | u128::from(next());
        cases.push((x, y >> (next() % 128)));
    }
    for (x, y) in cases {
        let (low, high) = mul_wide(x, y);
        let product = BigUint::from(x) * BigUint::from(y);
        assert_eq!(
            BigUint::from(low) + (BigUint::from(high) << 128),
            product,
            "{x} {y}"
        );
    }
}
