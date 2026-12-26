//! The constants of the 32-bit lanes, and the kernels at the limits that their bounds allow:
//! lanes as large as a transform can return, sums of [`Lanes::LIMIT`] products and integers next
//! to $`\frac{49}{100}P`$, against exact arithmetic. The products themselves are tested with the
//! rings (`math::rns` and `labrador::ring`).
use super::{Lanes, PRIMES};
use crate::math::{U256, int::is_prime, mod128::Mod128, ntt::pow_mod};
use crypto_bigint::{NonZero, U512, Word};

/// Odd moduli of one word, of 2, 17, 20, 32, 33, 40, 48, 53.3 and 61.1 bits and the largest below
/// $`2^{62}`$ and $`2^{63}`$, then of two words: the smallest, of 69.4, 83 bits, both sides of
/// $`2^{94}`$, where the digits become four, of 99 and 110 bits and the largest below $`2^{126}`$.
const MODULI: [u128; 19] = [
    3,
    65557,
    1048573,
    4294967197,
    4294967357,
    1099511627581,
    281474976710597,
    10916536653611741,
    2402958527344632421,
    4611686018427387733,
    (1 << 63) - 1,
    (1 << 63) + 1,
    800602353498606932557,
    (1 << 83) + 1,
    (1 << 94) - 1,
    (1 << 94) + 1,
    (1 << 99) + 2829,
    (1 << 110) - 21,
    (1 << 126) - 1,
];

#[test]
fn the_primes_are_the_largest_with_roots_of_order_2048() {
    let mut candidate = (1u64 << 31) / 3;
    candidate -= (candidate - 1) % 2048;
    for (p, root) in PRIMES {
        while !is_prime(candidate) {
            candidate -= 2048;
        }
        assert_eq!(u64::from(p), candidate);
        candidate -= 2048;
        // The order divides 2048 and not 1024.
        assert_eq!(pow_mod(root.into(), 1024, p.into()), u64::from(p) - 1);
        // The bounds of the kernels.
        assert!(3 * u64::from(p) < 1 << 31);
        assert!((1u64 << 31) - 3 * u64::from(p) < 3 * (1 << 31) / 10_000);
    }
}

/// The arithmetic for `q` and `d` over `k` primes, or a note that no kernel runs.
fn lanes(q: u128, d: usize, k: usize) -> Option<Lanes> {
    let lanes = match u64::try_from(q) {
        Ok(q) if q < 1 << 63 => Lanes::new(q, d, k),
        _ => Lanes::double(&Mod128::new(&U256::from_u128(q)).expect("two words"), d, k),
    };
    if lanes.is_none() {
        eprintln!("no kernel for 32-bit lanes here (or JALI_SCALAR set)");
    }
    lanes
}

/// The transform of canonical coefficients modulo `q`.
fn forward(t: &Lanes, q: u128, a: &[u128]) -> Vec<u64> {
    let mut out = vec![0; t.hat_len()];
    if q < 1 << 63 {
        let a: Vec<u64> = a.iter().map(|x| *x as u64).collect();
        t.forward(&a, &mut out);
    } else {
        t.forward_double(a, &mut out);
    }
    out
}

/// The coefficients of a sum, `d` of them.
fn finish(t: &Lanes, q: u128, d: usize, mut sums: Vec<u64>) -> Vec<u128> {
    if q < 1 << 63 {
        let mut out = vec![0; d];
        t.finish(&mut sums, &mut out);
        out.into_iter().map(u128::from).collect()
    } else {
        let mut out = vec![0; d];
        t.finish_double(&mut sums, &mut out);
        out
    }
}

/// $`P`$ for the first `k` primes.
fn product(k: usize) -> U512 {
    PRIMES[..k]
        .iter()
        .fold(U512::ONE, |acc, (p, _)| times(&acc, u128::from(*p)))
}

/// `x y`, without overflow for the products of these tests, below $`2^{480}`$.
fn times(x: &U512, y: u128) -> U512 {
    assert!(x.bit_width_vartime() + 128 - y.leading_zeros() <= 480);
    x.wrapping_mul(&U512::from_u128(y))
}

/// `x` modulo `q`.
fn modulo(x: &U512, q: u128) -> u128 {
    let r = x.rem_vartime(&NonZero::new(U512::from_u128(q)).unwrap());
    r.to_words()
        .iter()
        .rev()
        .fold(0u128, |acc, w| acc << Word::BITS | u128::from(*w))
}

/// `a b` modulo `q`.
fn mul_mod(a: u128, b: u128, q: u128) -> u128 {
    modulo(&times(&U512::from_u128(a), b), q)
}

/// The largest `n` below $`2^{62}`$ with `n one` at most `limit`.
fn largest(one: &U512, limit: &U512) -> u64 {
    (0..62).rev().fold(0, |n, bit| {
        let more = n | 1 << bit;
        if times(one, more.into()) <= *limit {
            more
        } else {
            n
        }
    })
}

/// `n` products of the transforms `a` and `b` as one sum, by doubling and adding, with every
/// partial sum at most [`Lanes::LIMIT`] products as the kernels count.
fn multiple(t: &Lanes, a: &[u64], b: &[u64], n: u64) -> Vec<u64> {
    let mut sum = vec![0; 2 * a.len()];
    let mut load = 0;
    for bit in (0..64 - n.leading_zeros()).rev() {
        if 2 * load + 1 > Lanes::LIMIT {
            t.reduce(&mut sum);
            load = Lanes::REDUCED;
        }
        for x in &mut sum {
            *x = x.wrapping_mul(2);
        }
        load *= 2;
        if n >> bit & 1 == 1 {
            t.mac(&mut sum, a, b);
            load += 1;
        }
    }
    assert!(load <= Lanes::LIMIT);
    sum
}

/// Coefficients next to $`\frac{49}{100}P`$ in magnitude and of both signs for every number of
/// primes, at the degree `d`.
fn check_limit(d: usize) {
    let mut near = [0; 11];
    for q in MODULI {
        let most = if q < 1 << 63 { 5 } else { 10 };
        for (k, near) in near.iter_mut().enumerate().take(most + 1).skip(2) {
            let Some(t) = lanes(q, d, k) else { return };
            // a = b = (h, ..., h) for h = (q-1)/2: coefficient i of ab is (2i + 2 - d) h^2, the
            // largest d h^2 at i = d - 1. With b negated the signs change.
            let h = q / 2;
            let one = times(&times(&U512::from_u128(h), h), 100 * d as u128);
            let limit = times(&product(k), 49);
            let n = largest(&one, &limit);
            if n == 0 {
                continue;
            }
            // Within a hundredth of the limit.
            *near += usize::from((100..1 << 61).contains(&n));
            let a = forward(&t, q, &vec![h; d]);
            for negative in [false, true] {
                let b = forward(&t, q, &vec![if negative { h + 1 } else { h }; d]);
                let out = finish(&t, q, d, multiple(&t, &a, &b, n));
                let unit = mul_mod(mul_mod(h, h, q), u128::from(n) % q, q);
                for (i, x) in out.iter().enumerate() {
                    let factor = 2 * i as i128 + 2 - d as i128;
                    let factor = if negative { -factor } else { factor };
                    let residue = factor.rem_euclid(q as i128) as u128;
                    assert_eq!(*x, mul_mod(unit, residue, q), "q {q} d {d} k {k} i {i}");
                }
            }
        }
    }
    assert!(near[2..].iter().all(|n| *n > 0), "{near:?}");
}

#[test]
fn integers_next_to_the_limit_of_the_crt_reconstruct_exactly() {
    for d in [64, 128, 256] {
        check_limit(d);
    }
}

#[test]
fn integers_next_to_the_limit_of_the_crt_reconstruct_exactly_at_the_largest_degrees() {
    for d in [512, 1024] {
        check_limit(d);
    }
}

#[test]
fn an_integer_beyond_half_the_product_of_the_primes_comes_back_less_the_product() {
    // The failure that the limit excludes: X just above 0.51 P returns as X - P. Over two
    // primes, with constant polynomials v and 1 added n times, X = n v.
    let q = 1048573;
    let Some(t) = lanes(q, 64, 2) else { return };
    let v = q / 2;
    let one = U512::from_u128(v);
    let n = largest(&times(&one, 100), &times(&product(2), 51));
    let constant = |x: u128| {
        let mut poly = vec![0; 64];
        poly[0] = x;
        forward(&t, q, &poly)
    };
    // n v <= 0.51 P < (n + 1) v, both far above P / 2 as v < 0.001 P.
    assert!(times(&one, n.into()) > product(2).shr_vartime(1));
    let out = finish(&t, q, 64, multiple(&t, &constant(v), &constant(1), n));
    let x = mul_mod(v, u128::from(n) % q, q);
    assert_eq!(out[0], (x + q - modulo(&product(2), q)) % q);
    assert_ne!(out[0], x);
    assert!(out[1..].iter().all(|x| *x == 0));
}

/// Sums of products of the transforms of constants, which hold them in every lane, over the
/// first `k` primes: residues of $`(p-1)/2`$ and $`-(p-1)/2`$ are the largest signed lanes, $`-1`$
/// the largest unsigned one.
fn check_sums(q: u128, d: usize, k: usize) {
    let Some(t) = lanes(q, d, k) else { return };
    let modulus = q as i128;
    let constant = |x: i128| {
        let mut poly = vec![0; d];
        poly[0] = x.rem_euclid(modulus) as u128;
        forward(&t, q, &poly)
    };
    let check = |sum: Vec<u64>, want: i128| {
        let out = finish(&t, q, d, sum);
        assert_eq!(out[0], want.rem_euclid(modulus) as u128, "q {q} d {d}");
        assert!(out[1..].iter().all(|x| *x == 0));
    };
    for (p, _) in &PRIMES[..k] {
        let half = i128::from(p / 2);
        for (x, y) in [(half, half), (half, -half), (-1, -1), (-half, half + 1)] {
            let (a, b) = (constant(x), constant(y));
            let mut sum = vec![0; 2 * t.hat_len()];
            for n in 1..=Lanes::LIMIT {
                t.mac(&mut sum, &a, &b);
                let mut reduced = sum.clone();
                t.reduce(&mut reduced);
                check(sum.clone(), i128::from(n) * x * y);
                check(reduced, i128::from(n) * x * y);
            }
            // After a reduction, as many products more as the limit leaves.
            let mut sum = vec![0; 2 * t.hat_len()];
            let mut load = 0;
            for n in 1..=200 {
                if load == Lanes::LIMIT {
                    t.reduce(&mut sum);
                    load = Lanes::REDUCED;
                }
                t.mac(&mut sum, &a, &b);
                load += 1;
                if load == Lanes::LIMIT {
                    check(sum.clone(), n * x * y);
                }
            }
        }
    }
}

#[test]
fn sums_of_the_largest_lanes_are_exact_up_to_the_limit() {
    for d in [64, 128, 256] {
        check_sums(2402958527344632421, d, 5);
        check_sums((1 << 126) - 1, d, 10);
    }
}
