//! The ring arithmetic against an `i128` schoolbook oracle: products, accumulated inner
//! products, sparse products and $`\sigma_{-1}`$, at every supported degree and at moduli from
//! just above $`2^{16}`$ to just below $`2^{62}`$, on random and extreme operands, in every
//! transform domain that runs on the processor ([`rings`]).
use super::*;
use crate::labrador::test_rng::TestRng;

/// Moduli $`\equiv5\pmod8`$, prime: the smallest above $`2^{16}`$, the largest below
/// $`2^{20}`$, $`2^{32}`$, $`2^{40}`$, $`2^{47}`$ and $`2^{48}`$, $`2^{36}-243`$,
/// $`2^{38}-107`$, and three moduli of 53.3, 56.4 and 61.1 bits.
const MODULI: [u64; 11] = [
    65557,
    1048573,
    4294967197,
    68719476493,
    274877906837,
    1099511627581,
    140737488355213,
    281474976710597,
    10916536653611741,
    93266870910952069,
    2402958527344632421,
];

/// The ring in every transform domain that runs here, with the choice of [`Rq::new`] first.
fn rings(q: u64, d: usize) -> Vec<Arc<Rq>> {
    let mut out = vec![Rq::new(q, d).unwrap()];
    for backend in [
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Backend::Ifma,
        Backend::Lanes,
        Backend::Words,
    ] {
        out.extend(Rq::on(q, d, backend).unwrap());
    }
    assert!(out.len() >= 2, "the words run everywhere");
    out
}

/// The product modulo $`X^d+1`$, each term reduced modulo $`q`$ (exact products of centred
/// 61-bit residues overflow `i128` once 128 of them are added).
fn schoolbook(ring: &Rq, a: &[u64], b: &[u64]) -> Vec<i128> {
    let d = ring.degree();
    let q = i128::from(ring.modulus());
    let mut acc = vec![0i128; d];
    for i in 0..d {
        for j in 0..d {
            let p = (i128::from(ring.center(a[i])) * i128::from(ring.center(b[j]))).rem_euclid(q);
            if i + j < d {
                acc[i + j] += p;
            } else {
                acc[i + j - d] -= p;
            }
        }
    }
    acc
}

fn reduce(ring: &Rq, v: &[i128]) -> Vec<u64> {
    v.iter().map(|x| ring.lift_i128(*x)).collect()
}

fn random_poly(ring: &Rq, rng: &mut TestRng) -> Vec<u64> {
    (0..ring.degree())
        .map(|_| rng.below(ring.modulus()))
        .collect()
}

/// The primes of a ring's transform domain.
fn primes(ring: &Rq) -> Vec<u64> {
    let first = |all: &[(u64, u64)], k: usize| all[..k].iter().map(|(p, _)| *p).collect();
    match &ring.domain {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        Domain::Ifma { plans, .. } => first(&crate::simd::IFMA_PRIMES, plans.len()),
        Domain::Lanes(lanes) => Lanes::primes()[..2 * lanes.hat_len() / ring.d].to_vec(),
        Domain::Words { plans, .. } => first(&NTT_PRIMES, plans.len()),
    }
}

#[test]
fn construction_accepts_exactly_the_supported_moduli_and_degrees() {
    for q in MODULI.into_iter().chain(LARGE) {
        for d in [64, 128, 256] {
            for ring in rings(q, d) {
                assert_eq!((ring.modulus(), ring.degree()), (q, d));
                // As few primes as hold MIN_CAPACITY products: n products of centred
                // polynomials are at most n d (q/2)^2, which must not exceed 0.49 P.
                let primes = primes(&ring);
                let holds = |primes: &[u64], n: u64| {
                    let limit = primes.iter().fold(U256::from_u64(49), |acc, p| {
                        acc.wrapping_mul(&U256::from_u64(*p))
                    });
                    let half = U256::from_u64(q / 2);
                    let products = U256::from_u64(100 * n).wrapping_mul(&U256::from_u64(d as u64));
                    products.wrapping_mul(&half.wrapping_mul(&half)) <= limit
                };
                let (fewer, n) = (&primes[..primes.len() - 1], u64::from(ring.capacity));
                assert!(
                    n >= u64::from(MIN_CAPACITY) && holds(&primes, n),
                    "q {q} d {d}"
                );
                assert!(n == 1 << 31 || !holds(&primes, 2 * n), "q {q} d {d}");
                assert!(!holds(fewer, MIN_CAPACITY.into()), "q {q} d {d}");
            }
        }
    }
    // Composite, 1 or 3 mod 8, out of range, and unsupported degrees.
    for q in [65557 * 3, 65537, 4294967291, 13, 1 << 62, (1 << 62) + 5] {
        assert_eq!(
            Rq::new(q, 64).err(),
            Some(Error::Parameter("LaBRADOR modulus")),
            "{q}"
        );
    }
    for d in [0, 16, 32, 96, 512] {
        assert_eq!(
            Rq::new(4294967197, d).err(),
            Some(Error::Parameter("LaBRADOR ring degree"))
        );
    }
}

#[test]
fn products_match_the_schoolbook_oracle() {
    let mut rng = TestRng::new(1);
    for q in MODULI.into_iter().chain(LARGE) {
        for d in [64, 128, 256] {
            for ring in rings(q, d) {
                for _ in 0..4 {
                    let (a, b) = (random_poly(&ring, &mut rng), random_poly(&ring, &mut rng));
                    assert_eq!(
                        ring.poly_mul(&a, &b),
                        reduce(&ring, &schoolbook(&ring, &a, &b))
                    );
                }
                // Extreme operands: every coefficient (q-1)/2, (q+1)/2 or q-1.
                for (x, y) in [(q / 2, q / 2), (q / 2 + 1, q / 2), (q - 1, q / 2 + 1)] {
                    let (a, b) = (vec![x; d], vec![y; d]);
                    assert_eq!(
                        ring.poly_mul(&a, &b),
                        reduce(&ring, &schoolbook(&ring, &a, &b))
                    );
                }
            }
        }
    }
}

/// `n` times `v` modulo $`q`$.
fn times(ring: &Rq, v: &[u64], n: usize) -> Vec<u64> {
    let mut out = v.to_vec();
    ring.scale_assign(&mut out, n as u64 % ring.modulus());
    out
}

#[test]
fn sums_of_worst_case_products_are_exact_at_and_past_the_capacity() {
    // Products of polynomials with every coefficient (q-1)/2 in magnitude, so that the largest
    // coefficient of n products is n d ((q-1)/2)^2, of either sign. The moduli of 38, 53 and 56
    // bits leave little room over three and four primes in 32-bit lanes and two in words.
    for q in MODULI.into_iter().chain(LARGE) {
        for d in [64, 256] {
            for ring in rings(q, d) {
                let a = vec![q / 2; d];
                let hat = ring.ntt(&a);
                for b in [vec![q / 2; d], vec![q / 2 + 1; d]] {
                    let (one, b_hat) = (reduce(&ring, &schoolbook(&ring, &a, &b)), ring.ntt(&b));
                    let mut sum = ring.sums(1);
                    let mut out = vec![0; d];
                    let capacity = ring.capacity as usize;
                    for n in [1, 29, 30, 31, 46, 47, 48, 300, capacity, 2 * capacity + 3] {
                        if n > 600 {
                            continue;
                        }
                        for _ in 0..n {
                            ring.mac(&mut sum, 0, &hat, &b_hat);
                        }
                        assert_eq!(sum.spilled.is_empty(), n <= capacity, "q {q} d {d} n {n}");
                        ring.finish_into(&mut sum, 0, &mut out);
                        assert_eq!(out, times(&ring, &one, n), "q {q} d {d} n {n}");
                        sum = ring.sums(1);
                    }
                    // The sum of `capacity` products by doubling, then one product more.
                    let mut total = 1usize;
                    ring.mac(&mut sum, 0, &hat, &b_hat);
                    while total < capacity {
                        let same = sum.clone();
                        ring.merge(&mut sum, &same);
                        total *= 2;
                    }
                    assert!(sum.spilled.is_empty());
                    for more in 0..2 {
                        let mut copy = sum.clone();
                        for _ in 0..more {
                            ring.mac(&mut copy, 0, &hat, &b_hat);
                        }
                        assert_eq!(copy.spilled.is_empty(), more == 0);
                        ring.finish_into(&mut copy, 0, &mut out);
                        assert_eq!(out, times(&ring, &one, total + more), "q {q} d {d}");
                        // Finished, it is an empty sum again.
                        ring.finish_into(&mut copy, 0, &mut out);
                        assert!(out.iter().all(|x| *x == 0));
                    }
                }
            }
        }
    }
}

#[test]
fn merged_sums_equal_the_sums_of_all_their_products() {
    let mut rng = TestRng::new(8);
    // The capacity is 64 to 127 products at the last three, in 32-bit lanes or in words.
    for q in [
        65557,
        4294967197,
        274877906837,
        10916536653611741,
        93266870910952069,
    ] {
        for ring in rings(q, 64) {
            let polys: Vec<Vec<u64>> = (0..8).map(|_| random_poly(&ring, &mut rng)).collect();
            let hats: Vec<Vec<u64>> = polys.iter().map(|p| ring.ntt(p)).collect();
            for sizes in [[0, 5], [3, 0], [40, 41], [60, 60], [100, 1], [150, 200]] {
                // Three sums, the last of which gets no product.
                let mut parts = [ring.sums(3), ring.sums(3)];
                let mut want = vec![vec![0u64; 64]; 3];
                for (part, size) in parts.iter_mut().zip(sizes) {
                    for i in 0..size {
                        let (x, a, b) = (i % 2, rng.below(8) as usize, rng.below(8) as usize);
                        ring.mac(part, x, &hats[a], &hats[b]);
                        ring.add_assign(&mut want[x], &ring.poly_mul(&polys[a], &polys[b]));
                    }
                }
                let [mut total, other] = parts;
                ring.merge(&mut total, &other);
                for (x, want) in want.iter().enumerate() {
                    let mut out = vec![0; 64];
                    ring.finish_into(&mut total, x, &mut out);
                    assert_eq!(out, *want, "q {q} sizes {sizes:?} sum {x}");
                }
            }
        }
    }
}

#[test]
fn inner_products_match_the_oracle() {
    let mut rng = TestRng::new(2);
    for ring in rings(4294967197, 64) {
        let n = 37;
        let a: Vec<u64> = (0..n).flat_map(|_| random_poly(&ring, &mut rng)).collect();
        let b: Vec<u64> = (0..n).flat_map(|_| random_poly(&ring, &mut rng)).collect();
        let mut want = vec![0i128; 64];
        let d = ring.degree();
        for (x, y) in a.chunks_exact(d).zip(b.chunks_exact(d)) {
            for (w, v) in want.iter_mut().zip(schoolbook(&ring, x, y)) {
                *w += v;
            }
        }
        assert_eq!(
            ring.inner_hat(&ring.ntt_many(&a), &ring.ntt_many(&b)),
            reduce(&ring, &want)
        );
    }
}

#[test]
fn sigma_minus_one_turns_constant_coefficients_into_dot_products() {
    let mut rng = TestRng::new(3);
    for d in [64, 256] {
        let ring = Rq::new(1099511627581, d).unwrap();
        let (a, b) = (random_poly(&ring, &mut rng), random_poly(&ring, &mut rng));
        let mut sa = vec![0; d];
        ring.sigma_minus_one(&a, &mut sa);
        let dot: i128 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| i128::from(ring.center(*x)) * i128::from(ring.center(*y)))
            .sum();
        assert_eq!(ring.poly_mul(&sa, &b)[0], ring.lift_i128(dot));
        // It is an involution and a ring automorphism.
        let mut back = vec![0; d];
        ring.sigma_minus_one(&sa, &mut back);
        assert_eq!(back, a);
        let (mut sb, mut sab) = (vec![0; d], vec![0; d]);
        ring.sigma_minus_one(&b, &mut sb);
        ring.sigma_minus_one(&ring.poly_mul(&a, &b), &mut sab);
        assert_eq!(sab, ring.poly_mul(&sa, &sb));
    }
}

#[test]
fn sparse_products_match_dense_ones() {
    let mut rng = TestRng::new(4);
    let ring = Rq::new(4294967197, 64).unwrap();
    for _ in 0..8 {
        let terms: Vec<(usize, i64)> = (0..10)
            .map(|i| (i * 6 + rng.below(6) as usize, rng.below(5) as i64 - 2))
            .collect();
        let c = Sparse { terms };
        let a = random_poly(&ring, &mut rng);
        let mut out = random_poly(&ring, &mut rng);
        let mut want = out.clone();
        ring.add_assign(&mut want, &ring.poly_mul(&c.dense(&ring), &a));
        ring.mul_sparse_add(&c, &a, &mut out);
        assert_eq!(out, want);
    }
}

#[test]
fn sparse_products_match_dense_ones_for_every_degree_position_and_value() {
    // The moduli near both ends of the range (q = 5 mod 8, prime), positions 0 and d - 1, the
    // values +-1 (added or subtracted directly), +-2 to +-15, and values near +-q.
    let mut rng = TestRng::new(5);
    for q in [65557u64, 4294967197, 281474976710597]
        .into_iter()
        .chain(LARGE)
    {
        for d in [64, 128, 256] {
            let ring = Rq::new(q, d).unwrap();
            let big = (q - 3) as i64;
            for round in 0..6 {
                let mut terms: Vec<(usize, i64)> = vec![(0, 1), (d - 1, -1), (d / 2, 2), (1, -2)];
                terms.extend((0..12).map(|_| {
                    let pos = rng.below(d as u64) as usize;
                    let value = match round % 3 {
                        0 => rng.below(31) as i64 - 15,
                        1 => [big, -big, 1 - big, big - 1][rng.below(4) as usize],
                        _ => rng.below(5) as i64 - 2,
                    };
                    (pos, value)
                }));
                let c = Sparse { terms };
                let a = random_poly(&ring, &mut rng);
                let mut out = random_poly(&ring, &mut rng);
                let mut want = out.clone();
                ring.add_assign(&mut want, &ring.poly_mul(&c.dense(&ring), &a));
                ring.mul_sparse_add(&c, &a, &mut out);
                assert_eq!(out, want, "q {q} d {d} round {round}");
            }
        }
    }
}

#[test]
fn scalars_norms_and_centring() {
    let ring = Rq::new(65557, 64).unwrap();
    let q = 65557;
    assert_eq!(ring.center(q / 2), (q / 2) as i64);
    assert_eq!(ring.center(q / 2 + 1), -((q / 2) as i64));
    assert_eq!(ring.lift(-1), q - 1);
    let mut a = vec![0u64; 64];
    a[3] = q - 5;
    a[7] = 4;
    assert_eq!(ring.norm_sq(&a), 41);
    assert_eq!(ring.linf(&a), 5);
    let mut b = a.clone();
    ring.scale_assign(&mut b, 3);
    assert_eq!((ring.center(b[3]), ring.center(b[7])), (-15, 12));
    let mut c = a.clone();
    ring.add_scaled_assign(&mut c, &a, q - 1);
    assert!(c.iter().all(|x| *x == 0));
}

/// Moduli at the switch of the column sums to `i128` ($`2^{58}-27`$, $`2^{58}+69`$), of 61.1
/// bits, and the largest below $`2^{62}`$ ($`2^{62}-171`$), all prime and $`\equiv5\pmod8`$.
const LARGE: [u64; 4] = [
    288230376151711717,
    288230376151711813,
    2402958527344632421,
    4611686018427387733,
];

/// The division-free lifts, remainders and scaled vectors against division, at the edges of
/// their fast paths and beyond.
#[test]
fn lifts_remainders_and_scaled_vectors_match_division() {
    let mut rng = TestRng::new(6);
    for q in MODULI.into_iter().chain(LARGE) {
        let ring = Rq::new(q, 64).unwrap();
        let (qi, qw) = (q as i64, i128::from(q));
        for x in [
            0,
            1,
            -1,
            qi - 1,
            1 - qi,
            qi,
            -qi,
            qi + 1,
            -qi - 1,
            2 * qi,
            -2 * qi,
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
            rng.next_u64() as i64,
        ] {
            assert_eq!(ring.lift(x), x.rem_euclid(qi) as u64, "q {q} x {x}");
            assert_eq!(
                ring.lift_i128(x.into()),
                i128::from(x).rem_euclid(qw) as u64
            );
        }
        for x in [
            i128::MAX,
            i128::MIN,
            qw << 64,
            -(qw << 64) - 1,
            qw * qw,
            -qw * qw,
        ] {
            assert_eq!(ring.lift_i128(x), x.rem_euclid(qw) as u64, "q {q} x {x}");
        }
        for x in [
            0u64,
            1,
            q - 1,
            q,
            q + 1,
            q.saturating_mul(64) - 1,
            u64::MAX,
            rng.next_u64(),
        ] {
            assert_eq!(ring.reduce_word(x), x % q, "q {q} x {x}");
        }
        for x in [
            0u128,
            u128::MAX,
            1 << 64,
            64 * u128::from(q) - 1,
            (u128::from(rng.next_u64()) << 64) | u128::from(rng.next_u64()),
        ] {
            assert_eq!(
                ring.reduce_wide(x),
                (x % u128::from(q)) as u64,
                "q {q} x {x}"
            );
        }
        let a = random_poly(&ring, &mut rng);
        for scalar in [0, 1, 2, q - 2, q - 1, rng.below(q)] {
            let product = |y: &u64| (u128::from(*y) * u128::from(scalar) % u128::from(q)) as u64;
            let mut scaled = a.clone();
            ring.scale_assign(&mut scaled, scalar);
            assert_eq!(scaled, a.iter().map(product).collect::<Vec<_>>(), "q {q}");
            let mut sum = random_poly(&ring, &mut rng);
            let want: Vec<u64> = sum
                .iter()
                .zip(&a)
                .map(|(x, y)| ((u128::from(*x) + u128::from(product(y))) % u128::from(q)) as u64)
                .collect();
            ring.add_scaled_assign(&mut sum, &a, scalar);
            assert_eq!(sum, want, "q {q} scalar {scalar}");
        }
    }
}

/// Every transform domain gives the products and the inner products of 300 polynomials of the
/// words of `NTT_PRIMES`, on random and extreme operands: the exact CRT returns the same
/// residues.
#[test]
fn every_transform_domain_gives_the_same_coefficients() {
    let mut rng = TestRng::new(52);
    for q in MODULI.into_iter().chain(LARGE) {
        for d in [64, 128, 256] {
            let word = Rq::on(q, d, Backend::Words).unwrap().unwrap();
            for ring in rings(q, d) {
                for case in 0..3 {
                    let poly = |rng: &mut TestRng| -> Vec<u64> {
                        match case {
                            0 => vec![q - 1; d],
                            1 => (0..d)
                                .map(|i| if i % 2 == 0 { q - 1 } else { q / 2 })
                                .collect(),
                            _ => random_poly(&word, rng),
                        }
                    };
                    let (a, b) = (poly(&mut rng), poly(&mut rng));
                    assert_eq!(
                        ring.poly_mul(&a, &b),
                        word.poly_mul(&a, &b),
                        "q {q} d {d} case {case}"
                    );
                    let xs: Vec<u64> = (0..300).flat_map(|_| poly(&mut rng)).collect();
                    let ys: Vec<u64> = (0..300).flat_map(|_| poly(&mut rng)).collect();
                    assert_eq!(
                        ring.inner_hat(&ring.ntt_many(&xs), &ring.ntt_many(&ys)),
                        word.inner_hat(&word.ntt_many(&xs), &word.ntt_many(&ys)),
                        "q {q} d {d} case {case} inner product"
                    );
                }
            }
        }
    }
}
