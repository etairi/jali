//! The packed sums against sums of integers, next to the bounds of the packing.
use super::super::super::test_rng::TestRng;
use super::*;
use crate::math::ternary::{DECODE, PATTERN};

/// Primes that are 5 modulo 8 for the λ from 3 to 8, those with the longest packed integers of
/// their λ (`log` 17, 18, 21, 25, 31, 42 and 61) among them, on both sides of $`2^{58}`$, from
/// which a sum takes two words, and next to both ends of the supported range.
const MODULI: [u64; 11] = [
    65557,
    262133,
    524269,
    4194301,
    67108837,
    4294967197,
    281474976710597,
    8796093022141,
    288230376151711717,
    288230376151711813,
    4611686018427387733,
];

/// $`\sum_j\omega_j\pi_j\bmod q`$ for the column $`\pi`$ of `bytes`.
fn exact(q: u64, omega: &[u64], bytes: &[u8; 64]) -> u64 {
    let entries = bytes.iter().flat_map(|b| DECODE[usize::from(*b)]);
    let sum: i128 = entries
        .zip(omega)
        .map(|(e, w)| i128::from(e) * i128::from(*w))
        .sum();
    sum.rem_euclid(i128::from(q)) as u64
}

/// Weights and columns whose 256 products sum to the largest packed residues, $`q-1`$ in every
/// group, and to zero, and random ones.
fn cases(rng: &mut TestRng, q: u64, lambda: usize) -> (Vec<Vec<Vec<u64>>>, [[u8; 64]; 4]) {
    let units = |w: u64| -> Vec<u64> { (0..256).map(|j| if j % 4 == 0 { w } else { 0 }).collect() };
    let weights = vec![
        vec![units(1); lambda],
        vec![units(q - 1); lambda],
        // Every other residue at its largest, next to zeros.
        (0..lambda).map(|k| units((k % 2) as u64)).collect(),
        (0..lambda)
            .map(|_| (0..256).map(|_| rng.below(q)).collect())
            .collect(),
    ];
    // Entry 0 of every group 1, then -1 (bits 0 and 1), then two random columns.
    let random = core::array::from_fn(|_| rng.below(256) as u8);
    let other = core::array::from_fn(|_| rng.below(256) as u8);
    (weights, [[1; 64], [2; 64], random, other])
}

#[test]
fn packed_sums_are_exact() {
    let mut rng = TestRng::new(85);
    let mut seen = std::collections::BTreeSet::new();
    for q in MODULI {
        let ring = Rq::new(q, 64).unwrap();
        for lambda in 1..=params::lambda(q) {
            seen.insert(lambda);
            let (weights, columns) = cases(&mut rng, q, lambda);
            for omega in weights {
                let table = ProjectionTable::new(&ring, &omega);
                let four = table.sums(&ring, &columns);
                for (sums, column) in four.iter().zip(&columns) {
                    assert_eq!(table.sums(&ring, &[*column])[0], *sums);
                    for (sum, omega) in sums.iter().zip(&omega) {
                        assert_eq!(*sum, exact(q, omega, column), "q {q} lambda {lambda}");
                    }
                }
            }
        }
    }
    assert!(seen.into_iter().eq(1..=MAX_LAMBDA));
}

/// One bit less for each residue: the sum of 64 residues $`q-1`$ reaches the bits of the next,
/// for a modulus just below a power of two.
#[test]
fn a_narrower_packing_overflows() {
    let q = 4294967197;
    let ring = Rq::new(q, 64).unwrap();
    let omega = vec![(0..256).map(|j| u64::from(j % 4 == 0)).collect(); 5];
    // -1 in entry 0 of every group.
    let column = [[2u8; 64]];
    let sums = |width| ProjectionTable::packed(&ring, &omega, width).sums(&ring, &column)[0];
    assert!(sums(width(q))[..5].iter().all(|x| *x == q - 64));
    assert!(sums(width(q) - 1)[..5].iter().any(|x| *x != q - 64));
}

#[test]
fn sign_patterns_index_the_signs() {
    for a in 0..=255u8 {
        assert_eq!(sign_patterns(&[a; 64]), [PATTERN[usize::from(a)]; 64]);
        assert!(PATTERN[usize::from(a)] < 81);
        // Two bytes share a pattern exactly when their entries agree.
        for b in 0..=255u8 {
            let (a, b) = (usize::from(a), usize::from(b));
            assert_eq!(PATTERN[a] == PATTERN[b], DECODE[a] == DECODE[b]);
        }
    }
}
