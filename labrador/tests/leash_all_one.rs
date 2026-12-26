//! The witness of Wang and Xiang's counterexample to the fixed parameter recipe of BS23 §5.4
//! (LEASH, ePrint 2026/2898, §3.1, Proposition 3.1): the all-one assignment of the binary
//! identity R1CS with 448 variables, packed as eight vectors of seven polynomials, four of
//! $`J=1+X+\dots+X^{63}`$ and four of its conjugate, of squared norm 3,584. Under the recipe the
//! digits of its Gram entries alone exceed the norm budget of the next level, since the recipe
//! models the Gram entries as sums of zero-mean products. This crate's planner decomposes the
//! garbage exactly before it fixes that budget (`docs/labrador.md`), so the prover must finish
//! within its attempt limit and the proofs must verify, at seven and at 512 polynomials per
//! vector. The constraints are one random linear constraint on the first vector and, for each
//! vector of $`J`$s, $`\mathrm{ct}(\langle s_i,s_{i+4}\rangle-\langle\bar J^n,s_i\rangle)=0`$, the
//! bitness of its coefficients against their conjugate copies.

use jali_labrador::{Constraint, Error, Policy, Rq, Statement, Witness, prove, verify};

const Q: u64 = 4_294_967_197;
const D: usize = 64;

/// SplitMix64, for the random linear constraint.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, m: u64) -> u64 {
        ((u128::from(self.next()) * u128::from(m)) >> 64) as u64
    }
}

/// The negacyclic product of two polynomials modulo `Q`.
fn mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut acc = vec![0i128; D];
    for i in 0..D {
        for j in 0..D {
            let p = i128::from(a[i]) * i128::from(b[j]);
            if i + j < D {
                acc[i + j] += p;
            } else {
                acc[i + j - D] -= p;
            }
        }
    }
    acc.iter()
        .map(|x| x.rem_euclid(i128::from(Q)) as u64)
        .collect()
}

/// The sum of the products of the polynomials of two vectors modulo `Q`.
fn inner(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; D];
    for (x, y) in a.as_chunks::<D>().0.iter().zip(b.as_chunks::<D>().0) {
        for (o, v) in out.iter_mut().zip(mul(x, y)) {
            *o = ((u128::from(*o) + u128::from(v)) % u128::from(Q)) as u64;
        }
    }
    out
}

/// $`\sigma_{-1}`$ on signed coefficients: $`(a_0,-a_{d-1},\dots,-a_1)`$.
fn conjugate(a: &[i64]) -> Vec<i64> {
    (0..D)
        .map(|i| if i == 0 { a[0] } else { -a[D - i] })
        .collect()
}

fn canonical(v: &[i64]) -> Vec<u64> {
    v.iter().map(|x| x.rem_euclid(Q as i64) as u64).collect()
}

/// Proves and verifies the instance with `n` polynomials per vector under each public seed.
fn all_one_proves(n: usize, seeds: u64) -> Result<(), Error> {
    let (r, half) = (8, 4);
    let ring = Rq::new(Q, D)?;
    let j = vec![1i64; D];
    let j_bar = conjugate(&j);
    let s: Vec<Vec<i64>> = (0..r)
        .map(|i| {
            (0..n)
                .flat_map(|_| if i < half { j.clone() } else { j_bar.clone() })
                .collect()
        })
        .collect();
    let norm: u128 = s.iter().flatten().map(|x| (x * x) as u128).sum();
    assert_eq!(norm, (r * n * D) as u128, "squared norm 3,584 at n = 7");
    let witness = Witness::new(&ring, s.clone());
    let mut statement = Statement::new(ring.clone(), r, n, norm)?;
    let mut rng = Rng(7);
    let phi: Vec<u64> = (0..n * D).map(|_| rng.below(Q)).collect();
    let b = inner(&phi, &canonical(&s[0]));
    statement.push(Constraint::new(b).linear(0, 0, phi))?;
    let minus_j_bar = canonical(&j_bar.iter().map(|x| -x).collect::<Vec<_>>());
    let phi_bits: Vec<u64> = (0..n).flat_map(|_| minus_j_bar.clone()).collect();
    let mut one = vec![0u64; D];
    one[0] = 1;
    for i in 0..half {
        statement.push_constant_term(
            Constraint::new(vec![0u64; D])
                .quadratic(i, i + half, one.clone())
                .linear(i, 0, phi_bits.clone()),
        )?;
    }
    statement.check(&witness)?;
    let policy = Policy::default();
    for seed in 0..seeds {
        let mut pp = [0u8; 32];
        pp[..8].copy_from_slice(&seed.to_le_bytes());
        let proof = prove(&statement, &witness, &pp, b"leash-all-one", &policy)?;
        verify(&statement, &proof, &pp, b"leash-all-one", &policy)?;
    }
    Ok(())
}

#[test]
fn the_all_one_witness_proves_at_seven_polynomials() -> Result<(), Error> {
    all_one_proves(7, 4)
}

#[test]
fn the_all_one_witness_proves_at_512_polynomials() -> Result<(), Error> {
    all_one_proves(512, 1)
}
