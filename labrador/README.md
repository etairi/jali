# jali-labrador

[![crates.io](https://img.shields.io/crates/v/jali-labrador.svg)](https://crates.io/crates/jali-labrador)
[![docs.rs](https://docs.rs/jali-labrador/badge.svg)](https://docs.rs/jali-labrador)
[![CI](https://github.com/etairi/jali/actions/workflows/ci.yml/badge.svg)](https://github.com/etairi/jali/actions/workflows/ci.yml)
![MSRV 1.95](https://img.shields.io/badge/rustc-1.95+-blue.svg)
![MIT](https://img.shields.io/badge/license-MIT-blue.svg)

LaBRADOR (Beullens and Seiler, CRYPTO 2023, ePrint 2022/1341) in Rust: lattice-based succinct
proofs that short witness vectors *s*<sub>1</sub>, …, *s*<sub>*r*</sub> over
*R*<sub>*q*</sub> = ℤ<sub>*q*</sub>\[*X*\]/(*X*<sup>*d*</sup> + 1) satisfy dot-product constraints
Σ *a*<sub>*ij*</sub>⟨*s*<sub>*i*</sub>, *s*<sub>*j*</sub>⟩ + Σ ⟨*φ*<sub>*i*</sub>,
*s*<sub>*i*</sub>⟩ = *b*, in *R*<sub>*q*</sub> or in the constant coefficient only, by recursive
levels whose parameters the prover chooses and the verifier checks. A witness of 2<sup>22</sup>
coefficients gives a proof of about 72 KB. Not zero knowledge, and the code runs in variable time.

Part of [Jali](https://github.com/etairi/jali), Rust implementations of lattice-based proof
systems. Not audited.

```toml
[dependencies]
jali-labrador = "0.5"
```

## Usage

```rust
use jali_labrador::{Constraint, Error, Policy, Rq, Statement, Witness, prove, verify};

fn main() -> Result<(), Error> {
    // R_q = Z_q[X]/(X^64 + 1) for the prime q = 2^32 - 99.
    let (q, d) = (4_294_967_197u64, 64usize);
    let ring = Rq::new(q, d)?;
    // Two witness vectors of 64 polynomials with ternary coefficients.
    let (r, n) = (2, 64);
    let s: Vec<Vec<i64>> = (0..r)
        .map(|i| (0..n * d).map(|k| ((7 * k + 3 * i) % 3) as i64 - 1).collect())
        .collect();
    let norm: u128 = s.iter().flatten().map(|x| (x * x) as u128).sum();
    let witness = Witness::new(&ring, s.clone());
    let mut statement = Statement::new(ring.clone(), r, n, norm)?;
    // <phi, s_0> = b with phi the constant 1 in every position: b is the sum of s_0's polynomials.
    let mut phi = vec![0u64; n * d];
    for k in 0..n {
        phi[k * d] = 1;
    }
    let mut b = vec![0u64; d];
    for (k, x) in s[0].iter().enumerate() {
        b[k % d] = (b[k % d] + x.rem_euclid(q as i64) as u64) % q;
    }
    statement.push(Constraint::new(b).linear(0, 0, phi))?;
    let policy = Policy::default();
    let proof = prove(&statement, &witness, &[0; 32], b"example", &policy)?;
    verify(&statement, &proof, &[0; 32], b"example", &policy)?;
    Ok(())
}
```

`Constraint::quadratic` adds terms *a*⟨*s*<sub>*i*</sub>, *s*<sub>*j*</sub>⟩, and
`Statement::push_constant_term` adds a constraint on the constant coefficient only, through which
integer relations can be expressed. `examples/labrador.rs` proves random constraints on *r*
vectors of *n* polynomials:

```sh
cargo run --release -p jali-labrador --example labrador -- 8 512 1
```

The [LaBRADOR notes](https://github.com/etairi/jali/blob/main/docs/labrador.md) describe the
protocol as implemented, its parameters, its transcript and encoding, and where it departs from
the paper.

## Security

- **Not zero knowledge.** The proofs reveal information about the witness, as in the paper, which
  leaves zero knowledge aside. Use them where the witness may leak, such as aggregating
  signatures, or under a zero-knowledge layer.
- **Knowledge soundness** of one level is Theorem 5.1 of the paper, with a projection slack of
  √(337/30) ≈ 3.35 instead of √(128/30). A level's error is about 2<sup>−124.3</sup>, from the
  measured size of the challenge set and, for the projection, a vector of Wang and Xiang (LEASH,
  ePrint 2026/2898, §3.3) that exceeds the paper's 2<sup>−128</sup>. Levels compose by adding
  their errors. The non-interactive proof rests on Fiat–Shamir in the random-oracle model.
- **Parameters chosen by the prover.** The prover sends each level's parameters before its
  messages, and the verifier checks the theorem's conditions for the values sent. The hardness
  estimate is a cost model. The projection lemma's bound is a heuristic: it rests on a normal
  approximation, and no bound for every vector is proven.
- **Variable time.** The feature `constant-time` of `jali-core` does not cover this crate: its
  prover runs in variable time in every build, and nothing is claimed about its timing.

The [security notes of LaBRADOR](https://github.com/etairi/jali/blob/main/docs/labrador.md#security-notes)
give the details.

## Performance

`examples/labrador.rs` with bound 1 (ternary coefficients), version 0.4.2 and its default
features on an Apple M4, one thread, rustc 1.100.1, the least of three runs at load average 4.0 to
4.2, 24 December 2026:

| Witness (ternary coefficients) | Proof | Prove | Verify |
|---:|---:|---:|---:|
| 4,096 | 7,441 B | 2 ms | 1 ms |
| 262,144 | 57,856 B | 60 ms | 32 ms |
| 1,048,576 | 64,848 B | 225 ms | 111 ms |
| 4,194,304 | 71,621 B | 0.79 s | 0.31 s |

The kernels for AVX2 and NEON came with version 0.4.2: with them proofs take 0.47 to 0.52 of the
time of 0.4.1 to prove and 0.46 to 0.55 to verify on the M4, and 0.16 to 0.21 and 0.20 to 0.26 on
an AMD EPYC Milan (one thread, the least of 6 to 12 runs, alternating with those of 0.4.1). As a
crate of its own, version 0.5.0 takes 3 % to 5.4 % less time than 0.4.4 on an Intel Xeon Platinum
8581C, with the same proofs (one pinned core, the median of three interleaved rounds, 25 December
2026).

With the feature `simd` of `jali-core`, on by default, the ring products run in lanes of 32 bits
with AVX2 or NEON and with AVX-512 IFMA, the operations by coefficient with AVX-512F and
AVX-512DQ, the projection with AVX-512BW or AVX2 and the column sums with AVX2, chosen at run
time, with the outputs of the scalar code.

## Testing

The tests check the products against a schoolbook oracle, the decompositions and codes by round
trips, the challenges' shape and operator norm, and the projection's binomial law. They prove and
verify statements of several sizes, shapes and moduli, refuse a witness that does not satisfy its
statement, and reject changed proofs, statements, seeds and contexts, and among the slow tests a
proof with any one byte changed. The all-one witness of LEASH §3.1, for which the paper's
parameter recipe overruns its norm budget, proves at 7 and at 512 polynomials per vector, and
a slow test measures the share of challenge draws that the filter accepts over a million draws.
Proofs are deterministic, which a test checks too. The
repository's [CONTRIBUTING.md](https://github.com/etairi/jali/blob/main/CONTRIBUTING.md) lists
the checks.

## Minimum Rust version

Rust 1.95 (edition 2024), which CI tests beside the latest stable Rust.

## References

- W. Beullens and G. Seiler. LaBRADOR: Compact Proofs for R1CS from Module-SIS. CRYPTO 2023.
  Cryptology ePrint Archive, Paper 2022/1341.

## License

Licensed under the [MIT License](LICENSE).
