# jali-rokoko

[![crates.io](https://img.shields.io/crates/v/jali-rokoko.svg)](https://crates.io/crates/jali-rokoko)
[![docs.rs](https://docs.rs/jali-rokoko/badge.svg)](https://docs.rs/jali-rokoko)
[![CI](https://github.com/etairi/jali/actions/workflows/ci.yml/badge.svg)](https://github.com/etairi/jali/actions/workflows/ci.yml)
![MSRV 1.95](https://img.shields.io/badge/rustc-1.95+-blue.svg)
![MIT](https://img.shields.io/badge/license-MIT-blue.svg)

RoKoko (Klooß, Lai, Nguyen, Osadnik and Tucci, ePrint 2026/575) in Rust: lattice-based succinct
proofs of customizable constraint systems (Setty, Thaler and Wahby, ePrint 2023/552), which
capture R1CS, AIR and Plonkish constraints and so any NP relation once arithmetized over
ℤ<sub>*q*</sub>, *q* = 2<sup>50</sup> − 2687. The proofs commit to the witness with RoKoko's
polynomial commitment over ℤ<sub>*q*</sub>\[*X*\]/(*X*<sup>128</sup> + 1), which is a part of them
and not an interface of its own. Proofs are about 114 KB. Not zero knowledge, and the code runs in
variable time.

Part of [Jali](https://github.com/etairi/jali), Rust implementations of lattice-based proof
systems. Not audited.

```toml
[dependencies]
jali-rokoko = "0.5"
```

## Usage

A customizable constraint system over ℤ<sub>*q*</sub> is a set of matrices *M*<sub>*j*</sub> and
terms (*c*<sub>*i*</sub>, *S*<sub>*i*</sub>) such that Σ<sub>*i*</sub> *c*<sub>*i*</sub>
∘<sub>*j*∈*S*<sub>*i*</sub></sub> *M*<sub>*j*</sub>*z* = 0 for *z* = (1, *x*, *w*). `Ccs::r1cs`,
`Ccs::air` and `Ccs::plonkish` build the systems of these descriptions. The proof commits to the
witness, a sumcheck front end reduces the statement to one evaluation of the committed witness,
and the evaluation proof proves that evaluation. The verifier's time is linear in the number of
matrix entries.

```rust
use jali_rokoko::{Ccs, Error, Prover, PublicParams, Size, verify_ccs};

fn main() -> Result<(), Error> {
    // x^3 + x + 5 = y as an R1CS over z = (1, y, x, x^2, x^3).
    let a = vec![(0, 2, 1), (1, 3, 1), (2, 4, 1), (2, 2, 1), (2, 0, 5)];
    let b = vec![(0, 2, 1), (1, 2, 1), (2, 0, 1)];
    let c = vec![(0, 3, 1), (1, 4, 1), (2, 1, 1)];
    let ccs = Ccs::r1cs(3, 1, 3, a, b, c)?;
    // The smallest set holds a witness of up to 2^20 entries.
    let pp = PublicParams::new(Size::P22, &[7; 32])?;
    let proof = Prover::new(&pp).prove_ccs(&ccs, &[35], &[3, 9, 27], b"example/ccs")?;
    verify_ccs(&pp, &ccs, &[35], &proof, b"example/ccs")?;
    Ok(())
}
```

The parameter sets (`Size`, 2<sup>22</sup> to 2<sup>30</sup> coefficients) are those of the
authors' implementation. The [RoKoko notes](https://github.com/etairi/jali/blob/main/docs/rokoko.md)
describe the protocol as implemented, its transcripts and encodings, and where it departs from
the paper and the reference.

## Security

- **Not zero knowledge.** The paper claims none: a proof reveals information about the witness,
  and the commitment inside it does not hide. Use it where the witness may leak, or under a
  zero-knowledge layer.
- **Soundness.** Knowledge soundness rests on the paper's analysis with the reference's
  parameters, which is not re-derived here, and the hardness of the keys' SIS instances is not
  either. The front end adds a knowledge error of about 2<sup>−92.6</sup> for a full `p-22` set
  with R1CS, in line with the per-round terms of the evaluation proof. The non-interactive proof
  rests on Fiat–Shamir in the random-oracle model.
- **Completeness rests on measurements.** The norm bounds are the reference's measured norms with
  a margin of 1.85, so an honest proof could exceed one and be rejected. The tests have not seen
  one.
- **Variable time.** The feature `constant-time` of `jali-core` does not cover this crate: its
  provers run in variable time in every build, and nothing is claimed about their timing.

The [security notes of RoKoko](https://github.com/etairi/jali/blob/main/docs/rokoko.md#security-notes)
give the details.

## Performance

RoKoko's evaluation proof, which its proofs of constraint systems run on, against the authors'
implementation from 2<sup>22</sup> to 2<sup>30</sup> coefficients on an Intel Xeon Platinum 8581C
with AVX-512 IFMA (medians of three runs): committing takes 0.57 to 0.91 of its time, proving 0.84
to 1.11 (its time counting a check of its claims, 4 ms to 1 s, and 0.96 to 1.14 without it),
verifying 0.94 to 1.15 (its time counting its decoding of the proof), with 38 to 61 % of its
memory. On an Apple M4, from 2<sup>22</sup> to 2<sup>26</sup> coefficients: 0.59 to 0.63 to commit,
0.25 to 0.42 to prove and 0.31 to 0.34 to verify. One thread, alternating runs, 24 December 2026.

A proof of an R1CS of 2<sup>20</sup> constraints at the smallest set took 0.34 to 0.44 s to prove
and 70 ms to verify on the M4, with 113,635 bytes, and one of 2<sup>28</sup> constraints at the
largest set 198 s and 31 s on the Xeon, with 119,900 bytes and 42.7 GB of memory (one thread, 25
December 2026). The verifier's time is mostly the evaluation of the system's entries, five per
constraint here.

With the feature `simd` of `jali-core`, on by default, the transforms, products, sums of products
and folds run with AVX-512 IFMA and the projections with AVX-512F or NEON, chosen at run time, with
the outputs of the scalar code.

## Testing

The tests prove and verify whole evaluation proofs at `p-22`, and at `p-24` and `p-26` among the
slow tests, and proofs of R1CS, AIR and Plonkish systems, which bind the statement. They refuse
assignments that do not satisfy the system, have the wrong length or hold a value that is not a
residue, as well as proofs with a changed or a missing byte, and they pin the bytes of seeded
proofs. The repository's [CONTRIBUTING.md](https://github.com/etairi/jali/blob/main/CONTRIBUTING.md)
lists the checks.

## Minimum Rust version

Rust 1.95 (edition 2024), which CI tests beside the latest stable Rust.

## References

- M. Klooß, R. W. F. Lai, N. K. Nguyen, M. Osadnik and L. Tucci. RoKoko: Lattice-based Succinct
  Arguments, a Committed Refinement. Cryptology ePrint Archive, Paper 2026/575.
- S. Setty, J. Thaler and R. Wahby. Customizable Constraint Systems for Succinct Arguments.
  Cryptology ePrint Archive, Paper 2023/552. (The constraint systems and the front end of their
  proofs.)
- S. Setty. Spartan: Efficient and General-Purpose zkSNARKs without Trusted Setup. CRYPTO 2020.
  Cryptology ePrint Archive, Paper 2019/550.

## License

Licensed under the [MIT License](LICENSE).
