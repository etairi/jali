# Jali

[![crates.io](https://img.shields.io/crates/v/jali.svg)](https://crates.io/crates/jali)
[![docs.rs](https://docs.rs/jali/badge.svg)](https://docs.rs/jali)
[![CI](https://github.com/etairi/jali/actions/workflows/ci.yml/badge.svg)](https://github.com/etairi/jali/actions/workflows/ci.yml)
![MSRV 1.95](https://img.shields.io/badge/rustc-1.95+-blue.svg)
![MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Rust implementations of lattice-based proof systems. One crate per proof system, on a shared base
for the arithmetic, the samplers, the Fiat-Shamir transcripts and the vector kernels, and the
crate `jali`, which gathers them under one set of paths, each proof system behind a feature on by
default:

| Crate | Contents | Release |
|---|---|---|
| [`jali-lnp`](https://github.com/etairi/jali/tree/main/lnp) | LNP22 (Lyubashevsky, Nguyen and Plançon, CRYPTO 2022, ePrint 2022/284): zero-knowledge proofs of linear and quadratic relations, norms and ranges over polynomial rings with ABDLOP commitments, a statement compiler for relations over other rings and moduli, and a straight-line extractable mode by Katsumata's transform | [![crates.io](https://img.shields.io/crates/v/jali-lnp.svg)](https://crates.io/crates/jali-lnp) [![docs.rs](https://docs.rs/jali-lnp/badge.svg)](https://docs.rs/jali-lnp) |
| [`jali-labrador`](https://github.com/etairi/jali/tree/main/labrador) | LaBRADOR (Beullens and Seiler, CRYPTO 2023, ePrint 2022/1341): succinct proofs of dot-product constraints over short witnesses, by recursive levels, not zero knowledge | [![crates.io](https://img.shields.io/crates/v/jali-labrador.svg)](https://crates.io/crates/jali-labrador) [![docs.rs](https://docs.rs/jali-labrador/badge.svg)](https://docs.rs/jali-labrador) |
| [`jali-rokoko`](https://github.com/etairi/jali/tree/main/rokoko) | RoKoko (Klooß, Lai, Nguyen, Osadnik and Tucci, ePrint 2026/575): succinct proofs of customizable constraint systems (R1CS, AIR, Plonkish), so of any NP relation once arithmetized, on RoKoko's polynomial commitment, not zero knowledge | [![crates.io](https://img.shields.io/crates/v/jali-rokoko.svg)](https://crates.io/crates/jali-rokoko) [![docs.rs](https://docs.rs/jali-rokoko/badge.svg)](https://docs.rs/jali-rokoko) |
| [`jali-core`](https://github.com/etairi/jali/tree/main/core) | the shared base: rings with exact products for moduli up to 2<sup>256</sup>, samplers and streams, the transcripts of draft-irtf-cfrg-fiat-shamir-04, codes, and the vector kernels (AVX2, AVX-512, IFMA, BMI and NEON), the only `unsafe` code | [![crates.io](https://img.shields.io/crates/v/jali-core.svg)](https://crates.io/crates/jali-core) [![docs.rs](https://docs.rs/jali-core/badge.svg)](https://docs.rs/jali-core) |
| [`jali`](https://github.com/etairi/jali) | the four under one set of paths: `jali::lnp`, `jali::statement` and the other modules of LNP22, `jali::labrador`, `jali::rokoko`, `jali::math` and `jali::rand` | [![crates.io](https://img.shields.io/crates/v/jali.svg)](https://crates.io/crates/jali) [![docs.rs](https://docs.rs/jali/badge.svg)](https://docs.rs/jali) |

Every crate follows the same rules:

- Known answers and fixtures come from independent implementations in Python, with the scripts
  that generate them (`tools/`), and the transcripts run the CFRG draft's own vectors. Seeded
  proofs are pinned byte for byte, and the parameter tool's reference data records what the
  parameter checks decide.
- A crate guarantees only what its documentation states. LNP22 is zero knowledge, LaBRADOR and
  RoKoko are not. With the feature `constant-time` the provers of LNP22 run in constant time on
  secrets, as far as checked with Memcheck, and without it nothing is claimed about timing. The
  provers of LaBRADOR and RoKoko run in variable time in every build.
- The only `unsafe` code is in the module of kernels of `jali-core`, behind the feature `simd`,
  whose kernels return what the portable code returns (the tests compare them). The other crates
  forbid it.
- CI checks the formatting, Clippy, the documentation, the packages and their tests, the Python
  tools with their reference data, and the dependencies' licenses and advisories. It runs the
  tests on Linux (x86-64 and arm64), macOS and Windows with Rust 1.95 and the latest stable Rust,
  with 32-bit limbs and under Memcheck's constant-time check, and builds for i686 and wasm32, on
  every push, and the slow tests nightly.

Not audited. Vulnerabilities are reported as
[`SECURITY.md`](https://github.com/etairi/jali/blob/main/SECURITY.md) describes. Interfaces and
proof formats may change before 1.0.

## Using jali

The crate `jali` needs Rust 1.95 or later (edition 2024). A dependent that uses one proof system
can depend on its crate alone instead, which has the same modules under its own name.

```toml
[dependencies]
jali = { version = "0.5", features = ["serde"] }
```

Commit to two vectors of polynomials and prove knowledge of an opening. The fixed seeds keep the
example reproducible, and applications use `commit` and `prove` with a `rand_core` 0.10
`CryptoRng`.

```rust
use jali::{Error, abdlop::Abdlop, math::PolyVec, params::toy_d64};

fn main() -> Result<(), Error> {
    // The 32-byte public seed from which the public matrices are expanded.
    let scheme = Abdlop::new([1; 32], toy_d64())?;
    let ring = scheme.ring().clone();
    let bounded = PolyVec::zero(ring.clone(), scheme.bounded_len());
    let messages = PolyVec::zero(ring, scheme.message_len());
    let (commitment, opening) = scheme.commit_with_seed(bounded, messages, [2; 32])?;
    let proof = scheme.prove_with_seed(&commitment, &opening, b"example/opening", [3; 32])?;
    let bytes = scheme.encode_proof(&proof)?;
    scheme.verify(&commitment, &scheme.decode_proof(&bytes)?, b"example/opening")?;
    Ok(())
}
```

The READMEs of [`jali-lnp`](https://github.com/etairi/jali/tree/main/lnp),
[`jali-labrador`](https://github.com/etairi/jali/tree/main/labrador) and
[`jali-rokoko`](https://github.com/etairi/jali/tree/main/rokoko) show the statement compiler, the
straight-line extractable mode, the parameter sets, the proofs of LaBRADOR and of constraint
systems, and their measurements.

| Feature | Purpose |
| --- | --- |
| `lnp` | On by default. LNP22 and its statement compiler, from `jali-lnp`: the modules `abdlop`, `dcompress`, `lin`, `lnp`, `params`, `quad`, `quad_eval`, `quad_many`, `statement`, `tbox` and `codec::proof`. |
| `labrador` | On by default. The module `labrador`, from `jali-labrador`. |
| `rokoko` | On by default. The module `rokoko`, from `jali-rokoko`. |
| `serde` | Parameter sets from JSON (`TboxParams::from_json`) and export of statement requirements. Proofs always use the binary codec. |
| `parallel` | Rayon parallelism inside proving and verifying. Outputs do not depend on the number of threads. |
| `test-utils` | Capture and replay of sampler randomness, for tests only. |
| `constant-time` | Off by default. The provers of LNP22 in constant time on secrets, as far as checked: the measures and their cost are in [`jali-lnp`'s README](https://github.com/etairi/jali/tree/main/lnp#constant-time). LaBRADOR and RoKoko are not covered. |
| `ctgrind` | Memcheck's constant-time check of the provers of LNP22. Implies `constant-time`. Without Valgrind the marks do nothing. |
| `zeroize` | On by default. The wiping of secrets on drop and of the scratch buffers of an operation. Without it proving is faster and leaves secrets in freed memory. |
| `simd` | On by default. The vector kernels of `jali-core`, chosen at run time when the processor has the instructions and the environment variable `JALI_SCALAR` is unset, with the outputs of the scalar code, so proofs do not depend on the processor. |

`simd` and `zeroize` are the default features, and none of the features changes a proof. A
dependent that turns off the default features names the proof systems it uses, for example
`default-features = false, features = ["lnp", "simd"]` for LNP22 alone with the kernels.

## Building

```sh
cargo test --workspace
cargo run --release -p jali-lnp --features serde --example possession
cargo run --release -p jali-labrador --example labrador
cargo bench -p jali-lnp
```

`cargo docs` builds the documentation of `jali` with its formulas rendered by KaTeX, as docs.rs
does. The vector kernels are chosen at run time, so a dependent needs no build flags for them, and
setting `JALI_SCALAR` keeps the portable code instead. The Keccak permutation is Jali's BMI kernel
on processors with BMI2 and without AVX-512, and elsewhere the `keccak` crate's, which chooses its
own instructions.
[CONTRIBUTING.md](https://github.com/etairi/jali/blob/main/CONTRIBUTING.md) lists the checks, the
slow tests, the benchmarks and how a release goes out.

## Documentation

- [Protocol and statement compiler](https://github.com/etairi/jali/blob/main/docs/protocol.md)
- [Encodings, transcripts and key
  derivation](https://github.com/etairi/jali/blob/main/docs/encodings.md)
- [Parameters](https://github.com/etairi/jali/blob/main/docs/parameters.md)
- [LaBRADOR](https://github.com/etairi/jali/blob/main/docs/labrador.md)
- [RoKoko](https://github.com/etairi/jali/blob/main/docs/rokoko.md)
- [Security notes](https://github.com/etairi/jali/blob/main/docs/security.md)
- [Parameter tool](https://github.com/etairi/jali/blob/main/tools/README.md)

## License

Copyright 2026 Erkan Tairi. Licensed under the
[MIT License](https://github.com/etairi/jali/blob/main/LICENSE).
