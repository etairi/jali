# jali-lnp

[![crates.io](https://img.shields.io/crates/v/jali-lnp.svg)](https://crates.io/crates/jali-lnp)
[![docs.rs](https://docs.rs/jali-lnp/badge.svg)](https://docs.rs/jali-lnp)
[![CI](https://github.com/etairi/jali/actions/workflows/ci.yml/badge.svg)](https://github.com/etairi/jali/actions/workflows/ci.yml)
![MSRV 1.95](https://img.shields.io/badge/rustc-1.95+-blue.svg)
![MIT](https://img.shields.io/badge/license-MIT-blue.svg)

LNP22 (Lyubashevsky, Nguyen and Plançon, CRYPTO 2022, ePrint 2022/284) in Rust: ABDLOP
commitments with compressed opening proofs, proofs of quadratic relations with automorphisms,
evaluation proofs, and the combined protocol with binary, exact Euclidean-norm and approximate
range proofs. On top of it, a statement compiler turns relations over other polynomial rings and
moduli into those proofs: named variables with norm bounds, degree lowering, modulus lifting with
carries, constraints modulo several moduli, ℓ<sub>∞</sub> bounds and subring variables. An
optional straight-line extractable mode adds Katsumata's transform, so that an extractor holding
a trapdoor recovers the witness from a single proof, without rewinding. Zero knowledge, and with
the feature `constant-time` the provers run in constant time on secrets, as far as checked.

Part of [Jali](https://github.com/etairi/jali), Rust implementations of lattice-based proof
systems. Not audited.

```toml
[dependencies]
jali-lnp = "0.5"
```

## Usage

### Quick start

Commit to two vectors of polynomials and prove knowledge of an opening. The fixed seeds keep the
example reproducible, and applications use `commit` and `prove` with a `rand_core` 0.10
`CryptoRng`.

```rust
use jali_lnp::{Error, abdlop::Abdlop, math::PolyVec, params::toy_d64};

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

### Proving a statement

A `statement::Statement` declares named variables with norm bounds over a statement ring and
adds constraints built from affine and quadratic forms. `compile` checks the statement against a
parameter set and returns a `Compiled` statement that proves and verifies. This example proves
knowledge of a short **w** with **Aw** + **t** = **0** over
ℤ<sub>3329</sub>\[*X*\]/(*X*<sup>256</sup> + 1), with **A** of size 4 × 8 and ‖**w**‖<sup>2</sup> ≤ 2950,
the shape of a Kyber-1024 key pair, for which the crate ships parameters.

```rust
use jali_lnp::{
    Error,
    math::{Poly, Ring},
    params::kyber1024_d64,
    statement::{Norm, Statement},
};
use std::collections::BTreeMap;

fn main() -> Result<(), Error> {
    let ring = Ring::new(3329, 256)?;
    // A deterministic toy instance: ternary w, pseudorandom A, t = -Aw.
    let mut x = 1u64;
    let mut sample = |m: u64| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((x >> 33) % m) as i128
    };
    let w = (0..8)
        .map(|_| Poly::new(ring.clone(), (0..256).map(|_| sample(3) - 1).collect()))
        .collect::<Result<Vec<_>, _>>()?;

    let mut statement = Statement::new(ring.clone());
    statement.var("w", 8, Norm::L2Squared(2950))?;
    for _ in 0..4 {
        let row = (0..8)
            .map(|_| Poly::new(ring.clone(), (0..256).map(|_| sample(3329)).collect()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut t = Poly::zero(ring.clone());
        for (a, wj) in row.iter().zip(&w) {
            t = t.sub(&a.mul(wj)?)?;
        }
        // The constraint t + sum_j A_ij w_j = 0 modulo 3329.
        let mut form = statement.constant(t)?;
        for (j, a) in row.iter().enumerate() {
            form = form.add(&statement.variable("w", j)?.scale(a)?)?;
        }
        statement.eq_mod_p(form)?;
    }

    let compiled = statement.compile(kyber1024_d64())?;
    let witness = BTreeMap::from([("w".to_string(), w)]);
    let public_seed = [7; 32];
    let proof = compiled.prove_bytes_with_seed(public_seed, &witness, b"example/kyber", [9; 32])?;
    compiled.verify_bytes(public_seed, &proof, b"example/kyber")?;
    Ok(())
}
```

Constraints can also be quadratic (`product_affine`), hold only for the constant coefficient
(`const_coeff_zero`), or use a modulus of their own (`variable_in`, `constant_in`). The
statement degree may exceed the proof degree (64 or 128), and the compiler lowers it. For a
statement of a new shape, `Statement::requirements` exports what a parameter search needs (see
[parameter sets](#parameter-sets)).
[`examples/possession.rs`](https://github.com/etairi/jali/blob/main/lnp/examples/possession.rs)
proves a quadratic relation modulo 13, lowered from degree 128 to 64, with a committed carry and
its own parameter set:

```sh
cargo run --release -p jali-lnp --features serde --example possession
```

### Straight-line extraction

A plain proof is a Fiat–Shamir proof, whose knowledge extractor rewinds the prover. The
extractable mode applies Katsumata's transform: beside the final opening proof it commits to the
witness with an extractable linear homomorphic commitment, whose key is a random-oracle output on
the statement and the context. An extractor that programs that oracle with a trapdoored key
decrypts the responses to other challenges from one proof and recovers the witness without
rewinding, as protocols that simulate provers straight-line need. Each parameter set takes an
extraction set, which fixes the commitment's rank and modulus:

```rust,ignore
let extraction = jali_lnp::params::kyber1024_d64_extraction();
let proof = compiled.prove_extractable_bytes_with_seed(public_seed, &extraction, &witness, context, seed)?;
compiled.verify_extractable_bytes(public_seed, &extraction, &proof, context)?;
```

[`examples/extractable.rs`](https://github.com/etairi/jali/blob/main/lnp/examples/extractable.rs)
proves the Kyber-1024 shape above in both modes:

```sh
cargo run --release -p jali-lnp --example extractable
```

An extractable proof is about six times as long (121.0 kB instead of 21.0 kB for that shape),
proving takes 1.3 to 1.5 times the instructions and verifying 1.2 times. The [protocol
notes](https://github.com/etairi/jali/blob/main/docs/protocol.md#straight-line-extractable-mode)
describe the construction and the [security
notes](https://github.com/etairi/jali/blob/main/docs/security.md#straight-line-extraction) its
guarantee and status.

## Security

- **Not audited.** No independent review of the code or of its parameters has taken place.
- **Constant time on secrets, as far as checked, with the feature `constant-time`, which is off
  by default** ([constant time](#constant-time)). With it the prover's work on the witness and
  the masks takes no branch and no memory access that depends on them: the Gaussian sampler,
  the rejection tests, the products with secret polynomials, the modular arithmetic and the
  witness mapping, and the provers run with Arm's DIT set. The decoding, the verifier and the
  statement compiler see public data and run in variable time, and parts of the crate were not
  audited line by line (`docs/security.md`).
- **Unstable formats.** The API, the proof encoding and the transcripts may change between
  versions. Proofs are not interoperable with other implementations.
- **Standard transcripts.** Since 0.2 every proof follows the CFRG draft
  draft-irtf-cfrg-fiat-shamir-04: one SHAKE128 duplex sponge per proof, a session identifier
  that binds the argument and the context, the instance absorbed first, every prover message
  absorbed as it is sent and every challenge squeezed with a fixed length. The final round uses
  the compact flavor of draft-irtf-cfrg-sigma-protocols-04. Proofs of 0.1 do not verify under
  0.2.
- **Randomness.** `commit`, `prove` and `prove_bytes` draw a fresh seed per call from a `rand_core`
  0.10 `CryptoRng` (for example from `rand` 0.10), and are the ones to prefer. The `_with_seed`
  variants take a 32-byte seed that must be secret and uniformly random. A seed may be reused: each
  call derives its keys from the seed and all of its inputs (assuming that SHAKE128 and AES-256
  behave as pseudorandom functions). But identical calls return identical outputs: two commitments
  to the same values, or two proofs of the same statement, context and witness, are equal and
  therefore linkable. Use fresh seeds wherever multi-theorem zero-knowledge is needed and wherever
  faults can be injected (a fault that changes a challenge but not the key can reveal the witness).
- **Context binding.** Every proof takes an application `context: &[u8]` and verifies only under
  the same bytes.
- **Parameters.** The shipped parameter sets meet a root-Hermite-factor criterion
  (*δ* ≤ 1.0044, about 101 bits under core-SVP), not 128 bits. Hardness figures are
  heuristic estimates.
- **Straight-line extraction.** The extractable mode is new in 0.1.1. Its extraction argument for
  the whole toolbox is an outline, in the classical random-oracle model only. The security notes
  say which steps are proved.

The [security notes](https://github.com/etairi/jali/blob/main/docs/security.md) give the
details, including what the Fiat–Shamir proofs do and do not guarantee. The [protocol
notes](https://github.com/etairi/jali/blob/main/docs/protocol.md), the
[encodings](https://github.com/etairi/jali/blob/main/docs/encodings.md) and the [parameter
notes](https://github.com/etairi/jali/blob/main/docs/parameters.md) describe the protocol, its
transcripts and its parameters.

## Constant time

The feature `constant-time` is off by default, because it costs time: on an Apple M4 it makes
proofs 29 % to 58 % slower (the plain and the extractable proof of the example `extractable` and
the example `possession`, Arm's DIT included). Turn it on wherever someone who must not learn
the witness may measure how long the prover takes, as on a user's device or on a machine shared
with others:

```toml
jali-lnp = { version = "0.5", features = ["constant-time"] }
```

Without it the proofs are the same and the prover's time depends on the witness. It covers this crate's
provers only: those of LaBRADOR and RoKoko run in variable time in every build. The measures and
how they were checked are in the [security
notes](https://github.com/etairi/jali/blob/main/docs/security.md).

## Features

| Feature | Purpose |
| --- | --- |
| `serde` | Parameter sets from JSON (`TboxParams::from_json`) and export of statement requirements. Proofs always use the binary codec. |
| `parallel` | Rayon parallelism inside proving and verifying. Outputs do not depend on the number of threads. |
| `test-utils` | Capture and replay of sampler randomness, for tests only. |
| `constant-time` | Off by default ([constant time](#constant-time)). The measures against timing side channels that cost time: the Gaussian sampler compares every entry of its tables and decides its Bernoulli test from 128 bits of the uniform value in a fixed sequence of operations, the rejection tests compute their exponential in a fixed number of steps, products with secret polynomials take one path whatever their shape, the witness mapping chooses its path from public bounds, and the arithmetic's conditional subtractions are conditional moves on x86 and AArch64 and reductions use a reciprocal instead of a division. The provers and their parallel tasks run with Arm's DIT set, through side-channel-toolkit. Without it these run in variable time, with the same proofs. About twice the sampler's time, and 29 % to 58 % of a proof on an Apple M4 (`docs/security.md`). |
| `ctgrind` | Memcheck's constant-time check of the provers (`tests/ctgrind.rs`, run under Valgrind by `tools/ctgrind.sh` in the repository): the crate marks public what the protocols reveal by design (the challenges, the decisions of rejection sampling, the verdicts of checks, the commitments, first messages and accepted responses), so that the check fails on any other branch or memory address that depends on a witness or a seed. It passes with no report. Implies `constant-time`. Without Valgrind the marks do nothing. |
| `zeroize` | On by default. The wiping of secrets that happens by itself: on drop (coefficients, residues and transforms, sponge and PRG states, sampler buffers, the AES key schedule) and of the scratch buffers of an operation. Explicit calls of `Zeroize::zeroize` and the `Zeroizing` buffers that the API returns wipe either way. Without it proving is faster and leaves secrets in freed memory. |
| `simd` | On by default. The kernels of `jali-core` for x86-64 and AArch64, chosen at run time when the processor has the instructions and the environment variable `JALI_SCALAR` is unset: the ring products of the proofs with moduli below 2<sup>126</sup> in lanes of 32 bits, over primes below 2<sup>31</sup>/3, with AVX2 or NEON, and with AVX-512 IFMA over primes below 2<sup>51</sup> (where no more of these are needed than primes of 62 bits, at most four), those of the larger rings with AVX-512F and AVX-512DQ, and the Keccak permutation with BMI1 and BMI2 where AVX-512 is absent. The outputs are those of the scalar code, so proofs do not depend on the processor. |

`simd` and `zeroize` are the default features. None of the features changes a proof.

## Supported parameters and limits

- **Statement rings** ℤ<sub>*p*</sub>\[*X*\]/(*X*<sup>*d*′</sup> + 1): any modulus 2 ≤ *p* < 2<sup>256</sup>
  and power-of-two degrees 64 ≤ *d*′ ≤ 1024. Each constraint may have its own modulus.
- **Proof rings**: degree 64 or 128, with a modulus *q* < 2<sup>256</sup> of one or two prime
  factors ≡ 5 (mod 8). Binary, exact-norm and range proofs need a single prime. Factors below
  2<sup>64</sup> are proven prime (deterministic Miller–Rabin), and larger factors pass the
  Baillie–PSW probable-prime test, which is not a proof of primality.
- **Norms**: exact squared Euclidean (`Norm::L2Squared`), also two-sided
  (`Norm::L2SquaredRange`, min ≤ ‖**s**‖<sup>2</sup> ≤ max, for example **s** ≠ **0** with
  `min = 1`), binary, exact ℓ<sub>∞</sub> through bits (`Norm::LinfExact`), approximate
  ℓ<sub>∞</sub> (`Norm::Linf`, which a proof bounds only by the extraction bound of the
  approximate range proof), or unbounded. Bounds fit `u64`.
- **Capacities**: Gaussian width exponents up to 100, derived response bounds below
  2<sup>128</sup>, encoded proofs up to 16 MiB. Violations return errors.
- **Arithmetic** is exact, with 62-bit RNS/NTT products over up to nine primes: two at
  *q* ≈ 2<sup>40</sup>, eight or nine at *q* ≈ 2<sup>240</sup>.

## Parameter sets

| Function | Relation | Proof degree | log<sub>2</sub> *q* | Proof size |
| --- | --- | ---: | ---: | ---: |
| `params::kyber1024_d64` | **Aw** + **t** = **0** over ℤ<sub>3329</sub>\[*X*\]/(*X*<sup>256</sup> + 1), **A** ∈ *R*<sup>4×8</sup>, ‖**w**‖<sup>2</sup> ≤ 2950 | 64 | 41.14 | 21,004 B |
| `params::kyber1024_d128` | the same | 128 | 41.14 | 22,552 B |
| `params::demo_d64` | the same shape with *p* = 2<sup>32</sup> − 4607 and ‖**w**‖<sup>2</sup> ≤ 2048, the size of the Module-LWE example of LNP22 §6.2 | 64 | 60.44 | 24,772 B |
| `params::toy_d64` | a small statement with every kind of block, for tests and examples | 64 | 40.00 | 17,844 B |

The first three were derived by the parameter tool for the worst case over public data, so they
compile every instance of their shape. Their hardness criterion is *δ* ≤ 1.0044 for MLWE
and MSIS, about 101 bits under core-SVP, and the [parameter
notes](https://github.com/etairi/jali/blob/main/docs/parameters.md) give the estimates and
lattice-estimator cross-checks. Every field of a proof has a fixed width, so every proof of a
set has the size in the table (`CheckedParams::estimated_proof_bytes`).

`params::kyber1024_d64_extraction`, `kyber1024_d128_extraction`, `demo_d64_extraction` and
`toy_d64_extraction` are the extraction sets of these four, for the extractable mode.

For a new statement, export `Statement::requirements` (feature `serde`), derive a set with the
Python [parameter tool](https://github.com/etairi/jali/blob/main/tools/README.md), load it with
`TboxParams::from_json`, which checks it, and compile. The tool is not part of the crate
package.

## Performance

Indicative timings of version 0.1 from one benchmark session on an Apple M4 (4 performance and 6
efficiency cores, 16 GiB), macOS 27.0.1, rustc 1.99.0, default release profile. Each figure is the
median wall-clock time of one call over seeds 1 to 3 and five rounds (15 proofs and 45 verifications
per row), and `parallel` ran on two threads (`RAYON_NUM_THREADS=2`). The machine carried other load
(median one-minute load average 5.15), and the number of rejection-sampling restarts varies with the
seed and the statement, so single proofs can take much longer or shorter than the median.
`cargo bench -p jali-lnp --bench protocols` times the opening proof and the other protocols on
`toy_d64` at one fixed seed, and `cargo run --release -p jali-lnp --features serde --example
possession` times one proof of the example.

| Statement | Prove, 1 thread | Prove, `parallel` (2 threads) | Verify, 1 thread |
| --- | ---: | ---: | ---: |
| Opening proof (`toy_d64`) | 31.1 ms | 17.8 ms | 0.52 ms |
| Kyber-1024 shape (`kyber1024_d64`) | 284 ms | 214 ms | 126 ms |
| Kyber-1024 shape (`kyber1024_d128`) | 277 ms | 190 ms | 118 ms |
| 32-bit shape (`demo_d64`) | 420 ms | 291 ms | 155 ms |
| `lnp/examples/possession.rs` | 292 ms | 190 ms | 57.4 ms |

Verification of the compiled statements includes decoding the proof and expanding the public
matrices, and that of the opening proof includes decoding only.

Version 0.2, with the transcript of draft-irtf-cfrg-fiat-shamir-04, needs fewer instructions
than version 0.1: over seeds 1 to 100 of the Kyber-1024 shape (rustc 1.100.0, one thread, retired
instructions per call), proving took 0.73 (`kyber1024_d64`), 0.73 (`kyber1024_d128`) and 0.77
(`demo_d64`) times those of 0.1 and verifying 0.74, 0.69 and 0.74 times, and in the extractable
mode 0.79, 0.80 and 0.81 and 0.78, 0.72 and 0.79 times. Version 0.1 encoded and hashed the
derived equations at every layer, which took about a quarter of its time.

In the extractable mode of version 0.2, over the same seeds, proving took 1.49 (`kyber1024_d64`),
1.30 (`kyber1024_d128`) and 1.31 (`demo_d64`) times the plain mode's retired instructions, and
verifying 1.24, 1.18 and 1.24 times. Proving restarts a random number of times, so the prover's
ratios move with the seeds.

The kernels for AVX2 and NEON came with version 0.4.2. With them the four compiled statements of
the table take 0.66 to 0.79 of the time of 0.4.1 to prove and 0.76 to 0.85 to verify on an Apple
M4, and 0.45 to 0.58 and 0.58 to 0.67 on an AMD EPYC Milan, which has AVX2 and no AVX-512 (one
thread, the least of 6 to 12 runs, alternating with those of 0.4.1, rustc 1.100, 24 December
2026, both machines under other load).

As a crate of its own, in version 0.5.0, the protocols of the benchmark `protocols` and the
example `possession` take between 2.2 % less and 1.2 % more time than in 0.4.4, with the same
proofs, on an Intel Xeon Platinum 8581C (one pinned core of an otherwise idle machine, the median
of three interleaved rounds, rustc 1.101.0, 25 December 2026).

## Testing

Known-answer vectors of the streams, samplers, rejection decisions and codecs come from an
independent Python implementation (`kat/primitives.json`, written by `tools/kat/generate.py` in
the repository), and the parameter sets and fixtures from the Python parameter tool, whose
reference data records what the crate's checks decide. The tests compare the arithmetic with
num-bigint products, pin seeded proofs byte for byte, and check every verifier's calls on the
transcript against the IO patterns of the encodings, and CI runs Memcheck's constant-time check
of the provers. The repository's
[CONTRIBUTING.md](https://github.com/etairi/jali/blob/main/CONTRIBUTING.md) lists the checks and
the pinned values.

## Minimum Rust version

Rust 1.95 (edition 2024), which CI tests beside the latest stable Rust.

## References

- V. Lyubashevsky, N. K. Nguyen and M. Plançon. Lattice-Based Zero-Knowledge Proofs and
  Applications: Shorter, Simpler, and More General. CRYPTO 2022. Full version: Cryptology ePrint
  Archive, Paper 2022/284, revision of 14 August 2022, to which the section, figure and equation
  numbers in this crate refer.
- S. Katsumata. A New Simple Technique to Bootstrap Various Lattice Zero-Knowledge Proofs to QROM
  Secure NIZKs. CRYPTO 2021. Full version: Cryptology ePrint Archive, Paper 2021/927. (The
  extractable mode.)
- L. Ducas, A. Durmus, T. Lepoint and V. Lyubashevsky. Lattice Signatures and Bimodal Gaussians.
  CRYPTO 2013. (Bimodal rejection sampling.)
- L. Ducas, T. Lepoint, V. Lyubashevsky, P. Schwabe, G. Seiler and D. Stehlé. CRYSTALS –
  Dilithium: Digital Signatures from Module Lattices. Cryptology ePrint Archive, Report
  2017/633. (Compression with hints, as LNP22 §6.1 uses it.)
- M. Orrù and C. Yun. Fiat-Shamir Transformation. Internet-Draft
  draft-irtf-cfrg-fiat-shamir-04, Crypto Forum Research Group, 2 November 2026. (The
  transcript, its session identifiers, decodings and serializations.)
- M. Orrù and C. Yun. Sigma Proofs for Linear Relations. Internet-Draft
  draft-irtf-cfrg-sigma-protocols-04, Crypto Forum Research Group, 2 November 2026. (The compact
  flavor of the final round.)
- NIST. FIPS 203, Module-Lattice-Based Key-Encapsulation Mechanism Standard, and FIPS 204,
  Module-Lattice-Based Digital Signature Standard, 2024. (The centred binomial decoding of the
  projection matrices and the bit packing of codec C1.)

## License

Licensed under the [MIT License](LICENSE).
