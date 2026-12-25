# Jali

Jali is a Rust library for lattice-based zero-knowledge proofs. It implements the proof system
of Lyubashevsky, Nguyen and Plançon (LNP22): ABDLOP commitments with compressed opening proofs,
proofs of quadratic relations with automorphisms, evaluation proofs, and the combined protocol
with binary, exact Euclidean-norm and approximate range proofs. On top of it, a statement
compiler turns relations over other polynomial rings and moduli into those proofs: named
variables with norm bounds, degree lowering, modulus lifting with carries, constraints modulo
several moduli, ℓ<sub>∞</sub> bounds and subring variables. An optional straight-line
extractable mode adds Katsumata's transform, so that an extractor holding a trapdoor recovers the
witness from a single proof, without rewinding. A separate module implements LaBRADOR (Beullens
and Seiler), a succinct proof system for dot-product constraints, and another RoKoko (Klooß,
Lai, Nguyen, Osadnik and Tucci): proofs of customizable constraint systems, which express any NP
relation (R1CS, Plonkish, AIR), of about 114 KB, on a polynomial commitment that is a part of
them. Neither is zero knowledge.

## Status

Jali is research code, version 0.4.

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
- **Randomness.** `commit`, `prove` and `prove_bytes` draw a fresh seed per call from a
  `rand_core` 0.10 `CryptoRng` (for example from `rand` 0.10); prefer them. The `_with_seed`
  variants take a 32-byte seed that must be secret and uniformly random. A seed may be reused:
  each call derives its keys from the seed and all of its inputs (assuming that SHAKE128 and
  AES-256 behave as pseudorandom functions). But identical calls return identical outputs: two
  commitments to the same values, or two proofs of the same statement, context and witness, are
  equal and therefore linkable. Use fresh seeds wherever multi-theorem zero-knowledge is needed
  and wherever faults can be injected (a fault that changes a challenge but not the key can
  reveal the witness).
- **Context binding.** Every proof takes an application `context: &[u8]` and verifies only under
  the same bytes.
- **Parameters.** The shipped parameter sets meet a root-Hermite-factor criterion
  (*δ* ≤ 1.0044, about 101 bits under core-SVP), not 128 bits. Hardness figures are
  heuristic estimates.
- **Straight-line extraction.** The extractable mode is new in 0.1.1. Its extraction argument for
  the whole toolbox is an outline, in the classical random-oracle model only. The security notes
  say which steps are proved.

The [security notes](https://github.com/etairi/jali/blob/main/docs/security.md) give the
details, including what the Fiat–Shamir proofs do and do not guarantee.

## Installation

Jali is on [crates.io](https://crates.io/crates/jali). It needs Rust 1.95 or later (edition
2024). This crate, `jali`, gathers the proof systems under one set of paths, each behind its
feature. Each system is also a crate of its own on the shared base
[`jali-core`](https://crates.io/crates/jali-core):
[`jali-lnp`](https://crates.io/crates/jali-lnp) for LNP22 and its statement compiler,
[`jali-labrador`](https://crates.io/crates/jali-labrador) and
[`jali-rokoko`](https://crates.io/crates/jali-rokoko). A dependent that uses one system can
depend on its crate alone, which has the same modules under its own name.

```toml
[dependencies]
jali = { version = "0.4", features = ["serde"] }
```

The crates forbid `unsafe` code and have no C dependencies. The exception is the `simd` feature,
on by default, on x86-64 and AArch64: its one module of kernels, in `jali-core`, calls
intrinsics and processor-specific functions in `unsafe` blocks, and the rest of the crates still
deny `unsafe` code there. Without default features no `unsafe` code is compiled at all.

## Quick start

Commit to two vectors of polynomials and prove knowledge of an opening. The fixed seeds keep the
example reproducible; applications use `commit` and `prove` with a `rand_core` 0.10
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

## Proving a statement

A `statement::Statement` declares named variables with norm bounds over a statement ring and
adds constraints built from affine and quadratic forms. `compile` checks the statement against a
parameter set and returns a `Compiled` statement that proves and verifies. This example proves
knowledge of a short **w** with **Aw** + **t** = **0** over
ℤ<sub>3329</sub>\[*X*\]/(*X*<sup>256</sup> + 1), with **A** of size 4 × 8 and ‖**w**‖<sup>2</sup> ≤ 2950,
the shape of a Kyber-1024 key pair, for which the crate ships parameters.

```rust
use jali::{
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
statement degree may exceed the proof degree (64 or 128); the compiler lowers it. For a
statement of a new shape, `Statement::requirements` exports what a parameter search needs; see
[parameter sets](#parameter-sets).
[`examples/possession.rs`](https://github.com/etairi/jali/blob/main/lnp/examples/possession.rs)
proves a quadratic relation modulo 13, lowered from degree 128 to 64, with a committed carry and
its own parameter set:

```sh
cargo run --release -p jali-lnp --features serde --example possession
```

## Straight-line extraction

A plain proof is a Fiat–Shamir proof, whose knowledge extractor rewinds the prover. The
extractable mode applies Katsumata's transform: beside the final opening proof it commits to the
witness with an extractable linear homomorphic commitment, whose key is a random-oracle output on
the statement and the context. An extractor that programs that oracle with a trapdoored key
decrypts the responses to other challenges from one proof and recovers the witness without
rewinding, as protocols that simulate provers straight-line need. Each parameter set takes an
extraction set, which fixes the commitment's rank and modulus:

```rust,ignore
let extraction = jali::params::kyber1024_d64_extraction();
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

## Proofs of NP statements with RoKoko

The module `rokoko` proves that a witness satisfies a customizable constraint system over
Z<sub>q</sub>, q = 2<sup>50</sup> - 2687: matrices M<sub>j</sub> and terms (c<sub>i</sub>,
S<sub>i</sub>) such that Σ<sub>i</sub> c<sub>i</sub> ∘<sub>j∈S<sub>i</sub></sub> M<sub>j</sub>z = 0
for z = (1, x, w). R1CS, Plonkish and AIR constraints are instances, so any NP relation can be
proven once arithmetized over Z<sub>q</sub>: `Ccs::r1cs`, `Ccs::air` and `Ccs::plonkish` build
the systems of these descriptions. The proof commits to the witness with RoKoko's
polynomial commitment, a sumcheck front end reduces the statement to one evaluation of it, and
the evaluation proof proves that evaluation. Proofs are about 114 KB, and the verifier's time
is linear in the number of matrix entries. They are not zero knowledge.

```rust
use jali::{Error, rokoko::{Ccs, Prover, PublicParams, Size, verify_ccs}};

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

The [RoKoko notes](https://github.com/etairi/jali/blob/main/docs/rokoko.md#proofs-of-constraint-systems)
describe the protocol, its encoding and its soundness.

## Constant time

The feature `constant-time` is off by default, because it costs time: on an Apple M4 it makes
proofs 29 % to 58 % slower (the plain and the extractable proof of the example `extractable` and
the example `possession`, Arm's DIT included). Turn it on wherever someone who must not learn
the witness may measure how long the prover takes, as on a user's device or on a machine shared
with others:

```toml
jali = { version = "0.4", features = ["constant-time"] }
```

Without it the proofs are the same and the prover's time depends on the witness. It does not
cover LaBRADOR and RoKoko, whose provers run in variable time in every build. The measures and
how they were checked are in the [security
notes](https://github.com/etairi/jali/blob/main/docs/security.md).

## Features

| Feature | Purpose |
| --- | --- |
| `lnp` | On by default. LNP22 and its statement compiler: the modules `abdlop`, `dcompress`, `lin`, `lnp`, `params`, `quad`, `quad_eval`, `quad_many`, `statement`, `tbox` and `codec::proof`. |
| `labrador` | On by default. The module `labrador`. |
| `rokoko` | On by default. The module `rokoko`. |
| `serde` | Parameter sets from JSON (`TboxParams::from_json`) and export of statement requirements. Proofs always use the binary codec. |
| `parallel` | Rayon parallelism inside proving and verifying. Outputs do not depend on the number of threads. |
| `test-utils` | Capture and replay of sampler randomness, for tests only. |
| `constant-time` | Off by default ([constant time](#constant-time)). The measures against timing side channels that cost time: the Gaussian sampler compares every entry of its tables and decides its Bernoulli test from 128 bits of the uniform value in a fixed sequence of operations, the rejection tests compute their exponential in a fixed number of steps, products with secret polynomials take one path whatever their shape, the witness mapping chooses its path from public bounds, and the arithmetic's conditional subtractions are conditional moves on x86 and AArch64 and reductions use a reciprocal instead of a division. The provers and their parallel tasks run with Arm's DIT set, through side-channel-toolkit. Without it these run in variable time, with the same proofs. LaBRADOR and RoKoko are not covered: their provers run in variable time in every build. About twice the sampler's time, and 29 % to 58 % of a proof on an Apple M4 (`docs/security.md`). |
| `ctgrind` | Memcheck's constant-time check of the provers (`lnp/tests/ctgrind.rs`, run under Valgrind by `tools/ctgrind.sh`): the crate marks public what the protocols reveal by design (the challenges, the decisions of rejection sampling, the verdicts of checks, the commitments, first messages and accepted responses), so that the check fails on any other branch or memory address that depends on a witness or a seed. It passes with no report. Implies `constant-time`. Without Valgrind the marks do nothing. |
| `zeroize` | On by default. The wiping of secrets that happens by itself: on drop (coefficients, residues and transforms, sponge and PRG states, sampler buffers, the AES key schedule through the `zeroize` features of `aes` and `ctr`) and of the scratch buffers of an operation. Explicit calls of `Zeroize::zeroize` and the `Zeroizing` buffers that the API returns wipe either way. Without it proving is faster and leaves secrets in freed memory. |
| `simd` | On by default. Kernels for x86-64 and AArch64, chosen at run time when the processor has the instructions and the environment variable `JALI_SCALAR` is unset. The products of the rings of the LNP22 proofs with moduli below 2<sup>126</sup> and of every LaBRADOR ring run in lanes of 32 bits, over primes below 2<sup>31</sup>/3, with AVX2 or NEON, and with AVX-512 IFMA over primes below 2<sup>51</sup> (in LNP22 rings where no more of these are needed than primes of 62 bits, at most four). Those of the larger rings, and LaBRADOR's operations by coefficient, run with AVX-512F and AVX-512DQ, LaBRADOR's projection with AVX-512BW or AVX2, its column sums with AVX2, and the Keccak permutation with BMI1 and BMI2 where AVX-512 is absent. The outputs are those of the scalar code, so proofs do not depend on the processor. On other targets, and on processors without the instructions, the scalar code runs, except for the Keccak permutation, which the `keccak` crate then chooses itself (the SHA3 instructions on AArch64, BMI1 and BMI2 or AVX-512 on x86-64), with or without this feature and `JALI_SCALAR`. RoKoko's transforms, products, sums of products and folds run with AVX-512 IFMA, and its projections with AVX-512F or NEON. |

Each proof system is a crate of its own on the shared base, and this crate builds only those its
features name. A dependent that turns off the default features names the systems it uses, for
example
`default-features = false, features = ["lnp", "simd"]` for LNP22 alone with the kernels.

`simd` and `zeroize` are the default features. None of the features changes a proof.

## Supported parameters and limits

- **Statement rings** ℤ<sub>*p*</sub>\[*X*\]/(*X*<sup>*d*′</sup> + 1): any modulus 2 ≤ *p* < 2<sup>256</sup>
  and power-of-two degrees 64 ≤ *d*′ ≤ 1024. Each constraint may have its own modulus.
- **Proof rings**: degree 64 or 128, with a modulus *q* < 2<sup>256</sup> of one or two prime
  factors ≡ 5 (mod 8). Binary, exact-norm and range proofs need a single prime. Factors below
  2<sup>64</sup> are proven prime (deterministic Miller–Rabin); larger factors pass the Baillie–PSW
  probable-prime test, which is not a proof of primality.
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
and MSIS, about 101 bits under core-SVP; the [parameter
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
per row); `parallel` ran on two threads (`RAYON_NUM_THREADS=2`). The machine carried other load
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
matrices; that of the opening proof includes decoding only.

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
M4, and 0.45 to 0.58 and 0.58 to 0.67 on an AMD EPYC Milan, which has AVX2 and no AVX-512.
LaBRADOR's proofs take 0.47 to 0.52 and 0.46 to 0.55 on the M4, and 0.16 to 0.21 and 0.20 to 0.26
on the EPYC (one thread, the least of 6 to 12 runs, alternating with those of 0.4.1, rustc 1.100,
24 December 2026, both machines under other load).

RoKoko's evaluation proof, which its proofs of constraint systems run on (`docs/rokoko.md`), against
the authors' implementation from 2<sup>22</sup> to 2<sup>30</sup> coefficients on an Intel Xeon
Platinum 8581C with AVX-512 IFMA (medians of three runs): committing takes 0.57 to 0.91 of its time,
proving 0.84 to 1.11 (its time counting a check of its claims, 4 ms to 1 s, and 0.96 to 1.14 without
it), verifying 0.94 to 1.15 (its time counting its decoding of the proof), with 38 to 61 % of its
memory. On an Apple M4, from 2<sup>22</sup> to 2<sup>26</sup> coefficients: 0.59 to 0.63 to commit,
0.25 to 0.42 to prove and 0.31 to 0.34 to verify. One thread, alternating runs, 24 December 2026. A
proof of an R1CS of 2<sup>20</sup> constraints at the smallest set took 0.34 to 0.44 s to prove and
70 ms to verify on the M4, with 113,635 bytes, and one of 2<sup>28</sup> constraints at the largest
set 198 s and 31 s on the Xeon, with 119,900 bytes and 42.7 GB of memory (one thread, 25 December
2026). The verifier's time is mostly the evaluation of the system's entries, five per constraint
here.

## Documentation

- [Protocol and statement compiler](https://github.com/etairi/jali/blob/main/docs/protocol.md)
- [Encodings, transcripts and key
  derivation](https://github.com/etairi/jali/blob/main/docs/encodings.md)
- [Parameters](https://github.com/etairi/jali/blob/main/docs/parameters.md)
- [LaBRADOR](https://github.com/etairi/jali/blob/main/docs/labrador.md)
- [RoKoko](https://github.com/etairi/jali/blob/main/docs/rokoko.md)
- [Security notes](https://github.com/etairi/jali/blob/main/docs/security.md)
- [Parameter tool](https://github.com/etairi/jali/blob/main/tools/README.md)
- [Contributing: tests, oracles and
  benchmarks](https://github.com/etairi/jali/blob/main/CONTRIBUTING.md)

The API documentation writes formulas as KaTeX. `cargo doc` leaves them readable as LaTeX;
`cargo docs` builds the documentation with the KaTeX header in `docs/katex-header.html`, as
docs.rs does.

## References

- V. Lyubashevsky, N. K. Nguyen and M. Plançon. Lattice-Based Zero-Knowledge Proofs and
  Applications: Shorter, Simpler, and More General. CRYPTO 2022. Full version: Cryptology ePrint
  Archive, Paper 2022/284, revision of 14 August 2022, to which the section, figure and equation
  numbers in this crate refer.
- W. Beullens and G. Seiler. LaBRADOR: Compact Proofs for R1CS from Module-SIS. CRYPTO 2023.
  Cryptology ePrint Archive, Paper 2022/1341. (The `labrador` module.)
- M. Klooß, R. W. F. Lai, N. K. Nguyen, M. Osadnik and L. Tucci. RoKoko: Lattice-based Succinct
  Arguments, a Committed Refinement. Cryptology ePrint Archive, Paper 2026/575. (The `rokoko`
  module.)
- S. Setty, J. Thaler and R. Wahby. Customizable Constraint Systems for Succinct Arguments.
  Cryptology ePrint Archive, Paper 2023/552. (The constraint systems of `rokoko` and the front end
  of their proofs.)
- S. Setty. Spartan: Efficient and General-Purpose zkSNARKs without Trusted Setup. CRYPTO 2020.
  Cryptology ePrint Archive, Paper 2019/550.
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

MIT; see [LICENSE](https://github.com/etairi/jali/blob/main/LICENSE).
