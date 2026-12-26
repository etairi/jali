# jali-core

[![crates.io](https://img.shields.io/crates/v/jali-core.svg)](https://crates.io/crates/jali-core)
[![docs.rs](https://docs.rs/jali-core/badge.svg)](https://docs.rs/jali-core)
[![CI](https://github.com/etairi/jali/actions/workflows/ci.yml/badge.svg)](https://github.com/etairi/jali/actions/workflows/ci.yml)
![MSRV 1.95](https://img.shields.io/badge/rustc-1.95+-blue.svg)
![MIT](https://img.shields.io/badge/license-MIT-blue.svg)

The shared base of the [Jali](https://github.com/etairi/jali) proof systems `jali-lnp`,
`jali-labrador` and `jali-rokoko`:

- `math`: the rings ℤ<sub>*q*</sub>\[*X*\]/(*X*<sup>*d*</sup> + 1) for moduli up to
  2<sup>256</sup>, with exact products through residue number systems of 62-bit NTT primes, and
  vectors and matrices of their polynomials.
- `rand`: AES-256 and SHAKE128 streams, uniform, bounded and binomial samplers, the discrete
  Gaussian sampler with its rejection tests, and the challenges of LNP22.
- `codec`: canonical LSB-first integer codes.
- Internal to the proof systems, hidden from the documentation and no stable API: the duplex
  sponge and Fiat-Shamir transcript of draft-irtf-cfrg-fiat-shamir-04 over SHAKE128, the
  constant-time helpers, the wiping of secrets, threads, and the vector kernels behind the
  feature `simd` (AVX2, AVX-512, IFMA and BMI on x86-64, NEON on AArch64), the only `unsafe` code.

Part of [Jali](https://github.com/etairi/jali), Rust implementations of lattice-based proof
systems. Not audited.

```toml
[dependencies]
jali-core = "0.5"
```

## Usage

```rust
use jali_core::math::{Poly, Ring};

// R_q = Z_q[X]/(X^256 + 1) for q = 3329, the ring of Kyber.
let ring = Ring::new(3329, 256)?;
let mut x = vec![0i128; 256];
x[1] = 1;
let mut x255 = vec![0i128; 256];
x255[255] = 1;
let (x, x255) = (Poly::new(ring.clone(), x)?, Poly::new(ring.clone(), x255)?);
// X times X^255 is X^256, which is -1 in this ring.
assert_eq!(x.mul(&x255)?, Poly::constant(ring.clone(), -1));
# Ok::<(), jali_core::Error>(())
```

## Security

- **Constant time** with the feature `constant-time`, off by default: the Gaussian sampler
  compares every entry of its tables and decides its Bernoulli test in a fixed sequence of
  operations, the rejection tests compute their exponential in a fixed number of steps, the
  conditional subtractions of the arithmetic are conditional moves on x86 and AArch64, reductions
  use a reciprocal instead of a division, and the provers run with Arm's DIT set. Without it
  nothing is claimed about timing. The [security
  notes](https://github.com/etairi/jali/blob/main/docs/security.md) say what is covered and how it
  was checked.
- **Wiping.** With the feature `zeroize`, on by default, secrets are wiped on drop and the scratch
  buffers of an operation after it.
- **`unsafe` code** only in the module of kernels, compiled with the feature `simd` (on by
  default): each kernel returns what the portable code returns, which the tests check. Without
  `simd` no `unsafe` code is compiled.

## Testing

Slow references sit next to the fast code and are compared with it (the `oracle_tests`
modules), the transcripts run the CFRG draft's own vectors (`kat/ietf/`), the base Gaussian
tables are pinned to the ones a Python script computes from their definition, and every kernel
is compared with the portable code. The repository's
[CONTRIBUTING.md](https://github.com/etairi/jali/blob/main/CONTRIBUTING.md) lists the checks.

## Minimum Rust version

Rust 1.95 (edition 2024), which CI tests beside the latest stable Rust.

## License

Licensed under the [MIT License](LICENSE).
