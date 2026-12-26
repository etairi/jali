# Contributing

Jali is research code, and changes to its protocol, transcripts or parameters need the same care
as the code that is there: say what a change does to soundness, zero-knowledge and the pinned
values, and test the edge cases, not only the comfortable middle.

## Checks

The CI workflow (`.github/workflows/ci.yml`) runs these; run them locally before a pull request.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo clippy --locked --workspace --all-targets --no-default-features -- -D warnings
RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --all-features --no-deps
cargo test --locked --workspace --all-features
cargo test --locked --workspace --exclude jali --no-default-features
cargo test --locked -p jali --no-default-features --features lnp,labrador,rokoko
cargo test --locked --workspace --release --all-features
# crypto-bigint's 32-bit limbs on a 64-bit host:
RUSTFLAGS='--cfg cpubits="32"' cargo test --locked --workspace --release --all-features
# The libraries for 32-bit and wasm targets (a check only):
cargo check --locked --workspace --target i686-unknown-linux-gnu --all-features
cargo check --locked --workspace --target wasm32-unknown-unknown --no-default-features
cargo deny check --all-features --workspace
# The static check of compiled code on Apple silicon or x86-64 Linux (needs ct-asmcheck, below):
tools/asmcheck.sh
```

`tools/asmcheck.sh` runs side-channel-toolkit's `ct-asmcheck` on probes of jali-core's
constant-time primitives (`tools/asmcheck`) and, from inside the crate, of its AVX-512 kernels, in
a copy of the tree, so that the probes inside the crate never enter a commit. Install the checker
with `cargo install --locked side-channel-toolkit --version =0.2.7 --features asmcheck --bin
ct-asmcheck`.

`cargo docs` builds the API documentation with the KaTeX header, as docs.rs does. Set
`RAYON_NUM_THREADS` to limit the threads of the `parallel` feature; outputs do not depend on it.

## Slow tests

Twenty-five tests are ignored in ordinary runs, and `.github/workflows/slow.yml` runs them nightly
over the whole workspace. They are the seven proofs of `lnp/tests/tag_preimage.rs` in its forms, the
dense maps of every block combination (`lnp/tests/block_combinations.rs`), the extended NTT oracle
(`ntt_ten_thousand_pairs_per_prime`), the Gaussian sampler against its reference on 100,000
coefficients per width, the timings of both modes of the extractable toolbox, the searches that
report LNP22's seeds and parameter shapes, LaBRADOR's test that every changed byte of a proof is
refused and its measurement of the challenge filter over a million draws, RoKoko's whole proofs at
2<sup>24</sup> and 2<sup>26</sup> coefficients with its benchmarks and speed probes, and one example
of `jali-lnp`'s README. Each takes up to minutes in a release build.

```sh
cargo test --locked --workspace --release --all-features -- --ignored
cargo test --locked --release -p jali-lnp --all-features --test tag_preimage -- \
  --ignored tag_preimage_proof_degree_128
```

## Oracles and known-answer vectors

Several modules keep a slow reference implementation next to the fast one and test that both give
the same outputs and read the same bytes (the `oracle_tests` and `*_tests` modules under each
crate's `src/`). `lnp/tests/arithmetic.rs` compares the RNS arithmetic with num-bigint schoolbook
products. `lnp/kat/primitives.json` holds known-answer vectors written by an independent Python
implementation of the streams, samplers, rejection decisions and codecs (`tools/kat/generate.py`); a
larger run of the rejection oracle is

```sh
python3 tools/kat/generate.py --count 100000 --output primitives-100k.json
# The tests run in lnp/, so the path is absolute.
JALI_KAT_PATH="$PWD/primitives-100k.json" cargo test --locked --release -p jali-lnp \
  --test primitives fixed_point_rejection_matches_300_bit_mpmath_including_boundaries
```

## Pinned values

`lnp/src/golden_tests.rs` pins the parameter transcripts, scheme fingerprints, opening proofs and
ring arithmetic; `lnp/tests/statement.rs`, `lnp/tests/threads.rs` and `lnp/tests/param_sets.rs`
pin seeded proofs; `core/src/rand/gauss/table_tests.rs` pins the base Gaussian tables, which only
`tools/kat/half_gaussian_cdf.py` writes. A change to any of them changes what verifiers accept
or what a seed produces, so update a pin only with the change that explains it. A change to how
proof randomness is read (the sampler, the challenge derivation) also changes the version of the
key labels `abdlop/opening-proof` and `tbox/proof`
([security notes](docs/security.md#randomness-and-seeds)). Every parameter field enters the
transcript, the `estimator` string included, so parameter metadata changes the pins too.

The transcripts follow draft-irtf-cfrg-fiat-shamir-04: `core/src/fiat_shamir/tests.rs` runs the
draft's SHAKE128 vectors (`core/kat/ietf/`), and `lnp/src/tbox/io_pattern_tests.rs` records every
verifier's calls on the sponge and checks them against the IO patterns of `docs/encodings.md`. A
change to what a proof absorbs or squeezes, or to a codec, changes the transcript version or the
codec version in the tags (`V02`, `C1`) and the IO pattern tests with it.

## Benchmarks

```sh
cargo bench -p jali-lnp --bench arithmetic
cargo bench -p jali-lnp --bench protocols
cargo run --release -p jali-lnp --features serde --example possession
```

The protocol benchmarks use fixed seeds and so measure one restart path; they do not estimate
mean rejection counts. For comparisons on a loaded machine, retired instructions are steadier
than wall time.

## Parameter tool

The Python tools under `tools/` have their own tests and regeneration checks; see
[tools/README.md](tools/README.md). A change to the crate's parameter checks needs
`python3 tools/params/rust_reference.py` to record Rust's decisions again, and a change to the
tool needs `python3 tools/params/lnp_params.py regenerate`.

## Releases

Each crate has its own version and `CHANGELOG.md`, and a release of it is the push of its tag:
`jali-core-vX.Y.Z`, `jali-lnp-vX.Y.Z`, `jali-labrador-vX.Y.Z` and `jali-rokoko-vX.Y.Z` for the
base and the proof systems, `jali-vX.Y.Z` for the crate `jali`.
[`.github/workflows/release.yml`](.github/workflows/release.yml) publishes the crate to crates.io
through trusted publishing, with no token in the repository, once it has checked that the
crate's `Cargo.toml` has the version, that its `CHANGELOG.md` has the entry
`## [X.Y.Z] - YYYY-MM-DD` dated the day of publication in UTC, that the commit is on `main` with
CI passed on it, and that no version of the crate went out earlier that day in Pacific time.

The crates pin one another exactly (`[workspace.dependencies]` in the root `Cargo.toml`), so a
change in `jali-core` that another crate uses needs a new version of every crate on `main` before
CI's package job passes (a crate's package builds against the others at the versions it asks for,
and a version already on crates.io is the published one), and the release goes out in order:

```sh
git tag jali-core-vX.Y.Z && git push origin jali-core-vX.Y.Z
# once it is on crates.io, at most two tags at a time:
git tag jali-lnp-vX.Y.Z && git tag jali-labrador-vX.Y.Z
git push origin jali-lnp-vX.Y.Z jali-labrador-vX.Y.Z
git tag jali-rokoko-vX.Y.Z && git push origin jali-rokoko-vX.Y.Z
# once the three are on crates.io:
git tag jali-vX.Y.Z && git push origin jali-vX.Y.Z
```

Before the tags: the version and the dated `CHANGELOG.md` entry of each crate on `main`, CI and
the slow tests passed on that commit, and the newest `side-channel-toolkit` on crates.io in the
lock file.
