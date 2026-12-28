# Changelog

## [0.5.2] - 2026-12-28

### Added

- `simd::project_words`, the AVX-512BW kernel of LaBRADOR's projection in 16-bit lanes, beside
  the 8-bit one: masked additions whose masks are the halves of the byte masks, tested against
  the portable update. Internal, hidden API.

## [0.5.1] - 2026-12-27

### Changed

- crypto-bigint 0.7.12 at least, the version that new dependents get: it renames `bits` and
  `bits_vartime` to `bit_width` and `bit_width_vartime`, which this crate now calls. Over seven
  LNP22 relations and eight LaBRADOR shapes it retired 0.02 % to 0.13 % fewer instructions than
  0.7.10 on an Apple M4, with the same proofs.
- `estimate::msis_delta`, the closed-form Module-SIS root Hermite factor, which `jali-lnp`'s
  parameter check and `jali-labrador`'s policy each computed on their own. Internal, hidden API.
- `math::digits`, the balanced digits that `jali-labrador` and `jali-rokoko` cut each on their
  own: one definition, with LaBRADOR's routine for any base and RoKoko's offset form for powers
  of two, which a test checks against each other. Internal, hidden API.
- The README has badges, a usage example that runs as a doctest, and the crate's security,
  testing and minimum Rust version.
- The manifest inherits its edition, Rust version, license, repository, shared dependencies
  and lints from the workspace, and names an author.

### Fixed

- The scalar tails of three AVX-512 kernels, which take the last values of a slice whose length
  is not a multiple of 8, ran in variable time: the residues of centred values modulo the IFMA
  primes (a division and a branch on the value), and those for one and for two words (a loop of
  subtractions and branches on the value). They now compute as the vectors do, through
  `ct::csub` and `ct::select`, with the same outputs. No ring of the crate reaches them, since its
  degrees are powers of two from 64 to 1024. side-channel-toolkit's `asmcheck` found them, and a
  test checks the IFMA kernel's tail against the scalar formula.

## [0.5.0] - 2026-12-26

The shared base of `jali` 0.4.4 (its modules `math`, `rand` and `codec` without the proofs'
encodings, and the internals that its proof systems share) as a crate of its own: see `jali`'s
CHANGELOG for its history.
