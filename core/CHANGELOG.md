# Changelog

## [Unreleased]

### Changed

- `estimate::msis_delta`, the closed-form Module-SIS root Hermite factor, which `jali-lnp`'s
  parameter check and `jali-labrador`'s policy each computed on their own. Internal, hidden API.
- `math::digits`, the balanced digits that `jali-labrador` and `jali-rokoko` cut each on their
  own: one definition, with LaBRADOR's routine for any base and RoKoko's offset form for powers
  of two, which a test checks against each other. Internal, hidden API.
- The README has badges, a usage example that runs as a doctest, and the crate's security,
  testing and minimum Rust version.
- The manifest inherits its edition, Rust version, license, repository, shared dependencies
  and lints from the workspace, and names an author.

## [0.5.0] - 2026-12-26

The shared base of `jali` 0.4.4 (its modules `math`, `rand` and `codec` without the proofs'
encodings, and the internals that its proof systems share) as a crate of its own: see `jali`'s
CHANGELOG for its history.
