# Changelog

## [Unreleased]

### Changed

- The policy takes the M-SIS root Hermite factor from `jali-core`, with the same values bit
  for bit (checked on 5,000,000 random inputs on AArch64 and x86-64).
- The decompositions take their digits from `jali-core` (`math::digits`), the same routine
  moved: the compiled code is unchanged on AArch64, and proofs of eight shapes equal those of
  0.5.0.
- The README has badges, a usage example that runs as a doctest, and the crate's security,
  measurements and tests.
- The manifest inherits its edition, Rust version, license, repository, shared dependencies
  and lints from the workspace, and names an author.

## [0.5.0] - 2026-12-26

The module `labrador` of `jali` 0.4.4 as a crate of its own: see `jali`'s CHANGELOG for its history.
