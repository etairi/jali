# Changelog

## [0.5.1] - 2026-12-27

### Changed

- The decompositions read their digits through `jali-core`'s offset form for powers of two
  (`math::digits::Pow2`): the compiled code is the same on AArch64 up to the choice of two
  registers, and the pinned proofs are unchanged.
- The README has badges, the example of proofs of constraint systems that the README of `jali`
  had, which runs as a doctest, and the crate's security, measurements and tests.
- The manifest inherits its edition, Rust version, license, repository, shared dependencies
  and lints from the workspace, and names an author.

## [0.5.0] - 2026-12-26

The module `rokoko` of `jali` 0.4.4 as a crate of its own: see `jali`'s CHANGELOG for its history.
