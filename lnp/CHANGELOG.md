# Changelog

## [0.5.2] - 2026-12-28

The proofs and transcripts are those of 0.5.1.

### Changed

- `jali-core` 0.5.2, which adds a kernel that this crate does not use.

## [0.5.1] - 2026-12-27

### Changed

- crypto-bigint 0.7.12 at least, the version that new dependents get: it renames `bits` and
  `bits_vartime` to `bit_width` and `bit_width_vartime`, which this crate now calls. Over seven
  LNP22 relations and eight LaBRADOR shapes it retired 0.02 % to 0.13 % fewer instructions than
  0.7.10 on an Apple M4, with the same proofs.
- The parameter check takes the M-SIS root Hermite factor from `jali-core`, with the same
  values bit for bit (checked on 5,000,000 random inputs on AArch64 and x86-64).
- The README is the guide to LNP22 that the README of `jali` used to be, with badges: the usage,
  the statement compiler, straight-line extraction, security, constant time, the features, the
  parameter sets, the measurements and the tests. Its examples run as doctests.
- The manifest inherits its edition, Rust version, license, repository, shared dependencies
  and lints from the workspace, and names an author.

## [0.5.0] - 2026-12-26

LNP22 and its statement compiler, the modules of `jali` 0.4.4 of that name, as a crate of its own: see `jali`'s CHANGELOG for their history.
