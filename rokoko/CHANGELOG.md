# Changelog

## [0.5.2] - 2026-12-28

The proofs and transcripts are those of 0.5.1.

### Changed

- `jali-core` 0.5.2.

### Fixed

- A constraint system takes at most $`2^{32}-1`$ matrices and $`2^{32}-1`$ terms:
  `Ccs::add_matrix` and `Ccs::add_term` refuse more with `Error::Dimension`, so that the counts
  of its digest, written in 32 bits, are exact. Its other counts and indices were already
  bounded, by $`2^{30}`$ and by `MAX_CCS_DEGREE`. Digests and proofs are unchanged.
- Docs: `rokoko.md` said that the commitment keys come from transcript squeezes. They come from
  the public-parameter seed, and only the projections and the folding and batching challenges
  come from squeezes. `encodings.md` lists the digest of a constraint system and these expanded
  seeds among the places where the drafts are not followed literally.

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
