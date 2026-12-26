# Changelog

## [0.5.1] - 2026-12-27

### Changed

- The policy takes the M-SIS root Hermite factor from `jali-core`, with the same values bit
  for bit (checked on 5,000,000 random inputs on AArch64 and x86-64).
- The decompositions take their digits from `jali-core` (`math::digits`), the same routine
  moved: the compiled code is unchanged on AArch64, and proofs of eight shapes equal those of
  0.5.0.
- The documented error of a level is about 2<sup>−124.3</sup> instead of 2<sup>−124.5</sup>:
  the share of challenge draws that the operator-norm filter accepts is measured over a million
  draws (1 in 5.907, against 1 in 5.77 from 300 challenges), and the projection term is the
  2<sup>−126.89</sup> of a vector of Wang and Xiang (LEASH, ePrint 2026/2898, §3.3) instead of
  the paper's 2<sup>−128</sup>, whose lemma the notes now call a heuristic. The proofs are the
  same.
- Tests: the all-one witness of LEASH §3.1 proves at 7 and at 512 polynomials per vector, and a
  slow test measures the challenge filter over a million draws.
- The README has badges, a usage example that runs as a doctest, and the crate's security,
  measurements and tests.
- The manifest inherits its edition, Rust version, license, repository, shared dependencies
  and lints from the workspace, and names an author.

## [0.5.0] - 2026-12-26

The module `labrador` of `jali` 0.4.4 as a crate of its own: see `jali`'s CHANGELOG for its history.
