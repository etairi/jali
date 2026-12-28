# Changelog

## [0.5.2] - 2026-12-28

The proofs and transcripts are those of 0.5.1: seeded proofs of 35 statements over five moduli
from 2<sup>32</sup> to 2<sup>61</sup>, and of two statements of 8 vectors of 720 and of 3568
polynomials modulo 2<sup>32</sup> − 99, have the same lengths and 64-bit FNV-1a digests on
AArch64 and on x86-64 with AVX-512, and the statements that 0.5.1 refuses are refused with the
same errors.

### Added

- `PublicMatrix`, a public matrix of polynomials with the transforms of its entries, computed
  once, and `Constraint::matrix_row`, a term of scale times a range of a row of such a matrix.
  The term is absorbed into the transcript as the coefficients it stands for, so a statement
  built with it has the transcript and the proofs of the same statement built with
  `Constraint::linear`, while the products take the matrix's transforms instead of transforming
  the coefficients in every proof and verification. Statements that share public matrices, such
  as commitment keys, also no longer need a copy of their rows.
- `Prepared`, LaBRADOR's own public matrices for one ring and public seed kept transformed across
  proofs and verifications: each stream is read and transformed once, as far as a proof needs
  it. `Prepared::prove` and `Prepared::verify` give the proofs and decisions of `prove` and
  `verify` with the same seed.

### Changed

- The prover checks the statement's constraints while its first level aggregates them, from
  the same transforms of their polynomials, instead of transforming every polynomial of the
  statement a second time for the check. A witness that fails a constraint is still refused
  with `Error::Witness`, also when another error would come first.
- The planner's estimate of the bits of the Gaussian code takes its parameters side by side in
  SIMD lanes, in one pass over the values, with the same sums bit for bit, the bits of the
  parameters from 8 on once for each block of 256 values, and the root Hermite factors of the
  block sizes that it tests come from a table.
- The projection of witnesses whose coefficients are at most 2047 in magnitude runs in 16-bit
  lanes, with the AVX-512BW kernel of `jali-core` where it runs, and the 8-bit lanes take those
  up to 63, where they are faster, instead of 127.
- Where both run, a ring takes the 32-bit lanes of AVX2 instead of AVX-512 IFMA unless they need
  more than 5/3 as many primes.
- On one core of a Xeon Platinum 8581C, proving the statement of 8 vectors of 720 polynomials
  (4.6 million coefficients in its linear terms) takes 0.289 s instead of 0.426 s, and 0.262 s
  with the rows of its public matrices as `Constraint::matrix_row` terms and a `Prepared` that
  earlier proofs filled. Verifying it takes 0.169 s instead of 0.185 s, and 0.152 s. With 3568
  polynomials: 0.922 s instead of 1.210 s and 0.830 s, verifying 0.635 s instead of 0.651 s and
  0.574 s (medians of the second and third of three proofs in one process). Absorbing the
  statement into the transcript takes 52 ms and 270 ms of each.

### Fixed

- The statement's encoding in the transcript writes its counts, indices and lengths in 32 bits
  after a check, and a statement that would need more is refused with `Error::Dimension`,
  instead of having them written modulo $`2^{32}`$, where the encoding would no longer parse
  uniquely. Only a statement with a count, an index or a length of at least $`2^{32}`$ is
  affected, and no proof changes.
- Docs: the departures from the paper said that the paper's formula gives 4 lifted polynomials
  for $`q=2^{32}-99`$. It gives 5, as Jali does. 4 comes from rounding $`\log q`$ up to 32.
- Docs: `encodings.md` lists, among the places where the drafts are not followed literally, the
  projection matrices and amortization challenges that AES-256 in counter mode expands from
  squeezed seeds, and the heuristic that they rest on.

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
