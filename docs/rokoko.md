# RoKoko

The crate `jali-rokoko` (the module `jali::rokoko`) implements RoKoko (Klooß, Lai, Nguyen, Osadnik
and Tucci, "RoKoko: Lattice-based Succinct Arguments, a Committed Refinement", ePrint 2026/575):
proofs of customizable constraint systems, which express any NP relation
([Proofs of constraint systems](#proofs-of-constraint-systems)), on RoKoko's polynomial
commitment with the parameter sets of the authors' implementation
(`github.com/lattice-arguments/rokoko`, commit `b2a29ce`, called the reference below). The
commitment and its evaluation proofs are a part of these proofs: the crate does not export
them. The code is written from the
paper and from notes on the reference's behaviour, not translated from it. This note describes
the protocols as implemented, their transcripts and encodings, their security notes, where they
depart from the paper and the reference, and their measurements.

**Not zero knowledge, and the commitment does not hide.** The paper claims neither. The
commitment and the proof reveal information about the polynomial, and a proof of a constraint
system about its witness. Use them where these may leak, or under a zero-knowledge layer. The code
runs in variable time.

## Relation

A polynomial is a matrix $`P\in\mathcal R_q^{h\times w}`$ over
$`\mathcal R_q=\mathbb Z_q[X]/(X^{128}+1)`$, $`q=2^{50}-2687`$, whose coefficients are below
$`2^{30}`$ in magnitude, given by its $`128hw`$ coefficients (element $`(i,j)`$ at
`[(j * h + i) * 128..]`). Its evaluation at
$`(x_{in},x_{out})\in\mathcal R_q^{\log_2h}\times\mathcal R_q^{\log_2w}`$ is
$`t=\mathrm{tensor}(x_{in})^TP\,\mathrm{tensor}(x_{out})`$, with
$`\mathrm{tensor}(x)=\bigotimes_i(1-x_i,x_i)`$ and the first layer the most significant bit of
the index. Inside the crate, `Prover::commit` commits to $`P`$, `Prover::prove` proves $`t`$ at a
point, and `verify` checks the proof against the commitment, which the proofs of constraint
systems call.

What is committed is the matrix $`W\in\mathcal R_q^{2h\times w}`$ of the two digits of $`P`$ in base
$`B=2^{16}`$ (row $`2i+d`$ holds digit $`d`$ of row $`i`$), and the first round opens $`W`$ at
$`(x_{in}\|s,x_{out})`$ with the digit layer $`s=B/(B+1)`$, where the value is $`t/(B+1)`$.

## Arithmetic

$`X^{128}+1`$ splits modulo $`q`$ into 64 quadratic factors ($`v_2(q-1)=7`$). An element is held in
its 64 slots, each in $`\mathbb F=\mathbb Z_q[Y]/(Y^2-3)`$: slot $`j`$ is the residue modulo
$`X^2-\psi_j`$ with $`\psi_j=\zeta^{2\,\mathrm{brv}_6(j)+1}`$, $`\zeta=3^{(q-1)/128}`$, mapped to
$`\mathbb F`$ by $`X\mapsto\mu_jY`$ with $`3\mu_j^2=\psi_j`$. The conjugation $`X\mapsto X^{-1}`$
reverses the slots, and it fixes the diagonal copy of $`\mathbb F`$ in which the verifier's field
challenges live. The transforms between coefficients and slots, the products, the multiply and
accumulate, the folds and the decompositions have AVX-512 IFMA kernels, and the ternary
projections AVX-512F and NEON kernels (feature `simd`). Every kernel returns the scalar code's
residues, so proofs do not depend on the processor.

## Commitments

Row $`j`$ of the key for vectors of length $`2^m`$ is the tensor
$`\bigotimes_{t<m}(1-a_{j,t},a_{j,t})`$ of the last $`m`$ of 20 uniform ring elements per row (16
rows), drawn from the public-parameter seed by AES-256 in counter mode (the row-tensor vSIS keys of the
paper). A verifier evaluates the multilinear extension of a key row from its layers, a prover expands
the rows it needs once and keeps them (`Prover`). The basic commitment of $`W`$ is $`Y=FW`$ for the
first `rank` key rows $`F`$. A recursive commitment decomposes its input rows into digit planes,
commits the planes with a key and commits that commitment in turn (the paper's Fig. 1). The root of
the first round's tree is the commitment. The prover keeps the polynomial itself, not $`W`$ in
slots: the digits are cut and transformed where they are read, for $`FW`$ and twice in the proof.

## Rounds

A set is a chain of rounds taken from the reference (`src/rokoko/params.rs`): heights, widths, ranks,
decomposition bases, projection ratios, tree shapes and norm bounds. Each round, for its witness
$`W`$ and its openings:

1. Opens: $`T=\ell^TW`$ for the openings' inner tensors $`\ell`$, committed as a tree.
2. Projects ($`J\in\{-1,0,1\}^{256\times256\rho}`$, $`P(0)=1/2`$, from AES streams keyed by a
   transcript squeeze): the coarse image $`(I\otimes J)W`$ of ring elements, or the fine image of
   coefficients with its constant-term tree and two batched rows (the paper's §5).
3. Folds: $`z=Wc`$ for challenges $`c_k`$ of weight 22, ternary, with operator norm at most 9.8.
4. Decomposes $`z`$ and pastes it with the trees into the next witness $`\hat w`$, laid out in blocks
   of powers of two as the reference does, and commits to it.
5. Sends the norm claims, batches all linear checks with field challenges into one table $`A`$,
   and runs a sumcheck over $`\langle A+\sigma(\hat w),\hat w\rangle`$ plus the innermost part,
   sending $`c_0,c_2,c_3`$ per variable ($`c_1`$ follows from the claim).

The sumcheck's point is the next round's opening. The last round sends its witness in a Gaussian
code and the verifier checks it directly: norms, the commitment, the opening and the projection.

## Proofs of constraint systems

`Prover::prove_ccs` proves that a witness satisfies a customizable constraint system (CCS, Setty,
Thaler and Wahby, "Customizable constraint systems for succinct arguments", ePrint 2023/552), and
`verify_ccs` checks the proof. A CCS over $`\mathbb Z_q`$ has matrices
$`M_0,\dots,M_{t-1}\in\mathbb Z_q^{m\times n}`$ and terms $`(c_i,S_i)`$, a coefficient and a
multiset of at most 16 matrix indices each. A public input $`x\in\mathbb Z_q^\ell`$ and a witness
$`w`$ satisfy it if $`z=(1,x,w)`$ gives $`\sum_ic_i\bigcirc_{j\in S_i}M_jz=0`$, the products taken
entry by entry. R1CS ($`Az\circ Bz=Cz`$, `Ccs::r1cs`), Plonkish and AIR constraints are instances,
as the cited paper shows, so any NP relation can be proven after an arithmetization over
$`\mathbb Z_q`$. Constructors build the systems of the usual descriptions:

- `Ccs::r1cs` from the matrices $`A,B,C`$: the terms $`(1,\{A,B\})`$ and $`(-1,\{C\})`$.
- `Ccs::air` from a trace of `steps` rows of `width` registers (the witness, by rows), transition
  polynomials in the registers of a row and of the next one (variables $`j`$ and
  $`\mathit{width}+j`$), and boundary cells, which the public inputs fix. Each transition
  polynomial gets its own block of rows, with one selection matrix per variable it uses and one
  for its constants, and the boundary one row each: $`|f|(\mathit{steps}-1)+|C|`$ rows.
- `Ccs::plonkish` from gates over cells: each row wires its cells to entries of $`z`$, so that
  cells wired to one entry are equal (the copy constraints, without a permutation argument), and
  gives one selector per monomial of the gate. A monomial's selector scales the matrix of its first
  cell, and its other cells share one selection matrix per column. PLONK's gate
  $`q_La+q_Rb+q_Oc+q_Mab+q_C=0`$ is three cells and five monomials. The RoKoko paper sketches an R1CS SNARK from its functional-sumcheck relation (§1,
with the verifier evaluating the multilinear extensions of the public matrices) and implements
neither. This front end takes the polynomial-IOP route: the IOP of SuperSpartan (the cited paper,
after Spartan, Setty, ePrint 2019/550) compiled with the evaluation proof above.

A matrix entry takes 16 bytes (row and column in 32 bits, the value in 64), and `add_matrix`
takes any iterator, so that a large system need not be held twice.

**Packing.** The witness, padded with zeros to $`n_w=2^k`$ entries, at least 64 and $`\ell+1`$,
is packed into $`E=n_w/64`$ ring elements: entry $`64e+j`$ is slot $`j`$ of element $`W_e`$. Each
coefficient of $`W_e`$ is $`d_0+Bd_1`$ with $`B=2^{25}`$ and both digits below $`2^{25}`$ in
magnitude. The committed polynomial holds the low digits of $`W_e`$ at element index $`e`$ and the
high digits at $`E+e`$, zeros after, so a set holds a witness of up to $`32hw`$ entries:
$`2^{20}`$ for `p-22` to $`2^{28}`$ for `p-30`. With $`z=(w,p)`$ for $`p=(1,x,0,\dots)`$ of
length $`n_w`$ (the internal order of $`z`$), the multilinear extension of the witness at a point
$`r`$ is read from the slots of one ring element:
$`\widetilde w(r)=\sum_j\mathrm{eq}(r_{slot},j)\,\mathrm{slot}_j\bigl(\sum_e\mathrm{eq}(r_e,e)W_e\bigr)`$,
with $`r_{slot}`$ the six coordinates of the low bits and $`r_e`$ the others. Field challenges lie
in the diagonal copy of $`\mathbb F`$, which acts on every slot as a scalar. A sumcheck binds the
most significant bit first.

**Protocol.** After the statement, the prover and the verifier run:

1. A sumcheck over the rows, padded to a power of two, of
   $`\sum_x\mathrm{eq}(\tau,x)\sum_ic_i\prod_{j\in S_i}\widetilde{M_jz}(x)=0`$ for
   $`\tau\in\mathbb F^{\log_2m}`$. The round polynomials have degree $`1+\max_i|S_i|`$. The prover
   then sends $`v_j=\widetilde{M_jz}(r_x)`$, and the verifier checks the last round against them.
2. A sumcheck over the columns of $`\sum_ya(y)\widetilde z(y)=\sum_j\gamma_jv_j`$ with
   $`a=\sum_j\gamma_j\widetilde M_j(r_x,\cdot)`$, the bit that separates $`w`$ from $`p`$ first.
   Degree 2.
3. The prover sends $`T_1=\sum_e\mathrm{eq}(r_e,e)W_e`$. The verifier reads $`\widetilde w(r_y)`$
   from its slots, evaluates $`\widetilde p`$ and $`a`$ at $`r_y`$ itself, in time linear in the
   number of matrix entries, and checks the last round of step 2.
4. The conjugate check. As $`q\equiv129\pmod{256}`$, $`X^q=-X`$ in $`\mathcal R_q`$, and
   $`X\mapsto-X`$ acts on every slot as the Frobenius of $`\mathbb F`$ over $`\mathbb Z_q`$. A
   packed element has its slots in $`\mathbb Z_q`$ exactly when this map fixes it, and then the
   elements at the conjugate point $`\bar r_e`$ are $`\sigma(T_1)`$, the slot-wise conjugate. With
   challenges $`\alpha\in\mathbb F`$ and $`\delta\in\mathbb F^{64}`$ and
   $`\Phi_\delta(x)=\sum_j\delta_j\,\mathrm{slot}_j(x)`$, a third sumcheck (degree 2) reduces
   $`\Phi_\delta\bigl(T_1+\alpha\,\sigma(T_1)\bigr)=\sum_e\bigl(\mathrm{eq}(r_e,e)+\alpha\,\mathrm{eq}(\bar r_e,e)\bigr)\Phi_\delta(W_e)`$
   to the elements $`T^*`$ at one point $`r^*`$, which the prover sends.
5. The evaluation proof of the committed polynomial at $`(r^*,B/(B+1),0,\dots)`$, the coordinate
   of bit $`b`$ of the element index in place $`b`$, with the value $`T^*/(B+1)`$, under a context
   of 32 bytes squeezed from this transcript.

Without step 4 a prover could commit to slots outside $`\mathbb Z_q`$ and prove statements that
hold only over $`\mathbb F`$: $`x^2=3`$ has no solution in $`\mathbb Z_q`$, as 3 is a non-residue,
while $`Y`$ solves it in $`\mathbb F`$. A test commits to $`Y`$ and is refused at step 4.

**Encoding.** A proof is the commitment (`Commitment::to_bytes`), the length of the evaluation
proof (`LE32`), the evaluation proof, and the front end's messages: each round's values
$`g(0),g(2),\dots,g(d)`$ and the $`v_j`$ as field elements of two 50-bit words, $`T_1`$ and $`T^*`$
in slots as 50-bit words, each message padded to a byte. The transcript has the tag
`JALI-V02-ROKOKO-CCS-C1-SHAKE128` and the application context. It absorbs, before anything else,
the public-parameter seed, the set's name, the system's digest, the public input (`LE64` each)
and the commitment. The digest is the 32 bytes squeezed from a transcript of tag
`JALI-V02-ROKOKO-CCS-STATEMENT-C1-SHAKE128` after the system's canonical encoding: $`m`$,
$`\ell`$, $`|w|`$ and the number of matrices as `LE32`, each matrix as the number of its entries
(`LE64`) and its entries by row and column (row and column `LE32`, the value in 7 bytes, little
endian), the number of terms as `LE32`, and each term as its coefficient (7 bytes), its number of
matrices and their indices (`LE32`). A system computes it once, so its proofs and their checks
hash it once.

**Soundness.** By the soundness of the sumcheck and the Schwartz–Zippel lemma over
$`\mathbb F`$, of $`q^2\approx2^{100}`$ elements, the front end adds a knowledge error of at most
$`\bigl((d+2)\log_2m+2(\log_2n_w+1)+3\log_2E+3\bigr)/q^2`$ for constraints of degree $`d`$, given the
evaluation proof's extractor: about $`2^{-92.6}`$ for a full `p-22` set with R1CS
($`m=n_w=2^{20}`$, $`d=2`$), in line with the per-round terms of the evaluation proof
([Security notes](#security-notes)). The argument is the usual compilation of a polynomial IOP
with an extractable polynomial commitment. The extracted polynomial fixes the packed elements
before the front end's first challenge, step 4 makes their slots residues except with
probability $`(3\log_2E+2)/q^2`$, and steps 1 to 3 then make the witness satisfy the system. This
is argued for the interactive protocol only. The non-interactive proof rests on Fiat–Shamir in
the random-oracle model, and the evaluation proof's knowledge soundness on the paper's analysis,
neither re-derived here.

## Transcript and encoding

The transcript is Jali's duplex sponge over SHAKE128 of draft-irtf-cfrg-fiat-shamir-04 with the
protocol tag `JALI-V02-ROKOKO-C1-SHAKE128` and the application context. It absorbs, before
anything else, the public-parameter seed, the set's name, the commitment, the point and the value.
Each message is encoded, absorbed as its bytes and appended to the proof:

- ring elements in slots as 50-bit words (commitments of trees, claims),
- three field elements as six 50-bit words (a sumcheck round),
- short elements as their centred coefficients at one width, the width in 6 bits,
- the last witness in a Gaussian code (a 7-bit parameter, then per coefficient a unary high part
  and a low part),

each padded with zeros to a byte, which the verifier checks. A commitment's encoding
(`Commitment::to_bytes`) is the root's coefficients in 7 bytes each, little endian.

## Security notes

- Knowledge soundness rests on the paper's analysis with the reference's parameters. The hardness
  of the SIS instances of the keys at the sets' norm bounds is not re-derived here.
- The norm bounds are the reference's measured norms times 1.85: completeness rests on these
  measurements. An honest proof whose norm exceeds a bound is rejected; the tests have not seen
  one.
- The folding challenges have weight 22 (the reference's choice). The paper's §9.1 samples
  coefficients i.i.d. ternary with $`P(0)=1/3`$ and estimates the probability that a difference
  of challenges is not invertible at about $`2^{-94}`$ by a heuristic of ALS20. That estimate is not
  shown for weight-22 challenges.
- The fine projection batches with two challenge vectors as the reference does. The knowledge
  error of the paper's Lemma 8 has a term $`(\log(\cdot)/q)^{n_{bat}}`$ with $`n_{bat}=2`$ here,
  near $`2^{-92}`$ per round by our evaluation of the expression; the whole protocol's error is not
  re-derived here.
- The transcript binds the statement. The reference's absorbs neither the evaluation point nor the
  value (checked in its code), so its proofs are bound to the commitment but not to the claim. No
  attack on it was carried out here.
- **Variable time.** The feature `constant-time` does not cover RoKoko (`security.md`): its
  provers, of evaluations and of constraint systems, run in variable time in every build, and
  nothing is claimed about their timing.

## Departures from the paper and the reference

- The statement is absorbed first (above), and the transcript is the CFRG duplex sponge instead of
  BLAKE3.
- The field challenges lie in the diagonal copy of $`\mathbb F`$, which the conjugation fixes, so
  the conjugate opening of a round coincides with the opening and is not sent (the reference sends
  both).
- The norm check enters the sumcheck with weight 1, as $`A+\sigma(\hat w)`$.
- Public randomness comes from AES-256 streams: the keys from the public-parameter seed, the
  projections and the folding and batching challenges from 32-byte transcript squeezes
  (`encodings.md`, where the drafts are not followed literally), field elements and challenges by
  rejection from them (no bias modulo $`q`$).
- The operator norm of a challenge is computed in `f64` from a table rounded once, with a fixed
  order of additions, so every platform accepts the same challenges.
- Proofs are 0.07 % to 0.4 % larger than the reference's (encodings above).

## Measurements

Single thread, `JALI_ROKOKO_SET=p-.. JALI_ROKOKO_REPS=1 cargo test --release -p jali-rokoko --lib
chain::tests::bench -- --ignored --nocapture` for Jali (default features, run-time
dispatch, rustc 1.101.0) and the reference's binary `rokoko p-..` as it builds (its
`.cargo/config.toml`: `target-cpu=native`, mimalloc, rustc 1.103.0-nightly), one process per run,
three runs of each, interleaved, on 2026-12-24. The reference's prover time includes a check of
its claims against the witness (`check_prover_claims_match_witness`, in parentheses, from its
`events` build), and its verifier time excludes decoding the proof (in parentheses), which
Jali's includes. Ranges over the runs.

Intel Xeon Platinum 8581C (Google Cloud c4-highmem-16, AVX-512 IFMA and VAES), otherwise idle:

| Set | Commit (s) ref / Jali | Prove (s) ref (check) / Jali | Verify (ms) ref (+ decode) / Jali | Peak memory (GB) ref / Jali |
|---|---|---|---|---|
| p-22 | 0.049-0.054 / 0.045-0.046 | 0.145-0.154 (0.004) / 0.162-0.164 | 3.17-3.64 (+0.38-0.45) / 3.70-3.89 | 0.43 / 0.17 |
| p-24 | 0.203-0.212 / 0.140-0.161 | 0.270-0.281 (0.016) / 0.271-0.279 | 3.31-3.69 (+0.39-0.48) / 3.73-4.07 | 0.89 / 0.44 |
| p-26 | 0.821-0.837 / 0.534-0.555 | 0.825-0.855 (0.064) / 0.747-0.753 | 3.70-3.87 (+0.38-0.44) / 4.20-4.46 | 2.81 / 1.41 |
| p-28 | 3.28-3.29 / 2.07-2.10 | 2.13-2.14 (0.25) / 1.85-1.87 | 3.64-3.90 (+0.38-0.42) / 4.15-5.25 | 8.51 / 4.97 |
| p-30 | 14.4-14.6 / 8.17-8.31 | 6.99-7.07 (1.01) / 5.82-5.88 | 6.06-6.42 (+0.50-0.53) / 6.08-6.41 | 30.3 / 18.4 |

Apple M4 (10 cores, load 3.5 to 4 from other jobs):

| Set | Commit (s) ref / Jali | Prove (s) ref / Jali | Verify (ms) ref (+ decode) / Jali |
|---|---|---|---|
| p-22 | 0.147-0.151 / 0.092-0.093 | 0.553-0.555 / 0.138-0.142 | 11.7-12.0 (+0.37-0.38) / 3.94-4.34 |
| p-24 | 0.582-0.596 / 0.352-0.367 | 0.790-0.814 / 0.251-0.254 | 11.9-12.0 (+0.37-0.39) / 4.09-4.15 |
| p-26 | 2.29-2.56 / 1.35-1.40 | 1.66-1.91 / 0.726-0.734 | 13.2-14.3 (+0.39-0.40) / 4.49-4.53 |

Proofs: p-22 109,443 bytes (reference 109,113), p-24 109,569 (109,145), p-26 114,944 (114,598), p-28
114,912 (114,662), p-30 114,980 (114,903).

The verifier's largest part is the projection matrices, generating them and combining their rows
with the two batches' weights, for some 66,000 columns per proof. On AVX-512 a kernel does it in
registers: each 64-byte column is four AES blocks of one VAES vector, eight columns are transposed
into words, and each nibble of a word looks up the 16 sums of its group of four rows by
`vpermt2q`, the next columns' AES rounds interleaved with the lookups (about 20 ns per column
on the Xeon, against 35 ns for drawing the bytes and combining them by byte tables).

Proofs of constraint systems (`ccs_proof::tests::bench`), with a random arithmetic circuit that
fills the set: row $`i`$ of the R1CS sets $`w_{i+1}=(aw_j+b)(cw_k+d)`$ for random $`j,k\le i`$ and
coefficients, $`n_w-1`$ rows of five entries over $`n_w`$ witness entries. On the Xeon, one
thread, load 1.0 to 1.6, rustc 1.101.0, 25 December 2026, three runs at `p-22` and `p-24`, two at
`p-26` and one at `p-28` and `p-30`, beside the evaluation proof of a random polynomial of the
set, with the peak memory of the process (the system included, 16 bytes per entry):

| Set | Rows and witness entries | Prove (s) | Verify (ms) | Proof (bytes) | Peak (GB) | Evaluation proof alone: commit, prove (s), verify (ms), peak (GB) |
|---|---|---|---|---|---|---|
| p-22 | $`2^{20}`$ | 0.51-0.70 | 117-121 | 113,635 | 0.25 | 0.04, 0.15-0.17, 3.7-4.3, 0.18 |
| p-24 | $`2^{22}`$ | 1.97-2.60 | 457-468 | 113,826 | 0.78 | 0.15-0.16, 0.27-0.28, 3.7-4.2, 0.46 |
| p-26 | $`2^{24}`$ | 8.55-10.9 | 1,856-1,925 | 119,410 | 2.85 | 0.55-0.58, 0.78-0.79, 5.1, 1.47 |
| p-28 | $`2^{26}`$ | 46.7 | 7,436 | 119,677 | 10.8 | 2.28, 1.98, 5.0, 4.97 |
| p-30 | $`2^{28}`$ | 198 | 30,588 | 119,900 | 42.7 | 9.01, 6.24, 6.4, 18.4 |

On the Apple M4, one thread, load 5.7 to 9.2 from other jobs, alternating with the evaluation
proof, six runs each: proving took 0.34 to 0.44 s at `p-22` and 1.19 to 1.54 s at `p-24`, and
verifying 70 ms and 266 to 268 ms, against 0.085 to 0.093 s to commit and 0.134 to 0.140 s to
prove for the evaluation proof alone at `p-22`, and 0.35 to 0.37 s and 0.25 to 0.28 s at
`p-24`. The front end's share of proving grows with the set (not profiled), and the verifier's
time beyond the evaluation proof is the evaluation of the system's entries at the sumcheck's
point, linear in the system: about 23 ns per entry on the Xeon at `p-30`, 13 ns on the M4 at
`p-22`, as for any verifier that reads an unstructured system.
