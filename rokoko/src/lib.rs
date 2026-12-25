//! RoKoko (Klooß, Lai, Nguyen, Osadnik and Tucci, "RoKoko: Lattice-based Succinct Arguments, a
//! Committed Refinement", ePrint 2026/575): a polynomial commitment whose prover runs in linear
//! time and whose proofs and verifier are polylogarithmic, by recursive split-and-fold rounds
//! with sumchecks over $`\mathcal R_q=\mathbb Z_q[X]/(X^{128}+1)`$, $`q=2^{50}-2687`$.
//!
//! **Not zero knowledge, and the commitment does not hide.** The paper claims neither: the
//! commitment and the proof reveal information about the polynomial. Use it where the
//! polynomial may leak, or behind a zero-knowledge layer.
//!
//! A polynomial is a matrix $`P\in\mathcal R_q^{h\times w}`$ of ring elements with coefficients
//! of magnitude below $`2^{30}`$ ([`COEFFICIENT_BOUND`]), given by its coefficients: $`hw\cdot128`$
//! residues, element $`(i,j)`$ at `[(j * h + i) * 128..]` ([`PublicParams::rows`] and
//! [`PublicParams::columns`] give $`h`$ and $`w`$). Its evaluation at a point
//! $`(x_{in},x_{out})\in\mathcal R_q^{\log_2h}\times\mathcal R_q^{\log_2w}`$ is
//! $`t=\mathrm{tensor}(x_{in})^TP\,\mathrm{tensor}(x_{out})`$ with
//! $`\mathrm{tensor}(x)=\bigotimes_i(1-x_i,x_i)`$, the first layer the most significant bit of
//! the index. [`Prover::commit`] commits to a polynomial, [`Prover::prove`] proves its
//! evaluation at a point, and [`verify`] checks the proof against the commitment.
//!
//! On the commitment, [`Prover::prove_ccs`] proves that a witness satisfies a customizable
//! constraint system over $`\mathbb Z_q`$ ([`Ccs`]: R1CS, Plonkish and AIR constraints, so any NP
//! relation after an arithmetization), and [`verify_ccs`] checks the proof: a sumcheck front end
//! reduces the statement to one evaluation of the committed witness.
//!
//! The parameter sets ([`Size`], $`2^{22}`$ to $`2^{30}`$ coefficients) are those of the
//! reference implementation (`lattice-arguments/rokoko`), whose norm bounds are its measured
//! norms with a margin, so completeness rests on measurements rather than a proof.
//! `docs/rokoko.md` describes the protocol as implemented, its encodings, its soundness notes
//! and where it departs from the paper and the reference. The code runs in variable time.
#![forbid(unsafe_code)]
#![deny(missing_docs)]
pub(crate) mod ccs;
pub(crate) mod ccs_proof;
pub(crate) mod chain;
pub(crate) mod channel;
pub(crate) mod commit;
pub(crate) mod decompose;
pub(crate) mod field;
pub(crate) mod gadgets;
pub(crate) mod layout;
pub(crate) mod mle;
pub(crate) mod params;
pub(crate) mod project;
pub(crate) mod ring;
pub(crate) mod round;
pub(crate) mod sample;
pub(crate) mod sumcheck;

use codec::MAX_PROOF_BYTES;
// The shared base, under the names the modules use.
pub use ccs::{Ccs, MAX_CCS_DEGREE};
use chain::VerifierKey;
use commit::{Keys, ProverKeys};
use gadgets::R;
pub use jali_core::Error;
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    )
))]
use jali_core::simd;
use jali_core::{codec, math, rand, transcript, vectorize};
use params::Chain;
pub use params::{COEFFICIENT_BOUND, Size};

/// The modulus $`q=2^{50}-2687`$.
pub const MODULUS: u64 = ring::Q;

/// The degree of $`\mathcal R_q`$.
pub const DEGREE: usize = ring::D;

/// A ring element by its coefficients, residues below [`MODULUS`].
pub type Element = [u64; DEGREE];

/// Bytes per residue in the encodings.
const RESIDUE_BYTES: usize = 7;

/// The public parameters of a set: its rounds, and the commitment keys expanded from a public
/// seed.
pub struct PublicParams {
    size: Size,
    chain: Chain,
    pp_seed: [u8; 32],
    vk: VerifierKey,
}

impl PublicParams {
    /// The parameters of `size` with the keys of `pp_seed`.
    pub fn new(size: Size, pp_seed: &[u8; 32]) -> Result<Self, Error> {
        let chain = params::chain(size, 2);
        let keys = Keys::new(pp_seed)?;
        let vk = VerifierKey::new(&chain, keys);
        Ok(Self {
            size,
            chain,
            pp_seed: *pp_seed,
            vk,
        })
    }

    /// The set.
    pub fn size(&self) -> Size {
        self.size
    }

    /// The rows $`h`$ of the polynomial's matrix.
    pub fn rows(&self) -> usize {
        self.chain.poly_height
    }

    /// The columns $`w`$ of the polynomial's matrix.
    pub fn columns(&self) -> usize {
        self.chain.poly_width
    }

    /// The number of coefficients of a polynomial, $`128hw`$.
    pub fn coefficients(&self) -> usize {
        self.rows() * self.columns() * DEGREE
    }

    /// The ring elements of a commitment.
    fn root_len(&self) -> usize {
        self.chain.rounds[0].commitment.root_len()
    }
}

/// A commitment to a polynomial: the root of its recursive commitment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commitment {
    root: Vec<R>,
}

impl Commitment {
    /// The encoding: the root's coefficients, 7 bytes each, little endian.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.root.len() * DEGREE * RESIDUE_BYTES);
        let mut c = [0u64; DEGREE];
        for e in &self.root {
            ring::from_slots(e, &mut c);
            for x in c {
                out.extend_from_slice(&x.to_le_bytes()[..RESIDUE_BYTES]);
            }
        }
        out
    }

    /// A commitment of the set of `pp` from its encoding. Fails with [`Error::Encoding`] if the
    /// length is not the set's or a coefficient is not a residue.
    pub fn from_bytes(pp: &PublicParams, bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != pp.root_len() * DEGREE * RESIDUE_BYTES {
            return Err(Error::Encoding);
        }
        let mut root = Vec::with_capacity(pp.root_len());
        for chunk in bytes.chunks(DEGREE * RESIDUE_BYTES) {
            let mut c = [0u64; DEGREE];
            for (x, b) in c.iter_mut().zip(chunk.chunks(RESIDUE_BYTES)) {
                let mut le = [0u8; 8];
                le[..RESIDUE_BYTES].copy_from_slice(b);
                *x = u64::from_le_bytes(le);
                if *x >= MODULUS {
                    return Err(Error::Encoding);
                }
            }
            let mut s = [0u64; DEGREE];
            ring::to_slots(&c, &mut s);
            root.push(s);
        }
        Ok(Self { root })
    }
}

/// The prover's state for a committed polynomial, which [`Prover::prove`] consumes.
pub struct Committed {
    size: Size,
    pp_seed: [u8; 32],
    state: chain::Committed,
}

/// A RoKoko proof: the encoding of `docs/rokoko.md`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proof {
    bytes: Vec<u8>,
}

impl Proof {
    /// The encoding.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// A proof from its encoding, which [`verify`] parses. Refuses encodings above 16 MiB with
    /// [`Error::Encoding`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        if bytes.len() > MAX_PROOF_BYTES {
            return Err(Error::Encoding);
        }
        Ok(Self { bytes })
    }

    /// The length of the encoding in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the encoding is empty (never, for a proof that [`Prover::prove`] made).
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// A proof of a [`Ccs`] statement: the commitment to the witness, the evaluation proof and the
/// messages of the front end (`docs/rokoko.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CcsProof {
    bytes: Vec<u8>,
}

impl CcsProof {
    /// The encoding.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// A proof from its encoding, which [`verify_ccs`] parses. Refuses encodings above 16 MiB
    /// with [`Error::Encoding`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        if bytes.len() > MAX_PROOF_BYTES {
            return Err(Error::Encoding);
        }
        Ok(Self { bytes })
    }

    /// The length of the encoding in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the encoding is empty (never, for a proof that [`Prover::prove_ccs`] made).
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// A prover for the parameters of a set, which keeps the rows of the keys it has expanded.
pub struct Prover<'a> {
    pp: &'a PublicParams,
    keys: ProverKeys,
}

impl<'a> Prover<'a> {
    /// A prover for `pp`.
    pub fn new(pp: &'a PublicParams) -> Self {
        Self {
            pp,
            keys: ProverKeys::new(pp.vk.keys.clone()),
        }
    }

    /// Commit to the polynomial of `coefficients` (residues), which the state keeps. Fails with
    /// [`Error::Dimension`] if there are not [`PublicParams::coefficients`] of them, and with
    /// [`Error::Witness`] if one is not a residue of magnitude below [`COEFFICIENT_BOUND`].
    pub fn commit(&mut self, coefficients: Vec<u64>) -> Result<(Commitment, Committed), Error> {
        let state = chain::commit(&self.pp.chain, &mut self.keys, coefficients)?;
        let commitment = Commitment {
            root: state.root.clone(),
        };
        let committed = Committed {
            size: self.pp.size,
            pp_seed: self.pp.pp_seed,
            state,
        };
        Ok((commitment, committed))
    }

    /// Prove the evaluation of the committed polynomial at `(inner, outer)` under the
    /// application context `context`: returns the value and the proof. Fails with
    /// [`Error::Parameter`] if `committed` belongs to other parameters, with
    /// [`Error::Dimension`] if the point has not $`\log_2h`$ and $`\log_2w`$ elements, with
    /// [`Error::Encoding`] if a coefficient of the point is not a residue, and with
    /// [`Error::Randomness`] in the unlikely case that a challenge is not found.
    pub fn prove(
        &mut self,
        committed: Committed,
        inner: &[Element],
        outer: &[Element],
        context: &[u8],
    ) -> Result<(Element, Proof), Error> {
        if committed.size != self.pp.size || committed.pp_seed != self.pp.pp_seed {
            return Err(Error::Parameter("a state of other parameters"));
        }
        let (inner, outer) = (slots(inner)?, slots(outer)?);
        let (value, bytes) = chain::prove(
            &self.pp.chain,
            &self.pp.pp_seed,
            &mut self.keys,
            committed.state,
            &inner,
            &outer,
            context,
        )?;
        let mut v = [0u64; DEGREE];
        ring::from_slots(&value, &mut v);
        Ok((v, Proof { bytes }))
    }
}

impl Prover<'_> {
    /// Prove that `witness` satisfies `ccs` with the public `inputs`, under the application
    /// context `context`: the witness is committed with the parameters of this prover, whose
    /// polynomial must hold twice $`n_w/64`$ elements for the witness padded to $`n_w`$ entries,
    /// a power of two of at least 64 and $`\ell+1`$ (`docs/rokoko.md`). Fails with
    /// [`Error::Dimension`] for an assignment of other lengths or a witness too large for the
    /// set, with [`Error::Encoding`] for a value that is not a residue, with [`Error::Witness`]
    /// if the assignment does not satisfy the system, and as [`Prover::prove`] does.
    pub fn prove_ccs(
        &mut self,
        ccs: &Ccs,
        inputs: &[u64],
        witness: &[u64],
        context: &[u8],
    ) -> Result<CcsProof, Error> {
        let bytes = ccs_proof::prove(self, ccs, inputs, witness, context)?;
        Ok(CcsProof { bytes })
    }
}

/// Verify `proof` that some witness satisfies `ccs` with the public `inputs`, under the context
/// of the prover. Fails with [`Error::InvalidProof`] or [`Error::Encoding`], and with
/// [`Error::Dimension`] for an input of another length or a system too large for the set.
pub fn verify_ccs(
    pp: &PublicParams,
    ccs: &Ccs,
    inputs: &[u64],
    proof: &CcsProof,
    context: &[u8],
) -> Result<(), Error> {
    ccs_proof::verify(pp, ccs, inputs, proof.as_bytes(), context)
}

/// The slots of elements given by their coefficients.
fn slots(elements: &[Element]) -> Result<Vec<R>, Error> {
    elements
        .iter()
        .map(|e| {
            if e.iter().any(|&x| x >= MODULUS) {
                return Err(Error::Encoding);
            }
            let mut s = [0u64; DEGREE];
            ring::to_slots(e, &mut s);
            Ok(s)
        })
        .collect()
}

/// Verify `proof` that the polynomial of `commitment` evaluates to `value` at `(inner, outer)`,
/// under the context of the prover. Fails with [`Error::InvalidProof`] or [`Error::Encoding`],
/// and with [`Error::Dimension`] for a point of the wrong shape.
pub fn verify(
    pp: &PublicParams,
    commitment: &Commitment,
    inner: &[Element],
    outer: &[Element],
    value: &Element,
    proof: &Proof,
    context: &[u8],
) -> Result<(), Error> {
    let (inner, outer) = (slots(inner)?, slots(outer)?);
    let value = slots(std::slice::from_ref(value))?[0];
    chain::verify(
        &pp.chain,
        &pp.pp_seed,
        &pp.vk,
        &commitment.root,
        &inner,
        &outer,
        &value,
        proof.as_bytes(),
        context,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A polynomial of the set, coefficients below the bound in magnitude.
    fn polynomial(pp: &PublicParams, seed: u64) -> Vec<u64> {
        let mut rng = ring::tests::TestRng(seed);
        (0..pp.coefficients())
            .map(|_| ring::lift((rng.next() % (1 << 31)) as i64 - (1 << 30) + 1))
            .collect()
    }

    fn point(n: usize, seed: u64) -> Vec<Element> {
        let mut rng = ring::tests::TestRng(seed);
        (0..n)
            .map(|_| std::array::from_fn(|_| rng.residue()))
            .collect()
    }

    /// The public functions: a proof verifies, its value is the evaluation, the encodings
    /// round trip, and a wrong value, point, context, commitment, proof or parameter set is
    /// refused.
    #[test]
    fn commit_prove_verify() {
        let pp = PublicParams::new(Size::P22, &[3u8; 32]).unwrap();
        let (h, w) = (pp.rows(), pp.columns());
        let (inner, outer) = (
            point(h.trailing_zeros() as usize, 1),
            point(w.trailing_zeros() as usize, 2),
        );
        let mut prover = Prover::new(&pp);
        let coeffs = polynomial(&pp, 7);
        let (commitment, committed) = prover.commit(coeffs.clone()).unwrap();
        let (value, proof) = prover.prove(committed, &inner, &outer, b"app").unwrap();
        verify(&pp, &commitment, &inner, &outer, &value, &proof, b"app").unwrap();
        // The value is tensor(inner)^T P tensor(outer), computed in coefficients.
        let mulc = |f: &Element, g: &Element| -> Element {
            let mut out = [0u64; DEGREE];
            ring::mul_coeffs(f, g, &mut out);
            out
        };
        let tensor = |x: &[Element]| {
            let mut v = vec![[0u64; DEGREE]; 1];
            v[0][0] = 1;
            for a in x {
                let om: Element = std::array::from_fn(|i| ring::sub(u64::from(i == 0), a[i]));
                v = v.iter().flat_map(|y| [mulc(y, &om), mulc(y, a)]).collect();
            }
            v
        };
        let (ti, to) = (tensor(&inner), tensor(&outer));
        let mut want = [0u64; DEGREE];
        for (j, o) in to.iter().enumerate() {
            for (i, l) in ti.iter().enumerate() {
                let e: &Element = coeffs[(j * h + i) * DEGREE..][..DEGREE].try_into().unwrap();
                let p = mulc(&mulc(l, e), o);
                for (x, y) in want.iter_mut().zip(p) {
                    *x = ring::add(*x, y);
                }
            }
        }
        assert_eq!(value, want);
        // Encodings.
        let c2 = Commitment::from_bytes(&pp, &commitment.to_bytes()).unwrap();
        assert_eq!(c2, commitment);
        let p2 = Proof::from_bytes(proof.as_bytes().to_vec()).unwrap();
        verify(&pp, &c2, &inner, &outer, &value, &p2, b"app").unwrap();
        let bytes = commitment.to_bytes();
        assert_eq!(
            Commitment::from_bytes(&pp, &bytes[1..]),
            Err(Error::Encoding)
        );
        let mut high = bytes.clone();
        high[6] = 0xff;
        assert_eq!(Commitment::from_bytes(&pp, &high), Err(Error::Encoding));
        // Refusals.
        let mut bad = value;
        bad[3] = ring::add(bad[3], 1);
        assert!(verify(&pp, &commitment, &inner, &outer, &bad, &proof, b"app").is_err());
        assert!(verify(&pp, &commitment, &inner, &outer, &value, &proof, b"apq").is_err());
        let mut moved = inner.clone();
        moved[0][0] = ring::add(moved[0][0], 1);
        assert!(verify(&pp, &commitment, &moved, &outer, &value, &proof, b"app").is_err());
        assert_eq!(
            verify(
                &pp,
                &commitment,
                &inner[1..],
                &outer,
                &value,
                &proof,
                b"app"
            ),
            Err(Error::Dimension)
        );
        let mut other = Prover::new(&pp);
        let (c3, _) = other.commit(polynomial(&pp, 8)).unwrap();
        assert!(verify(&pp, &c3, &inner, &outer, &value, &proof, b"app").is_err());
        let mut cut = proof.as_bytes().to_vec();
        cut.pop();
        assert!(
            verify(
                &pp,
                &commitment,
                &inner,
                &outer,
                &value,
                &Proof::from_bytes(cut).unwrap(),
                b"app"
            )
            .is_err()
        );
        let mut nonres = inner.clone();
        nonres[0][5] = MODULUS;
        assert_eq!(
            verify(&pp, &commitment, &nonres, &outer, &value, &proof, b"app"),
            Err(Error::Encoding)
        );
        // A state of other parameters, and polynomials out of bound or of the wrong size.
        let pp2 = PublicParams::new(Size::P22, &[4u8; 32]).unwrap();
        let (_, state) = prover.commit(coeffs.clone()).unwrap();
        assert!(matches!(
            Prover::new(&pp2).prove(state, &inner, &outer, b"app"),
            Err(Error::Parameter(_))
        ));
        let mut big = coeffs.clone();
        big[11] = COEFFICIENT_BOUND;
        assert!(matches!(prover.commit(big), Err(Error::Witness)));
        let mut neg = coeffs.clone();
        neg[11] = MODULUS - COEFFICIENT_BOUND;
        assert!(matches!(prover.commit(neg), Err(Error::Witness)));
        let mut nr = coeffs.clone();
        nr[12] = MODULUS;
        assert!(matches!(prover.commit(nr), Err(Error::Witness)));
        assert!(matches!(
            prover.commit(coeffs[1..].to_vec()),
            Err(Error::Dimension)
        ));
    }
}
