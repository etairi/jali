//! Customizable constraint systems over $`\mathbb Z_q`$ (Setty, Thaler and Wahby,
//! "Customizable constraint systems for succinct arguments"): the statements of
//! [`super::Prover::prove_ccs`]. They capture R1CS ([`Ccs::r1cs`]), Plonkish and AIR
//! constraints, so any NP relation, after an arithmetization over $`\mathbb Z_q`$.
use super::ring::{Q, add, mul};
use crate::{
    Error,
    transcript::{Protocol, Transcript},
};
use std::sync::OnceLock;

/// The largest number of matrices in a term, the degree of the constraints.
pub const MAX_CCS_DEGREE: usize = 16;

/// The largest number of rows, and of entries of $`z`$.
const MAX_DIMENSION: usize = 1 << 30;

/// A customizable constraint system over $`\mathbb Z_q`$: matrices
/// $`M_0,\dots,M_{t-1}\in\mathbb Z_q^{m\times n}`$ and terms $`(c_i,S_i)`$, a coefficient and a
/// multiset of matrix indices each. A public input $`x\in\mathbb Z_q^\ell`$ and a witness
/// $`w\in\mathbb Z_q^{n-1-\ell}`$ satisfy it if $`z=(1,x,w)`$ gives
/// $`\sum_ic_i\bigcirc_{j\in S_i}M_jz=0`$, the products taken entry by entry.
///
/// Matrices are sparse: entries $`(\text{row},\text{column},\text{value})`$ with the column an
/// index of $`z`$ (0 for the constant 1, then the input, then the witness) and the value a
/// residue. An R1CS $`Az\circ Bz=Cz`$ is the system of the matrices $`A,B,C`$ and the terms
/// $`(1,\{A,B\})`$ and $`(-1,\{C\})`$.
#[derive(Clone, Debug)]
pub struct Ccs {
    rows: usize,
    inputs: usize,
    witness: usize,
    /// Nonzero entries, sorted by row and column, without repetition.
    matrices: Vec<Vec<(usize, usize, u64)>>,
    terms: Vec<(u64, Vec<usize>)>,
    /// [`Ccs::digest`], computed once.
    digest: OnceLock<[u8; 32]>,
}

impl PartialEq for Ccs {
    fn eq(&self, other: &Self) -> bool {
        (
            self.rows,
            self.inputs,
            self.witness,
            &self.matrices,
            &self.terms,
        ) == (
            other.rows,
            other.inputs,
            other.witness,
            &other.matrices,
            &other.terms,
        )
    }
}

impl Eq for Ccs {}

impl Ccs {
    /// A system of `rows` constraints on $`z=(1,x,w)`$ with `inputs` public entries and
    /// `witness` secret ones, without matrices or terms yet. Fails with [`Error::Dimension`]
    /// for no row, no witness entry, or more than $`2^{30}`$ rows or entries of $`z`$.
    pub fn new(rows: usize, inputs: usize, witness: usize) -> Result<Self, Error> {
        let columns = inputs
            .checked_add(witness)
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::Dimension)?;
        if rows == 0 || witness == 0 || rows > MAX_DIMENSION || columns > MAX_DIMENSION {
            return Err(Error::Dimension);
        }
        Ok(Self {
            rows,
            inputs,
            witness,
            matrices: Vec::new(),
            terms: Vec::new(),
            digest: OnceLock::new(),
        })
    }

    /// The R1CS $`Az\circ Bz=Cz`$. Fails as [`Ccs::new`] and [`Ccs::add_matrix`] do.
    pub fn r1cs(
        rows: usize,
        inputs: usize,
        witness: usize,
        a: Vec<(usize, usize, u64)>,
        b: Vec<(usize, usize, u64)>,
        c: Vec<(usize, usize, u64)>,
    ) -> Result<Self, Error> {
        let mut s = Self::new(rows, inputs, witness)?;
        let (a, b, c) = (s.add_matrix(a)?, s.add_matrix(b)?, s.add_matrix(c)?);
        s.add_term(1, &[a, b])?;
        s.add_term(Q - 1, &[c])?;
        Ok(s)
    }

    /// Add the matrix of `entries` and return its index. Zero values are dropped. Fails with
    /// [`Error::Index`] for an entry outside the matrix, with [`Error::Encoding`] for a value
    /// that is not a residue, and with [`Error::Parameter`] for two entries at one place.
    pub fn add_matrix(&mut self, entries: Vec<(usize, usize, u64)>) -> Result<usize, Error> {
        let columns = self.columns();
        let mut m = Vec::with_capacity(entries.len());
        for (row, column, value) in entries {
            if row >= self.rows || column >= columns {
                return Err(Error::Index);
            }
            if value >= Q {
                return Err(Error::Encoding);
            }
            if value != 0 {
                m.push((row, column, value));
            }
        }
        m.sort_unstable_by_key(|&(r, c, _)| (r, c));
        if m.windows(2).any(|p| (p[0].0, p[0].1) == (p[1].0, p[1].1)) {
            return Err(Error::Parameter("two entries of a matrix at one place"));
        }
        self.matrices.push(m);
        self.digest = OnceLock::new();
        Ok(self.matrices.len() - 1)
    }

    /// Add the term $`c\bigcirc_{j\in S}M_jz`$ for the multiset `matrices` of indices. Fails
    /// with [`Error::Index`] for an index of no matrix, with [`Error::Encoding`] for a
    /// coefficient that is not a residue, and with [`Error::Parameter`] for no matrix or more
    /// than [`MAX_CCS_DEGREE`].
    pub fn add_term(&mut self, coefficient: u64, matrices: &[usize]) -> Result<(), Error> {
        if matrices.is_empty() || matrices.len() > MAX_CCS_DEGREE {
            return Err(Error::Parameter("the matrices of a term"));
        }
        if matrices.iter().any(|&j| j >= self.matrices.len()) {
            return Err(Error::Index);
        }
        if coefficient >= Q {
            return Err(Error::Encoding);
        }
        self.terms.push((coefficient, matrices.to_vec()));
        self.digest = OnceLock::new();
        Ok(())
    }

    /// The number $`m`$ of constraints.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number $`\ell`$ of public entries.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// The number of witness entries.
    pub fn witness_len(&self) -> usize {
        self.witness
    }

    /// The length $`n=1+\ell+|w|`$ of $`z`$.
    pub fn columns(&self) -> usize {
        1 + self.inputs + self.witness
    }

    /// The number of matrices.
    pub fn matrices(&self) -> usize {
        self.matrices.len()
    }

    /// The degree of the constraints, the largest number of matrices in a term (0 without
    /// terms).
    pub fn degree(&self) -> usize {
        self.terms.iter().map(|(_, s)| s.len()).max().unwrap_or(0)
    }

    /// Whether `inputs` and `witness` satisfy the system. Fails with [`Error::Dimension`] for
    /// lengths other than the system's and with [`Error::Encoding`] for a value that is not a
    /// residue.
    pub fn is_satisfied(&self, inputs: &[u64], witness: &[u64]) -> Result<bool, Error> {
        self.check_assignment(inputs, witness)?;
        Ok(self.satisfied_by(&self.products(inputs, witness)))
    }

    pub(crate) fn matrix(&self, j: usize) -> &[(usize, usize, u64)] {
        &self.matrices[j]
    }

    pub(crate) fn terms(&self) -> &[(u64, Vec<usize>)] {
        &self.terms
    }

    pub(crate) fn check_assignment(&self, inputs: &[u64], witness: &[u64]) -> Result<(), Error> {
        if inputs.len() != self.inputs || witness.len() != self.witness {
            return Err(Error::Dimension);
        }
        if inputs.iter().chain(witness).any(|&x| x >= Q) {
            return Err(Error::Encoding);
        }
        Ok(())
    }

    /// The products $`M_jz`$, one vector of $`m`$ residues per matrix.
    pub(crate) fn products(&self, inputs: &[u64], witness: &[u64]) -> Vec<Vec<u64>> {
        let z = |c: usize| match c {
            0 => 1,
            c if c <= self.inputs => inputs[c - 1],
            c => witness[c - 1 - self.inputs],
        };
        self.matrices
            .iter()
            .map(|m| {
                let mut v = vec![0u64; self.rows];
                for &(row, column, value) in m {
                    v[row] = add(v[row], mul(value, z(column)));
                }
                v
            })
            .collect()
    }

    /// Whether the products give $`\sum_ic_i\bigcirc_{j\in S_i}M_jz=0`$.
    pub(crate) fn satisfied_by(&self, products: &[Vec<u64>]) -> bool {
        (0..self.rows).all(|row| {
            self.terms.iter().fold(0u64, |s, (c, set)| {
                add(s, set.iter().fold(*c, |p, &j| mul(p, products[j][row])))
            }) == 0
        })
    }

    /// The 32 bytes squeezed from a transcript of tag `JALI-V02-ROKOKO-CCS-STATEMENT-C1-SHAKE128`
    /// after the canonical encoding: $`m`$, $`\ell`$ and $`|w|`$ as `LE32`, the number of
    /// matrices as `LE32`, each matrix as the number of its entries (`LE64`) and the entries in
    /// order (row and column as `LE32`, the value in 7 bytes, little endian), the number of terms
    /// as `LE32`, and each term as its coefficient (7 bytes), the number of its matrices
    /// (`LE32`) and their indices (`LE32`). The proofs absorb it, so that a statement is hashed
    /// once however many proofs of it are made or checked.
    pub(crate) fn digest(&self) -> [u8; 32] {
        *self.digest.get_or_init(|| {
            let mut t =
                Transcript::new(Protocol::RokokoCcsStatement, b"").expect("an empty context");
            let le32 = |x: usize| (x as u32).to_le_bytes();
            for x in [self.rows, self.inputs, self.witness, self.matrices.len()] {
                t.absorb(&le32(x));
            }
            let mut buf = Vec::with_capacity(15 * 4096);
            for m in &self.matrices {
                t.absorb(&(m.len() as u64).to_le_bytes());
                for chunk in m.chunks(4096) {
                    buf.clear();
                    for &(row, column, value) in chunk {
                        buf.extend_from_slice(&le32(row));
                        buf.extend_from_slice(&le32(column));
                        buf.extend_from_slice(&value.to_le_bytes()[..7]);
                    }
                    t.absorb(&buf);
                }
            }
            t.absorb(&le32(self.terms.len()));
            for (c, set) in &self.terms {
                t.absorb(&c.to_le_bytes()[..7]);
                t.absorb(&le32(set.len()));
                for &j in set {
                    t.absorb(&le32(j));
                }
            }
            let mut out = [0u8; 32];
            t.squeeze(&mut out);
            out
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// $`x^3+x+5=y`$ as an R1CS (the classic example): witness $`(x,x^2,x^3)`$, input $`y`$.
    pub(crate) fn cubic() -> Ccs {
        // z = (1, y, x, s = x^2, u = x^3).
        let a = vec![(0, 2, 1), (1, 3, 1), (2, 4, 1), (2, 2, 1), (2, 0, 5)];
        let b = vec![(0, 2, 1), (1, 2, 1), (2, 0, 1)];
        let c = vec![(0, 3, 1), (1, 4, 1), (2, 1, 1)];
        Ccs::r1cs(3, 1, 3, a, b, c).unwrap()
    }

    /// Satisfaction, and the refusals of malformed systems and assignments.
    #[test]
    fn systems_and_assignments() {
        let s = cubic();
        assert_eq!(
            (s.rows(), s.inputs(), s.witness_len(), s.columns()),
            (3, 1, 3, 5)
        );
        assert_eq!((s.matrices(), s.degree()), (3, 2));
        assert!(s.is_satisfied(&[35], &[3, 9, 27]).unwrap());
        assert!(!s.is_satisfied(&[36], &[3, 9, 27]).unwrap());
        assert!(!s.is_satisfied(&[35], &[3, 9, 28]).unwrap());
        assert_eq!(s.is_satisfied(&[35], &[3, 9]), Err(Error::Dimension));
        assert_eq!(s.is_satisfied(&[Q], &[3, 9, 27]), Err(Error::Encoding));

        assert_eq!(Ccs::new(0, 1, 1).err(), Some(Error::Dimension));
        assert_eq!(Ccs::new(1, 1, 0).err(), Some(Error::Dimension));
        let mut t = Ccs::new(2, 0, 2).unwrap();
        assert_eq!(t.add_matrix(vec![(2, 0, 1)]), Err(Error::Index));
        assert_eq!(t.add_matrix(vec![(0, 3, 1)]), Err(Error::Index));
        assert_eq!(t.add_matrix(vec![(0, 1, Q)]), Err(Error::Encoding));
        assert!(matches!(
            t.add_matrix(vec![(0, 1, 1), (0, 1, 2)]),
            Err(Error::Parameter(_))
        ));
        assert_eq!(t.add_matrix(vec![(1, 2, 4), (0, 1, 0)]), Ok(0));
        assert_eq!(t.matrix(0), &[(1, 2, 4)]);
        assert_eq!(t.add_term(1, &[1]), Err(Error::Index));
        assert_eq!(t.add_term(Q, &[0]), Err(Error::Encoding));
        assert!(matches!(t.add_term(1, &[]), Err(Error::Parameter(_))));
        assert!(matches!(t.add_term(1, &[0; 17]), Err(Error::Parameter(_))));
        // A term of degree 3: (4 w_1)^3 = 0 on row 1, so w_1 = 0.
        t.add_term(1, &[0, 0, 0]).unwrap();
        assert!(t.is_satisfied(&[], &[5, 0]).unwrap());
        assert!(!t.is_satisfied(&[], &[5, 1]).unwrap());
    }
}
