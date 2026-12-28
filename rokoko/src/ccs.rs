//! Customizable constraint systems over $`\mathbb Z_q`$ (Setty, Thaler and Wahby,
//! "Customizable constraint systems for succinct arguments"): the statements of
//! [`super::Prover::prove_ccs`]. They capture R1CS ([`Ccs::r1cs`]), AIR ([`Ccs::air`]) and
//! Plonkish ([`Ccs::plonkish`]) constraints, so any NP relation, after an arithmetization over
//! $`\mathbb Z_q`$.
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
/// $`(1,\{A,B\})`$ and $`(-1,\{C\})`$ ([`Ccs::r1cs`]). [`Ccs::air`] and [`Ccs::plonkish`] build
/// the systems of AIR and Plonkish descriptions.
#[derive(Clone, Debug)]
pub struct Ccs {
    rows: usize,
    inputs: usize,
    witness: usize,
    /// Nonzero entries (row, column, value), sorted by row and column, without repetition.
    matrices: Vec<Vec<(u32, u32, u64)>>,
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
        a: impl IntoIterator<Item = (usize, usize, u64)>,
        b: impl IntoIterator<Item = (usize, usize, u64)>,
        c: impl IntoIterator<Item = (usize, usize, u64)>,
    ) -> Result<Self, Error> {
        let mut s = Self::new(rows, inputs, witness)?;
        let (a, b, c) = (s.add_matrix(a)?, s.add_matrix(b)?, s.add_matrix(c)?);
        s.add_term(1, &[a, b])?;
        s.add_term(Q - 1, &[c])?;
        Ok(s)
    }

    /// An AIR (algebraic intermediate representation) of `steps` rows of `width` registers.
    /// The witness is the trace by rows, register $`j`$ of row $`i`$ at witness entry
    /// $`i\cdot\mathit{width}+j`$. Every transition polynomial $`f_l`$ vanishes on each pair of
    /// consecutive rows, $`f_l(W_i,W_{i+1})=0`$ for $`i<\mathit{steps}-1`$, and public input
    /// $`k`$ is the cell `boundary[k]` (row, register). A transition polynomial is a list of
    /// monomials (coefficient, multiset of variables) in $`2\cdot\mathit{width}`$ variables:
    /// variable $`j<\mathit{width}`$ is register $`j`$ of the row, variable
    /// $`\mathit{width}+j`$ register $`j`$ of the next row, and a monomial without variables is a
    /// constant. The system has $`|f|(\mathit{steps}-1)+|\mathit{boundary}|`$ rows. Fails with
    /// [`Error::Dimension`] for fewer than two steps or no register, with [`Error::Index`] for a
    /// variable or a boundary cell outside the trace, with [`Error::Encoding`] for a coefficient
    /// that is not a residue, and with [`Error::Parameter`] for a monomial of more than
    /// [`MAX_CCS_DEGREE`] variables.
    pub fn air(
        steps: usize,
        width: usize,
        transitions: &[Vec<(u64, Vec<usize>)>],
        boundary: &[(usize, usize)],
    ) -> Result<Self, Error> {
        if steps < 2 || width == 0 {
            return Err(Error::Dimension);
        }
        let trace = steps.checked_mul(width).ok_or(Error::Dimension)?;
        let transition_rows = (steps - 1)
            .checked_mul(transitions.len())
            .ok_or(Error::Dimension)?;
        let rows = transition_rows
            .checked_add(boundary.len())
            .ok_or(Error::Dimension)?;
        let mut s = Self::new(rows, boundary.len(), trace)?;
        let inputs = boundary.len();
        let cell = |i: usize, j: usize| 1 + inputs + i * width + j;
        for (l, f) in transitions.iter().enumerate() {
            let row = |i: usize| l * (steps - 1) + i;
            // One selection matrix per variable that f_l uses, and one for its constants.
            let mut chosen: Vec<Option<usize>> = vec![None; 2 * width];
            let mut constant = None;
            for (c, vars) in f {
                if vars.iter().any(|&v| v >= 2 * width) {
                    return Err(Error::Index);
                }
                let mut set = Vec::with_capacity(vars.len().max(1));
                if vars.is_empty() {
                    let j = match constant {
                        Some(j) => j,
                        None => {
                            let j = s.add_matrix((0..steps - 1).map(|i| (row(i), 0, 1)))?;
                            constant = Some(j);
                            j
                        }
                    };
                    set.push(j);
                }
                for &v in vars {
                    let j = match chosen[v] {
                        Some(j) => j,
                        None => {
                            let (next, register) = (v / width, v % width);
                            let j = s.add_matrix(
                                (0..steps - 1).map(|i| (row(i), cell(i + next, register), 1)),
                            )?;
                            chosen[v] = Some(j);
                            j
                        }
                    };
                    set.push(j);
                }
                s.add_term(*c, &set)?;
            }
        }
        if !boundary.is_empty() {
            if boundary.iter().any(|&(i, j)| i >= steps || j >= width) {
                return Err(Error::Index);
            }
            // Row transition_rows + k: W_{i_k, j_k} - x_k = 0.
            let entries = boundary.iter().enumerate().flat_map(|(k, &(i, j))| {
                [
                    (transition_rows + k, cell(i, j), 1),
                    (transition_rows + k, 1 + k, Q - 1),
                ]
            });
            let j = s.add_matrix(entries)?;
            s.add_term(1, &[j])?;
        }
        Ok(s)
    }

    /// A Plonkish system of gates over `columns` cells per row. Row $`i`$ is `rows[i]`: its
    /// cells, cell $`c`$ being entry `cells[c]` of $`z=(1,x,w)`$, so that cells wired to one entry
    /// are equal (the copy constraints), and one selector per monomial. It asserts
    /// $`\sum_ls_l(i)\prod_{c\in M_l}z_{\mathit{cells}(i,c)}=0`$ for the `monomials` $`M_l`$,
    /// multisets of cells, empty for a constant. PLONK's gate
    /// $`q_La+q_Rb+q_Oc+q_Mab+q_C=0`$ is three cells and the monomials $`\{a\}`$, $`\{b\}`$,
    /// $`\{c\}`$, $`\{a,b\}`$ and $`\{\}`$. Fails with [`Error::Dimension`] for no row, a row of
    /// another number of cells or selectors, or the sizes of [`Ccs::new`], with [`Error::Index`]
    /// for a cell index of no column or a cell outside $`z`$, with [`Error::Encoding`] for a
    /// selector that is not a residue, and with [`Error::Parameter`] for a monomial of more than
    /// [`MAX_CCS_DEGREE`] cells.
    pub fn plonkish(
        inputs: usize,
        witness: usize,
        columns: usize,
        monomials: &[Vec<usize>],
        rows: &[(Vec<usize>, Vec<u64>)],
    ) -> Result<Self, Error> {
        if rows
            .iter()
            .any(|(cells, sel)| cells.len() != columns || sel.len() != monomials.len())
        {
            return Err(Error::Dimension);
        }
        if monomials.iter().flatten().any(|&c| c >= columns) {
            return Err(Error::Index);
        }
        let mut s = Self::new(rows.len(), inputs, witness)?;
        // Selection matrices of the cells, made when a monomial needs one.
        let mut cell_matrix: Vec<Option<usize>> = vec![None; columns];
        for (l, monomial) in monomials.iter().enumerate() {
            // The monomial's selector scales its first factor (or the constant column).
            let first = s.add_matrix(rows.iter().enumerate().map(|(i, (cells, sel))| {
                let column = monomial.first().map_or(0, |&c| cells[c]);
                (i, column, sel[l])
            }))?;
            let mut set = vec![first];
            for &c in monomial.iter().skip(1) {
                let j = match cell_matrix[c] {
                    Some(j) => j,
                    None => {
                        let j = s.add_matrix(
                            rows.iter()
                                .enumerate()
                                .map(|(i, (cells, _))| (i, cells[c], 1)),
                        )?;
                        cell_matrix[c] = Some(j);
                        j
                    }
                };
                set.push(j);
            }
            s.add_term(1, &set)?;
        }
        Ok(s)
    }

    /// Add the matrix of `entries` (row, column, value), in any order, and return its index.
    /// Zero values are dropped, and each entry takes 16 bytes. Fails with [`Error::Index`] for an
    /// entry outside the matrix, with [`Error::Encoding`] for a value that is not a residue, with
    /// [`Error::Parameter`] for two entries at one place, and with [`Error::Dimension`] once the
    /// system has $`2^{32}-1`$ matrices, the most that its digest's `LE32` count can hold.
    pub fn add_matrix(
        &mut self,
        entries: impl IntoIterator<Item = (usize, usize, u64)>,
    ) -> Result<usize, Error> {
        if self.matrices.len() >= u32::MAX as usize {
            return Err(Error::Dimension);
        }
        let columns = self.columns();
        let entries = entries.into_iter();
        let mut m = Vec::with_capacity(entries.size_hint().0);
        for (row, column, value) in entries {
            if row >= self.rows || column >= columns {
                return Err(Error::Index);
            }
            if value >= Q {
                return Err(Error::Encoding);
            }
            if value != 0 {
                // Below 2^30, so 32 bits hold them.
                m.push((row as u32, column as u32, value));
            }
        }
        m.sort_unstable_by_key(|&(r, c, _)| (r, c));
        if m.windows(2).any(|p| (p[0].0, p[0].1) == (p[1].0, p[1].1)) {
            return Err(Error::Parameter("two entries of a matrix at one place"));
        }
        // An iterator of unknown length leaves the room of its growth.
        m.shrink_to_fit();
        self.matrices.push(m);
        self.digest = OnceLock::new();
        Ok(self.matrices.len() - 1)
    }

    /// Add the term $`c\bigcirc_{j\in S}M_jz`$ for the multiset `matrices` of indices. Fails
    /// with [`Error::Index`] for an index of no matrix, with [`Error::Encoding`] for a
    /// coefficient that is not a residue, with [`Error::Parameter`] for no matrix or more than
    /// [`MAX_CCS_DEGREE`], and with [`Error::Dimension`] once the system has $`2^{32}-1`$ terms,
    /// the most that its digest's `LE32` count can hold.
    pub fn add_term(&mut self, coefficient: u64, matrices: &[usize]) -> Result<(), Error> {
        if self.terms.len() >= u32::MAX as usize {
            return Err(Error::Dimension);
        }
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
        Ok(self.satisfied_by(&self.products(inputs, witness, self.rows)))
    }

    pub(crate) fn matrix(&self, j: usize) -> &[(u32, u32, u64)] {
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

    /// The products $`M_jz`$, one vector of residues per matrix, padded with zeros to `len`
    /// entries ($`m`$ or more).
    pub(crate) fn products(&self, inputs: &[u64], witness: &[u64], len: usize) -> Vec<Vec<u64>> {
        debug_assert!(len >= self.rows);
        let z = |c: usize| match c {
            0 => 1,
            c if c <= self.inputs => inputs[c - 1],
            c => witness[c - 1 - self.inputs],
        };
        self.matrices
            .iter()
            .map(|m| {
                let mut v = vec![0u64; len];
                for &(row, column, value) in m {
                    let row = row as usize;
                    v[row] = add(v[row], mul(value, z(column as usize)));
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
            // Every count and index fits: the dimensions are at most 2^30 (`new`), the numbers
            // of matrices and terms below 2^32 (`add_matrix`, `add_term`), so the encoding
            // parses uniquely.
            let le32 = |x: usize| {
                u32::try_from(x)
                    .expect("bounded when the system was built")
                    .to_le_bytes()
            };
            for x in [self.rows, self.inputs, self.witness, self.matrices.len()] {
                t.absorb(&le32(x));
            }
            let mut buf = Vec::with_capacity(15 * 4096);
            for m in &self.matrices {
                t.absorb(&(m.len() as u64).to_le_bytes());
                for chunk in m.chunks(4096) {
                    buf.clear();
                    for &(row, column, value) in chunk {
                        buf.extend_from_slice(&row.to_le_bytes());
                        buf.extend_from_slice(&column.to_le_bytes());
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

    /// Fibonacci as an AIR: registers $`(F_i,F_{i+1})`$, transitions $`a'=b`$ and $`b'=a+b`$,
    /// and the boundary $`F_0=F_1=1`$ and the output.
    pub(crate) fn fibonacci(steps: usize) -> (Ccs, Vec<u64>, Vec<u64>) {
        let transitions = vec![
            vec![(1, vec![2]), (Q - 1, vec![1])],
            vec![(1, vec![3]), (Q - 1, vec![0]), (Q - 1, vec![1])],
        ];
        let boundary = [(0, 0), (0, 1), (steps - 1, 1)];
        let s = Ccs::air(steps, 2, &transitions, &boundary).unwrap();
        let mut trace = vec![1u64, 1];
        for i in 1..steps {
            let (a, b) = (trace[2 * i - 2], trace[2 * i - 1]);
            trace.extend([b, add(a, b)]);
        }
        let inputs = vec![1, 1, trace[2 * steps - 1]];
        (s, inputs, trace)
    }

    /// PLONK's gate: $`x\cdot x=s`$, $`s\cdot x=u`$, $`u+x+5=y`$ over $`z=(1,y,x,s,u)`$.
    pub(crate) fn plonk_cubic() -> Ccs {
        let monomials = vec![vec![0], vec![1], vec![2], vec![0, 1], vec![]];
        let rows = vec![
            (vec![2, 2, 3], vec![0, 0, Q - 1, 1, 0]),
            (vec![3, 2, 4], vec![0, 0, Q - 1, 1, 0]),
            (vec![4, 2, 1], vec![1, 1, Q - 1, 0, 5]),
        ];
        Ccs::plonkish(1, 3, 3, &monomials, &rows).unwrap()
    }

    /// The constructors' systems hold exactly for their assignments.
    #[test]
    fn air_and_plonkish_systems() {
        let (s, x, w) = fibonacci(20);
        assert_eq!((s.rows(), s.inputs(), s.witness_len()), (2 * 19 + 3, 3, 40));
        assert!(s.is_satisfied(&x, &w).unwrap());
        let mut wrong = x.clone();
        wrong[2] = add(wrong[2], 1);
        assert!(!s.is_satisfied(&wrong, &w).unwrap());
        let mut bad = w.clone();
        bad[21] = add(bad[21], 1);
        assert!(!s.is_satisfied(&x, &bad).unwrap());
        // A counter with a constant and a square: a' = a + 1, b' = b^2.
        let t = Ccs::air(
            4,
            2,
            &[
                vec![(1, vec![2]), (Q - 1, vec![0]), (Q - 1, vec![])],
                vec![(1, vec![3]), (Q - 1, vec![1, 1])],
            ],
            &[(0, 1)],
        )
        .unwrap();
        assert!(t.is_satisfied(&[3], &[0, 3, 1, 9, 2, 81, 3, 6561]).unwrap());
        assert!(!t.is_satisfied(&[3], &[0, 3, 1, 9, 2, 81, 4, 6561]).unwrap());
        assert_eq!(Ccs::air(1, 2, &[], &[(0, 0)]).err(), Some(Error::Dimension));
        assert_eq!(
            Ccs::air(3, 2, &[vec![(1, vec![4])]], &[]).err(),
            Some(Error::Index)
        );
        assert_eq!(Ccs::air(3, 2, &[], &[(3, 0)]).err(), Some(Error::Index));
        assert!(matches!(
            Ccs::air(3, 2, &[vec![(1, vec![0; 17])]], &[]),
            Err(Error::Parameter(_))
        ));

        let p = plonk_cubic();
        assert!(p.is_satisfied(&[35], &[3, 9, 27]).unwrap());
        assert!(!p.is_satisfied(&[36], &[3, 9, 27]).unwrap());
        assert!(!p.is_satisfied(&[35], &[3, 9, 26]).unwrap());
        let monomials = vec![vec![0, 1]];
        assert_eq!(
            Ccs::plonkish(0, 2, 2, &monomials, &[(vec![1, 2], vec![])]).err(),
            Some(Error::Dimension)
        );
        assert_eq!(
            Ccs::plonkish(0, 2, 2, &[vec![2]], &[(vec![1, 2], vec![1])]).err(),
            Some(Error::Index)
        );
        assert_eq!(
            Ccs::plonkish(0, 2, 2, &monomials, &[(vec![1, 3], vec![1])]).err(),
            Some(Error::Index)
        );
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
