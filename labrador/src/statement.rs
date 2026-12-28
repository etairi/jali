//! The principal relation of BS23 §5.1: witness vectors $`s_1,\dots,s_r\in\mathcal R_q^n`$
//! with $`\sum_i\|s_i\|^2\le\beta^2`$ that satisfy dot-product constraints
//! $`f(s)=\sum_{i,j}a_{ij}\langle s_i,s_j\rangle+\sum_i\langle\varphi_i,s_i\rangle-b`$: each
//! constraint of the family $`\mathcal F`$ vanishes in $`\mathcal R_q`$, each of the family
//! $`\mathcal F'`$ has a vanishing constant coefficient. Here
//! $`\langle a,b\rangle=\sum_ka_kb_k\in\mathcal R_q`$, and
//! $`\mathrm{ct}(\langle\sigma_{-1}(a),b\rangle)`$ is the integer dot product of the
//! coefficient vectors, which constant-term constraints can use to express integer relations.
use super::{
    params::{Shape, pair_index},
    ring::{HatSums, Rq},
};
use crate::wipe::Secret;
use crate::{Error, transcript::Transcript};
use std::sync::Arc;

/// A dot-product function $`f(s)=\sum a_{ij}\langle s_i,s_j\rangle+\sum_i\langle\varphi_i,
/// s_i\rangle-b`$. Polynomials are given by their $`d`$ canonical coefficients in $`[0,q)`$.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Constraint {
    /// Terms $`a\langle s_i,s_j\rangle`$ as $`(i,j,a)`$.
    quadratic: Vec<(usize, usize, Vec<u64>)>,
    /// Terms $`\langle\varphi,s_i[o..o+\ell]\rangle`$.
    linear: Vec<Linear>,
    /// $`b`$. A constant-term constraint uses only its constant coefficient.
    constant: Vec<u64>,
}

impl Constraint {
    /// A constraint $`f(s)=-b`$ with no terms yet, for the $`d`$ coefficients of $`b`$.
    pub fn new(constant: Vec<u64>) -> Self {
        Self {
            constant,
            ..Self::default()
        }
    }

    /// Add $`a\langle s_i,s_j\rangle`$.
    pub fn quadratic(mut self, i: usize, j: usize, a: Vec<u64>) -> Self {
        self.quadratic.push((i, j, a));
        self
    }

    /// Add $`\langle\varphi,s_i[o..o+\ell]\rangle`$ for the $`\ell d`$ coefficients of
    /// $`\varphi`$, starting at polynomial $`o`$ of $`s_i`$.
    pub fn linear(mut self, i: usize, offset: usize, phi: Vec<u64>) -> Self {
        self.linear.push(Linear {
            vector: i,
            offset,
            phi: Phi::Dense(phi),
        });
        self
    }

    /// Add $`\langle c\,M_{k,J},s_i[o..o+|J|]\rangle`$: the polynomials `columns` $`J`$ of row
    /// `row` $`k`$ of the public matrix `matrix`, times the scalar `scale` $`c\in[0,q)`$,
    /// starting at polynomial $`o`$ of $`s_i`$. The same constraint as [`Constraint::linear`]
    /// with those coefficients, and the same proofs, but the products take the matrix's
    /// transforms instead of transforming the coefficients again.
    pub fn matrix_row(
        mut self,
        i: usize,
        offset: usize,
        matrix: &Arc<PublicMatrix>,
        row: usize,
        columns: core::ops::Range<usize>,
        scale: u64,
    ) -> Self {
        self.linear.push(Linear {
            vector: i,
            offset,
            phi: Phi::Row {
                matrix: matrix.clone(),
                row,
                columns,
                scale,
            },
        });
        self
    }

    fn check(&self, ring: &Rq, r: usize, n: usize) -> Result<(), Error> {
        let (q, d) = (ring.modulus(), ring.degree());
        let canonical = |p: &[u64]| p.iter().all(|x| *x < q);
        if self.constant.len() != d || !canonical(&self.constant) {
            return Err(Error::Dimension);
        }
        for (i, j, a) in &self.quadratic {
            if *i >= r || *j >= r {
                return Err(Error::Index);
            }
            if a.len() != d || !canonical(a) {
                return Err(Error::Dimension);
            }
        }
        for term in &self.linear {
            if term.vector >= r {
                return Err(Error::Index);
            }
            let len = match &term.phi {
                Phi::Dense(phi) => {
                    if phi.is_empty() || phi.len() % d != 0 || !canonical(phi) {
                        return Err(Error::Dimension);
                    }
                    phi.len() / d
                }
                Phi::Row {
                    matrix,
                    row,
                    columns,
                    scale,
                } => {
                    if !matrix.ring.same_domain(ring) || *scale >= q {
                        return Err(Error::Dimension);
                    }
                    if *row >= matrix.rows || columns.is_empty() || columns.end > matrix.columns {
                        return Err(Error::Index);
                    }
                    columns.len()
                }
            };
            if term.offset.checked_add(len).is_none_or(|end| end > n) {
                return Err(Error::Index);
            }
        }
        Ok(())
    }

    /// The canonical encoding absorbed into the transcript: counts and indices as `LE32`,
    /// coefficients as `LE64`. A constant-term constraint has one constant coefficient. A term
    /// of a public matrix is encoded by the coefficients that it stands for, as
    /// [`Constraint::linear`] with them would be.
    fn encode(&self, ring: &Rq, out: &mut Vec<u8>, full: bool) -> Result<(), Error> {
        let coeffs = |out: &mut Vec<u8>, p: &[u64]| {
            for x in p {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
        le32(out, self.quadratic.len())?;
        for (i, j, a) in &self.quadratic {
            le32(out, *i)?;
            le32(out, *j)?;
            coeffs(out, a);
        }
        le32(out, self.linear.len())?;
        let d = ring.degree();
        for term in &self.linear {
            le32(out, term.vector)?;
            le32(out, term.offset)?;
            match &term.phi {
                Phi::Dense(phi) => {
                    le32(out, phi.len())?;
                    coeffs(out, phi);
                }
                Phi::Row {
                    matrix,
                    row,
                    columns,
                    scale,
                } => {
                    le32(out, columns.len() * d)?;
                    let mut scaled = vec![0u64; d];
                    for col in columns.clone() {
                        let poly = matrix.poly(*row, col);
                        if *scale == 1 {
                            coeffs(out, poly);
                        } else {
                            scaled.copy_from_slice(poly);
                            ring.scale_assign(&mut scaled, *scale);
                            coeffs(out, &scaled);
                        }
                    }
                }
            }
        }
        if full {
            coeffs(out, &self.constant);
        } else {
            coeffs(out, &self.constant[..1]);
        }
        Ok(())
    }
}

/// `x` as `LE32` into `out`, or [`Error::Dimension`] from $`2^{32}`$ on: the counts, indices
/// and lengths of a statement's encoding, which no statement that fits in memory reaches.
fn le32(out: &mut Vec<u8>, x: usize) -> Result<(), Error> {
    let x = u32::try_from(x).map_err(|_| Error::Dimension)?;
    out.extend_from_slice(&x.to_le_bytes());
    Ok(())
}

/// A term $`\langle\varphi,s_i[o..o+\ell]\rangle`$ of a constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Linear {
    vector: usize,
    offset: usize,
    phi: Phi,
}

/// The $`\ell`$ polynomials $`\varphi`$ of a [`Linear`] term.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Phi {
    /// Their $`\ell d`$ coefficients.
    Dense(Vec<u64>),
    /// `scale` times the polynomials `columns` of row `row` of `matrix`.
    Row {
        matrix: Arc<PublicMatrix>,
        row: usize,
        columns: core::ops::Range<usize>,
        scale: u64,
    },
}

impl Phi {
    /// The scale of a term of a public matrix, 1 for dense polynomials.
    fn scale(&self) -> u64 {
        match self {
            Phi::Dense(_) => 1,
            Phi::Row { scale, .. } => *scale,
        }
    }
}

/// A public matrix of polynomials that constraints refer to by rows
/// ([`Constraint::matrix_row`]): its coefficients and their transforms, computed once, so that
/// the statements that share it, and their proofs and verifications, take the transforms
/// without computing them again. It is public data, as the statements are.
pub struct PublicMatrix {
    ring: Arc<Rq>,
    rows: usize,
    columns: usize,
    /// The $`rcd`$ canonical coefficients, row after row.
    coefficients: Vec<u64>,
    /// The transforms of the $`rc`$ polynomials in the same order, [`Rq::hat_len`] words each.
    hats: Vec<u64>,
}

impl PublicMatrix {
    /// The matrix of `rows` rows of `columns` polynomials over `ring`, from their canonical
    /// coefficients in $`[0,q)`$, row after row and $`d`$ for each polynomial. Computes the
    /// transforms of all its polynomials (in parallel with `parallel`). Fails with
    /// [`Error::Dimension`] on an empty matrix, a wrong number of coefficients or one outside
    /// $`[0,q)`$.
    pub fn new(
        ring: &Arc<Rq>,
        rows: usize,
        columns: usize,
        coefficients: Vec<u64>,
    ) -> Result<Arc<Self>, Error> {
        let (q, d, k) = (ring.modulus(), ring.degree(), ring.hat_len());
        let polys = rows.checked_mul(columns).ok_or(Error::Dimension)?;
        if polys == 0
            || polys.checked_mul(d) != Some(coefficients.len())
            || coefficients.iter().any(|x| *x >= q)
        {
            return Err(Error::Dimension);
        }
        let hats = crate::par::map(rows, |row| {
            let mut out = vec![0u64; columns * k];
            for (col, hat) in out.chunks_exact_mut(k).enumerate() {
                let at = (row * columns + col) * d;
                ring.ntt_into(&coefficients[at..at + d], hat);
            }
            out
        })
        .concat();
        Ok(Arc::new(Self {
            ring: ring.clone(),
            rows,
            columns,
            coefficients,
            hats,
        }))
    }

    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of polynomials in a row.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// The coefficients of the polynomial in row `row` and column `col`.
    fn poly(&self, row: usize, col: usize) -> &[u64] {
        let d = self.ring.degree();
        let at = (row * self.columns + col) * d;
        &self.coefficients[at..at + d]
    }

    /// The transform of the polynomial in row `row` and column `col`.
    fn hat(&self, row: usize, col: usize) -> &[u64] {
        let k = self.ring.hat_len();
        let at = (row * self.columns + col) * k;
        &self.hats[at..at + k]
    }
}

impl core::fmt::Debug for PublicMatrix {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PublicMatrix")
            .field("rows", &self.rows)
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// Matrices are equal when their rings and coefficients are: the transforms follow.
impl PartialEq for PublicMatrix {
    fn eq(&self, other: &Self) -> bool {
        self.ring.same_domain(&other.ring)
            && (self.rows, self.columns) == (other.rows, other.columns)
            && self.coefficients == other.coefficients
    }
}

impl Eq for PublicMatrix {}

/// A statement of the principal relation: the ring, the multiplicity $`r`$, the rank $`n`$,
/// the bound $`\beta^2`$ on $`\sum_i\|s_i\|^2`$, and the two families of constraints.
#[derive(Clone, Debug)]
pub struct Statement {
    ring: Arc<Rq>,
    r: usize,
    n: usize,
    norm_sq: u128,
    full: Vec<Constraint>,
    constant_term: Vec<Constraint>,
}

/// The largest witness of any level, $`2^{24}`$ coefficients.
pub const MAX_WITNESS_COEFFICIENTS: usize = 1 << 24;
/// The largest multiplicity of any level.
pub const MAX_MULTIPLICITY: usize = 1024;

impl Statement {
    /// A statement over `ring` with `multiplicity` vectors of `rank` polynomials and the bound
    /// `norm_bound_squared` on $`\sum_i\|s_i\|^2`$ (centred coefficients), with no constraints.
    pub fn new(
        ring: Arc<Rq>,
        multiplicity: usize,
        rank: usize,
        norm_bound_squared: u128,
    ) -> Result<Self, Error> {
        if multiplicity == 0
            || multiplicity > MAX_MULTIPLICITY
            || rank == 0
            || multiplicity
                .checked_mul(rank)
                .and_then(|x| x.checked_mul(ring.degree()))
                .is_none_or(|x| x > MAX_WITNESS_COEFFICIENTS)
        {
            return Err(Error::Dimension);
        }
        Ok(Self {
            ring,
            r: multiplicity,
            n: rank,
            norm_sq: norm_bound_squared,
            full: Vec::new(),
            constant_term: Vec::new(),
        })
    }

    /// Add a constraint that must vanish in $`\mathcal R_q`$.
    pub fn push(&mut self, constraint: Constraint) -> Result<(), Error> {
        constraint.check(&self.ring, self.r, self.n)?;
        self.full.push(constraint);
        Ok(())
    }

    /// Add a constraint whose constant coefficient must vanish. Only the constant coefficient
    /// of its $`b`$ matters.
    pub fn push_constant_term(&mut self, constraint: Constraint) -> Result<(), Error> {
        constraint.check(&self.ring, self.r, self.n)?;
        self.constant_term.push(constraint);
        Ok(())
    }

    /// The ring.
    pub fn ring(&self) -> &Arc<Rq> {
        &self.ring
    }

    /// The number of witness vectors.
    pub fn multiplicity(&self) -> usize {
        self.r
    }

    /// The number of polynomials of each witness vector.
    pub fn rank(&self) -> usize {
        self.n
    }

    pub(crate) fn shape(&self) -> Shape {
        Shape {
            r: self.r,
            n: self.n,
            norm_sq: self.norm_sq,
        }
    }

    /// Absorb the statement: $`q,d,r,n,\beta^2`$, then the full constraints and the
    /// constant-term constraints, each family preceded by its count.
    pub(crate) fn absorb(&self, transcript: &mut Transcript) -> Result<(), Error> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.ring.modulus().to_le_bytes());
        for x in [self.ring.degree(), self.r, self.n] {
            le32(&mut out, x)?;
        }
        out.extend_from_slice(&self.norm_sq.to_le_bytes());
        for (family, full) in [(&self.full, true), (&self.constant_term, false)] {
            le32(&mut out, family.len())?;
            for c in family {
                c.encode(&self.ring, &mut out, full)?;
                if out.len() >= 1 << 16 {
                    transcript.absorb(&out);
                    out.clear();
                }
            }
        }
        transcript.absorb(&out);
        Ok(())
    }

    /// Whether `witness` satisfies the statement: [`Error::Witness`] if not, with no
    /// indication of which condition fails.
    pub fn check(&self, witness: &Witness) -> Result<(), Error> {
        let derived = self.derive(witness)?;
        // Each constraint on its own (in parallel with `parallel`).
        let (hats, pairs) = (&derived.hats, &derived.pairs);
        let ok = crate::par::map(self.full.len() + self.constant_term.len(), |j| {
            let (c, full) = match j.checked_sub(self.full.len()) {
                None => (&self.full[j], true),
                Some(l) => (&self.constant_term[l], false),
            };
            holds(
                &self.ring,
                c,
                full,
                &evaluate(&self.ring, c, hats, pairs, self.r),
            )
        });
        if ok.iter().any(|ok| !ok) {
            return Err(Error::Witness);
        }
        Ok(())
    }

    /// The dimensions and the norm of [`Statement::check`], and what the prover's first level
    /// derives from `witness`: its transforms, pair products and norm. The constraints are left
    /// to that level, which checks them from the transforms of their polynomials that it
    /// computes for the aggregation anyway ([`Relation::aggregate_checking`]).
    pub(crate) fn derive(&self, witness: &Witness) -> Result<Derived, Error> {
        let (ring, d) = (&self.ring, self.ring.degree());
        if witness.vectors.len() != self.r || witness.vectors.iter().any(|v| v.len() != self.n * d)
        {
            return Err(Error::Dimension);
        }
        let norm: u128 = witness
            .vectors
            .iter()
            .map(|v| ring.norm_sq(v))
            .fold(0, u128::saturating_add);
        if norm > self.norm_sq {
            return Err(Error::Witness);
        }
        let hats: Secret<Vec<Vec<u64>>> = Secret::new(crate::par::map(self.r, |i| {
            ring.ntt_many(&witness.vectors[i])
        }));
        let pairs = Secret::new(all_pairs(ring, &hats));
        Ok(Derived {
            hats,
            pairs,
            norm_sq: norm,
            unchecked: true,
        })
    }
}

/// Whether `value` $`=f(s)+b`$ of `c` satisfies it: the full polynomial equals the constant
/// $`b`$ for a constraint of $`\mathcal F`$ (`full`), the constant coefficient for one of
/// $`\mathcal F'`$.
fn holds(ring: &Rq, c: &Constraint, full: bool, value: &[u64]) -> bool {
    if full {
        let mut value = value.to_vec();
        ring.sub_assign(&mut value, &c.constant);
        value.iter().all(|x| *x == 0)
    } else {
        value[0] == c.constant[0]
    }
}

/// What a prover level derives from its witness before anything else: the transforms of the
/// vectors, their pair products $`\langle s_i,s_j\rangle`$ ([`all_pairs`]) and the squared
/// norm, the transforms and products wiped on drop.
pub(crate) struct Derived {
    pub(crate) hats: Secret<Vec<Vec<u64>>>,
    pub(crate) pairs: Secret<Vec<Vec<u64>>>,
    pub(crate) norm_sq: u128,
    /// Whether the constraints are still to be checked ([`Statement::derive`]).
    pub(crate) unchecked: bool,
}

impl Derived {
    /// The transforms, pair products and squared norm of `witness`.
    pub(crate) fn of(ring: &Rq, witness: &[Secret<Vec<u64>>]) -> Self {
        let hats: Secret<Vec<Vec<u64>>> =
            Secret::new(witness.iter().map(|v| ring.ntt_many(v)).collect());
        let pairs = Secret::new(all_pairs(ring, &hats));
        let norm_sq = witness
            .iter()
            .map(|v| ring.norm_sq(v))
            .fold(0, u128::saturating_add);
        Self {
            hats,
            pairs,
            norm_sq,
            unchecked: false,
        }
    }
}

/// A witness: $`r`$ vectors of $`nd`$ canonical coefficients, wiped on drop.
#[derive(Clone)]
pub struct Witness {
    pub(crate) vectors: Vec<Secret<Vec<u64>>>,
}

impl core::fmt::Debug for Witness {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Witness").finish_non_exhaustive()
    }
}

impl Witness {
    /// A witness from centred (or any) integer coefficients, one vector of $`nd`$ of them for
    /// each $`s_i`$, reduced modulo $`q`$.
    pub fn new(ring: &Rq, vectors: Vec<Vec<i64>>) -> Self {
        Self {
            vectors: vectors
                .into_iter()
                .map(|v| {
                    let v = Secret::new(v);
                    Secret::new(v.iter().map(|x| ring.lift(*x)).collect())
                })
                .collect(),
        }
    }
}

/// $`\langle s_i,s_j\rangle`$ for every pair $`i\le j`$, from the transforms.
pub(crate) fn all_pairs(ring: &Rq, hats: &[Vec<u64>]) -> Vec<Vec<u64>> {
    let r = hats.len();
    let mut out = Vec::with_capacity(r * (r + 1) / 2);
    for i in 0..r {
        for j in i..r {
            out.push(ring.inner_hat(&hats[i], &hats[j]));
        }
    }
    out
}

/// $`f(s)+b`$: the quadratic and linear terms of `c` on the witness with transforms `hats`
/// and pair products `pairs`.
fn evaluate(
    ring: &Rq,
    c: &Constraint,
    hats: &[Vec<u64>],
    pairs: &[Vec<u64>],
    r: usize,
) -> Vec<u64> {
    let (d, k) = (ring.degree(), ring.hat_len());
    let mut sums = ScaledSums::default();
    let mut hat = vec![0u64; k];
    for term in &c.linear {
        let witness = &hats[term.vector];
        match &term.phi {
            Phi::Dense(phi) => {
                let sum = sums.get(ring, 1);
                for (x, poly) in phi.chunks_exact(d).enumerate() {
                    let at = (term.offset + x) * k;
                    ring.ntt_into(poly, &mut hat);
                    ring.mac(sum, 0, &hat, &witness[at..at + k]);
                }
            }
            Phi::Row {
                matrix,
                row,
                columns,
                scale,
            } => {
                let sum = sums.get(ring, *scale);
                for (x, col) in columns.clone().enumerate() {
                    let at = (term.offset + x) * k;
                    ring.mac(sum, 0, matrix.hat(*row, col), &witness[at..at + k]);
                }
            }
        }
    }
    value_of(ring, c, pairs, r, &mut sums)
}

/// The sums of products of a constraint's linear terms with the witness, one for each scale
/// $`c`$ of its terms (1 for the dense ones). A term $`c\,M`$ takes the products of the
/// transforms of $`M`$, and its sum is multiplied by $`c`$ out of the transform domain: the
/// sums hold exact residues, so the value is that of the products of $`c\,M`$.
#[derive(Default)]
struct ScaledSums(Vec<(u64, Secret<HatSums>)>);

impl ScaledSums {
    /// The sum of scale `scale`, empty at first.
    fn get(&mut self, ring: &Rq, scale: u64) -> &mut HatSums {
        let at = match self.0.iter().position(|(s, _)| *s == scale) {
            Some(at) => at,
            None => {
                self.0.push((scale, Secret::new(ring.sums(1))));
                self.0.len() - 1
            }
        };
        &mut self.0[at].1
    }

    /// Adds the sums of `other`, scale by scale.
    fn merge(&mut self, ring: &Rq, other: &ScaledSums) {
        for (scale, sum) in &other.0 {
            ring.merge(self.get(ring, *scale), sum);
        }
    }

    /// $`\sum_cc\cdot`$ (the value of the sum of scale $`c`$), which leaves the sums empty.
    fn finish(&mut self, ring: &Rq) -> Vec<u64> {
        let d = ring.degree();
        let (mut total, mut out) = (vec![0u64; d], vec![0u64; d]);
        for (scale, sum) in &mut self.0 {
            ring.finish_into(sum, 0, &mut out);
            if *scale != 1 {
                ring.scale_assign(&mut out, *scale);
            }
            ring.add_assign(&mut total, &out);
        }
        total
    }
}

/// $`f(s)+b`$ of `c` from the pair products `pairs` and the sums `linear` of the products of
/// its linear terms.
fn value_of(
    ring: &Rq,
    c: &Constraint,
    pairs: &[Vec<u64>],
    r: usize,
    linear: &mut ScaledSums,
) -> Vec<u64> {
    let d = ring.degree();
    let mut value = vec![0u64; d];
    for (i, j, a) in &c.quadratic {
        let (lo, hi) = if i <= j { (*i, *j) } else { (*j, *i) };
        ring.add_assign(&mut value, &ring.poly_mul(a, &pairs[pair_index(lo, hi, r)]));
    }
    ring.add_assign(&mut value, &linear.finish(ring));
    value
}

/// An aggregated function $`F(s)=\sum_{i\le j}a_{ij}\langle s_i,s_j\rangle+\sum_i\langle
/// \varphi_i,s_i\rangle-b`$: `quad` holds the nonzero $`a_{ij}`$ as $`(i,j,a_{ij})`$ with
/// $`i\le j`$, each pair once, `phi` the $`r`$ vectors $`\varphi_i`$, `constant` $`b`$.
pub(crate) struct Aggregate {
    pub(crate) quad: Vec<(usize, usize, Vec<u64>)>,
    pub(crate) phi: Vec<Vec<u64>>,
    pub(crate) constant: Vec<u64>,
}

/// A witness as a level knows it: the transforms of its vectors and their pair products.
pub(crate) type Witnessed<'a> = (&'a [Vec<u64>], &'a [Vec<u64>]);

/// What a level needs of the relation it proves.
pub(crate) trait Relation {
    fn shape(&self) -> Shape;
    /// $`|\mathcal F|`$ and $`|\mathcal F'|`$.
    fn full_count(&self) -> usize;
    fn constant_term_count(&self) -> usize;
    /// The constant coefficients $`b'_0`$ of $`\mathcal F'`$.
    fn constant_term_constants(&self) -> Vec<u64>;
    /// The prover's values $`f'(s)+b'`$ of $`\mathcal F'`$, as full polynomials.
    fn constant_term_values(&self, hats: &[Vec<u64>], pairs: &[Vec<u64>]) -> Vec<Vec<u64>>;
    /// $`\sum_k\alpha_kf^{(k)}+\sum_l\gamma_l(f'^{(l)}+b'^{(l)})`$: the constants of
    /// $`\mathcal F'`$ are left out, since the prover's lifted polynomials replace them.
    fn aggregate(&self, alpha: &[Vec<u64>], gamma: &[Vec<u64>]) -> Result<Aggregate, Error>;
    /// [`Relation::aggregate`], which also checks that the witness with transforms and pair
    /// products `witness` satisfies every constraint: [`Error::Witness`] if not. Only the first
    /// level asks this, of the statement of [`Statement::derive`].
    fn aggregate_checking(
        &self,
        alpha: &[Vec<u64>],
        gamma: &[Vec<u64>],
        witness: Witnessed<'_>,
    ) -> Result<Aggregate, Error>;
}

impl Relation for Statement {
    fn shape(&self) -> Shape {
        Statement::shape(self)
    }

    fn full_count(&self) -> usize {
        self.full.len()
    }

    fn constant_term_count(&self) -> usize {
        self.constant_term.len()
    }

    fn constant_term_constants(&self) -> Vec<u64> {
        self.constant_term.iter().map(|c| c.constant[0]).collect()
    }

    fn constant_term_values(&self, hats: &[Vec<u64>], pairs: &[Vec<u64>]) -> Vec<Vec<u64>> {
        crate::par::map(self.constant_term.len(), |j| {
            evaluate(&self.ring, &self.constant_term[j], hats, pairs, self.r)
        })
    }

    fn aggregate(&self, alpha: &[Vec<u64>], gamma: &[Vec<u64>]) -> Result<Aggregate, Error> {
        self.aggregate_with(alpha, gamma, None)
    }

    fn aggregate_checking(
        &self,
        alpha: &[Vec<u64>],
        gamma: &[Vec<u64>],
        witness: Witnessed<'_>,
    ) -> Result<Aggregate, Error> {
        self.aggregate_with(alpha, gamma, Some(witness))
    }
}

impl Statement {
    /// The weighted sum of the constraints, and with `witness` (transforms and pair products)
    /// the check of every constraint on it, as in [`Statement::check`]. The linear terms, which
    /// hold almost all of the work (a transform per polynomial of every $`\varphi`$), are summed
    /// vector by vector, in parallel with `parallel`: each vector's sums are those of the
    /// sequential order, and the sums are exact residues, so the result does not depend on the
    /// threads. The check takes the products of the same transforms with the witness's, in
    /// sums of its own for each constraint and vector, which it adds up: exact residues too.
    fn aggregate_with(
        &self,
        alpha: &[Vec<u64>],
        gamma: &[Vec<u64>],
        witness: Option<Witnessed<'_>>,
    ) -> Result<Aggregate, Error> {
        if alpha.len() != self.full.len() || gamma.len() != self.constant_term.len() {
            return Err(Error::Dimension);
        }
        let ring = &self.ring;
        let (d, k, r, n) = (ring.degree(), ring.hat_len(), self.r, self.n);
        let mut quad: Vec<(usize, usize, Vec<u64>)> = Vec::new();
        let mut constant = vec![0u64; d];
        let weighted: Vec<(&Constraint, &Vec<u64>)> = self
            .full
            .iter()
            .zip(alpha)
            .chain(self.constant_term.iter().zip(gamma))
            .collect();
        let live: Vec<bool> = weighted
            .iter()
            .map(|(_, w)| w.iter().any(|x| *x != 0))
            .collect();
        for (index, ((c, weight), live)) in weighted.iter().zip(&live).enumerate() {
            if !live {
                continue;
            }
            for (i, j, a) in &c.quadratic {
                let (lo, hi) = if i <= j { (*i, *j) } else { (*j, *i) };
                let product = ring.poly_mul(weight, a);
                match quad.iter_mut().find(|(x, y, _)| (*x, *y) == (lo, hi)) {
                    Some((_, _, sum)) => ring.add_assign(sum, &product),
                    None => quad.push((lo, hi, product)),
                }
            }
            if index < self.full.len() {
                ring.add_assign(&mut constant, &ring.poly_mul(weight, &c.constant));
            }
        }
        // For each live constraint, the transform of its weight times each scale of its terms:
        // a term c M of a public matrix takes the products of the transforms of alpha c and M,
        // whose sums leave the transform domain as residues of those of alpha and c M.
        let weights: Vec<Vec<(u64, Vec<u64>)>> = crate::par::map(weighted.len(), |j| {
            let (c, w) = weighted[j];
            let mut out: Vec<(u64, Vec<u64>)> = Vec::new();
            if !live[j] {
                return out;
            }
            for term in &c.linear {
                let scale = term.phi.scale();
                if out.iter().all(|(s, _)| *s != scale) {
                    let mut scaled = w.clone();
                    if scale != 1 {
                        ring.scale_assign(&mut scaled, scale);
                    }
                    out.push((scale, ring.ntt(&scaled)));
                }
            }
            out
        });
        let parts = crate::par::map(r, |i| {
            // The sums of this vector's polynomials, once a constraint has a term in it, and
            // with a witness each constraint's products with it.
            let mut sums = None;
            let mut checks: Vec<ScaledSums> =
                weighted.iter().map(|_| ScaledSums::default()).collect();
            let mut hat = vec![0u64; k];
            for (((c, _), w), check) in weighted.iter().zip(&weights).zip(&mut checks) {
                if w.is_empty() && witness.is_none() {
                    continue;
                }
                for term in &c.linear {
                    if term.vector != i {
                        continue;
                    }
                    let scale = term.phi.scale();
                    let w = w.iter().find(|(s, _)| *s == scale).map(|(_, hat)| hat);
                    let mut add = |x: usize, phi_hat: &[u64]| {
                        if let Some(w) = w {
                            let sums = sums.get_or_insert_with(|| ring.sums(n));
                            ring.mac(sums, term.offset + x, w, phi_hat);
                        }
                        if let Some((hats, _)) = witness {
                            let at = (term.offset + x) * k;
                            ring.mac(check.get(ring, scale), 0, phi_hat, &hats[i][at..at + k]);
                        }
                    };
                    match &term.phi {
                        Phi::Dense(phi) => {
                            for (x, poly) in phi.chunks_exact(d).enumerate() {
                                ring.ntt_into(poly, &mut hat);
                                add(x, &hat);
                            }
                        }
                        Phi::Row {
                            matrix,
                            row,
                            columns,
                            ..
                        } => {
                            for (x, col) in columns.clone().enumerate() {
                                add(x, matrix.hat(*row, col));
                            }
                        }
                    }
                }
            }
            let mut out = vec![0u64; n * d];
            if let Some(mut sums) = sums {
                for (x, o) in out.chunks_exact_mut(d).enumerate() {
                    ring.finish_into(&mut sums, x, o);
                }
            }
            (out, checks)
        });
        let (phi, checks): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        if let Some((_, pairs)) = witness {
            // Each constraint on its own (in parallel with `parallel`).
            let ok = crate::par::map(weighted.len(), |j| {
                let mut linear = ScaledSums::default();
                for part in checks.iter().map(|vector| &vector[j]) {
                    linear.merge(ring, part);
                }
                let c = weighted[j].0;
                let value = value_of(ring, c, pairs, r, &mut linear);
                holds(ring, c, j < self.full.len(), &value)
            });
            if ok.iter().any(|ok| !ok) {
                return Err(Error::Witness);
            }
        }
        Ok(Aggregate {
            quad,
            phi,
            constant,
        })
    }
}

#[cfg(test)]
impl Constraint {
    pub(crate) fn constant_mut(&mut self) -> &mut Vec<u64> {
        &mut self.constant
    }
}

#[cfg(test)]
impl Statement {
    pub(crate) fn full_mut(&mut self) -> &mut Vec<Constraint> {
        &mut self.full
    }
    pub(crate) fn constant_term_mut(&mut self) -> &mut Vec<Constraint> {
        &mut self.constant_term
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The encoding's counts take 32 bits: the largest is written as it is, and the next is
    /// refused instead of being written modulo $`2^{32}`$.
    #[test]
    fn counts_beyond_32_bits_are_refused() {
        let mut out = Vec::new();
        le32(&mut out, 0).unwrap();
        le32(&mut out, u32::MAX as usize).unwrap();
        assert_eq!(out, [0, 0, 0, 0, 255, 255, 255, 255]);
        #[cfg(target_pointer_width = "64")]
        {
            assert!(matches!(le32(&mut out, 1 << 32), Err(Error::Dimension)));
            assert_eq!(out.len(), 8);
        }
    }
}
