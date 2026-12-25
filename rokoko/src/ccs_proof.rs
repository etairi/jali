//! Proofs of [`Ccs`] statements: a sumcheck front end in the manner of SuperSpartan (Setty,
//! Thaler and Wahby) reduces the statement to one evaluation of the committed witness, which
//! the evaluation proof of [`super`] proves. Field challenges lie in the diagonal copy of
//! $`\mathbb F`$, as in the evaluation proof.
//!
//! The witness, padded with zeros to $`n_w=2^k`$ entries (at least 64 and $`\ell+1`$), is packed
//! into $`E=n_w/64`$ ring elements, entry $`64e+j`$ in slot $`j`$ of element $`e`$. Each
//! coefficient of a packed element is $`d_0+Bd_1`$ with $`B=2^{25}`$ and both digits below
//! $`2^{25}`$ in magnitude, and the committed polynomial holds the low digits of element $`e`$
//! at index $`e`$ and the high ones at $`E+e`$, zeros after. With $`z=(w,p)`$ and
//! $`p=(1,x,0,\dots)`$ of length $`n_w`$:
//!
//! 1. A sumcheck over the rows of
//!    $`\sum_x\mathrm{eq}(\tau,x)\sum_ic_i\prod_{j\in S_i}\widetilde{M_jz}(x)=0`$, after which the
//!    prover sends $`v_j=\widetilde{M_jz}(r_x)`$.
//! 2. A sumcheck over the columns of
//!    $`\sum_y a(y)\widetilde z(y)=\sum_j\gamma_jv_j`$ for $`a=\sum_j\gamma_j\widetilde M_j(r_x,\cdot)`$,
//!    the bit that separates $`w`$ from $`p`$ first. The verifier evaluates $`a`$ at the end
//!    itself, in time linear in the number of entries.
//! 3. The prover sends $`T_1=\sum_e\mathrm{eq}(r_e,e)W_e`$ for the packed elements $`W_e`$ and
//!    the element bits $`r_e`$ of $`r_y`$, and the verifier reads $`\widetilde w`$ at $`r_y`$
//!    from its slots.
//! 4. Every slot of a packed element lies in $`\mathbb Z_q`$ if and only if the element is
//!    fixed by $`X\mapsto X^q=-X`$ ($`q\equiv129\bmod256`$), the slot-wise Frobenius. The
//!    claims $`T_1`$ at $`r_e`$ and its conjugate at $`\bar r_e`$ are joined with a challenge
//!    $`\alpha`$, mapped to $`\mathbb F`$ by the slots with challenges $`\delta`$, and a third
//!    sumcheck reduces them to the elements at one point $`r^*`$, which the prover sends.
//! 5. The evaluation proof of the polynomial at $`(r^*,B/(B+1),0,\dots)`$, of value $`T^*/(B+1)`$,
//!    under a context squeezed from this transcript.
use super::{
    Ccs, Commitment, DEGREE, Element, Proof, Prover, PublicParams, RESIDUE_BYTES,
    channel::{Reader, Writer},
    field::{F2, embedded, set_slot, slot},
    gadgets::R,
    mle::{InnerProduct, ProductSum, SplitEq, Tables, eq_eval, eq_table, next_claim},
    ring::{D, Q, SLOTS, center, from_slots, inv, lift, mul},
};
use crate::{
    Error,
    transcript::{Protocol, Transcript},
};

/// $`\log_2B`$ for the digits of the packed coefficients.
const DIGIT_LOG: u32 = 25;

/// $`\log_2`$ of the slots of an element.
const SLOTS_LOG: usize = 6;

/// A witness entry: a residue, or a field element in the tests.
trait Slot: Copy + Default {
    fn field(self) -> F2;

    /// `f` times the entry.
    fn times(self, f: F2) -> F2;
}

impl Slot for u64 {
    #[inline(always)]
    fn field(self) -> F2 {
        F2::from_base(self)
    }

    #[inline(always)]
    fn times(self, f: F2) -> F2 {
        f.mul_base(self)
    }
}

impl Slot for F2 {
    #[inline(always)]
    fn field(self) -> F2 {
        self
    }

    #[inline(always)]
    fn times(self, f: F2) -> F2 {
        f * self
    }
}

/// The dimensions of a statement's proof.
struct Shape {
    /// $`\log_2`$ of the rows, padded to a power of two, at least 2.
    rows_log: usize,
    /// $`\log_2n_w`$.
    witness_log: usize,
}

impl Shape {
    /// Fails with [`Error::Dimension`] if the digits do not fit in the polynomial of `pp`.
    fn new(pp: &PublicParams, ccs: &Ccs) -> Result<Self, Error> {
        let rows_log = ccs.rows().next_power_of_two().max(2).trailing_zeros() as usize;
        let n_w = ccs
            .witness_len()
            .next_power_of_two()
            .max((ccs.inputs() + 1).next_power_of_two())
            .max(SLOTS);
        if 2 * (n_w / SLOTS) > pp.rows() * pp.columns() {
            return Err(Error::Dimension);
        }
        Ok(Self {
            rows_log,
            witness_log: n_w.trailing_zeros() as usize,
        })
    }

    fn witness(&self) -> usize {
        1 << self.witness_log
    }

    fn elements_log(&self) -> usize {
        self.witness_log - SLOTS_LOG
    }
}

/// The coefficients of the committed polynomial: the digits of the packed elements.
fn polynomial<T: Slot>(pp: &PublicParams, w: &[T]) -> Vec<u64> {
    let elements = w.len() / SLOTS;
    let base = 1i64 << DIGIT_LOG;
    let mut out = vec![0u64; pp.coefficients()];
    let mut s = [0u64; D];
    let mut c = [0u64; D];
    for e in 0..elements {
        for (j, &x) in w[e * SLOTS..(e + 1) * SLOTS].iter().enumerate() {
            set_slot(&mut s, j, x.field());
        }
        from_slots(&s, &mut c);
        for (k, &x) in c.iter().enumerate() {
            let x = center(x);
            let d0 = (x + base / 2).rem_euclid(base) - base / 2;
            out[e * D + k] = lift(d0);
            out[(elements + e) * D + k] = lift((x - d0) >> DIGIT_LOG);
        }
    }
    out
}

/// $`\sum_e\mathrm{eq}(r,e)W_e`$ in slots: slot $`j`$ is $`\sum_e\mathrm{eq}(r,e)w_{64e+j}`$.
fn opening<T: Slot>(w: &[T], r: &[F2]) -> R {
    let mut acc = [F2::ZERO; SLOTS];
    for (e, &q) in eq_table(r).iter().enumerate() {
        for (j, a) in acc.iter_mut().enumerate() {
            *a += w[e * SLOTS + j].times(q);
        }
    }
    let mut out = [0u64; D];
    for (j, &a) in acc.iter().enumerate() {
        set_slot(&mut out, j, a);
    }
    out
}

/// The point of the evaluation proof, as (inner, outer) coefficients: bit $`b`$ of an index
/// gets $`r_b`$ below $`\log_2E`$, $`B/(B+1)`$ at $`\log_2E`$ (the digit) and 0 above.
fn point(pp: &PublicParams, r: &[F2]) -> (Vec<Element>, Vec<Element>) {
    point_for(pp.rows(), pp.columns(), r)
}

/// [`point`] for a polynomial of `h` rows and `w` columns.
fn point_for(h: usize, w: usize, r: &[F2]) -> (Vec<Element>, Vec<Element>) {
    let (hl, wl) = (h.trailing_zeros() as usize, w.trailing_zeros() as usize);
    let digit = mul(1 << DIGIT_LOG, inv((1 << DIGIT_LOG) + 1));
    let coordinate = |b: usize| -> Element {
        let f = match b.cmp(&r.len()) {
            std::cmp::Ordering::Less => r[b],
            std::cmp::Ordering::Equal => F2::from_base(digit),
            std::cmp::Ordering::Greater => F2::ZERO,
        };
        let mut c = [0u64; D];
        from_slots(&embedded(f), &mut c);
        c
    };
    // The first layer of a tensor is the most significant bit.
    let inner = (0..hl).map(|k| coordinate(hl - 1 - k)).collect();
    let outer = (0..wl).map(|k| coordinate(hl + wl - 1 - k)).collect();
    (inner, outer)
}

/// The value of the evaluation proof, $`T^*/(B+1)`$, in coefficients.
fn value(t: &R) -> Element {
    let s = inv((1 << DIGIT_LOG) + 1);
    let scaled: R = std::array::from_fn(|k| mul(t[k], s));
    let mut c = [0u64; D];
    from_slots(&scaled, &mut c);
    c
}

/// The transcript after the statement: the set, the system, the input and the commitment.
fn statement(
    pp: &PublicParams,
    ccs: &Ccs,
    inputs: &[u64],
    commitment: &Commitment,
    context: &[u8],
) -> Result<Transcript, Error> {
    let mut t = Transcript::new(Protocol::RokokoCcs, context)?;
    t.absorb(&pp.pp_seed);
    t.absorb_varlen(pp.chain.name.as_bytes())?;
    t.absorb(&ccs.digest());
    let mut buf = Vec::with_capacity(8 * 4096);
    for chunk in inputs.chunks(4096) {
        buf.clear();
        for x in chunk {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        t.absorb(&buf);
    }
    let mut w = Writer::new(t);
    w.uniform(&commitment.root)?;
    Ok(w.t)
}

/// $`a(y)=\sum_j\gamma_j\widetilde M_j(r_x,y)`$ on the witness columns ($`n_w`$ of them) and on
/// the public ones ($`\ell+1`$).
fn column_weights(ccs: &Ccs, rx: &[F2], gamma: &[F2], n_w: usize) -> (Vec<F2>, Vec<F2>) {
    let ex = eq_table(rx);
    let l = ccs.inputs();
    let mut aw = vec![F2::ZERO; n_w];
    let mut ap = vec![F2::ZERO; l + 1];
    for (j, &g) in gamma.iter().enumerate() {
        let mut row = usize::MAX;
        let mut weight = F2::ZERO;
        for &(r, column, value) in ccs.matrix(j) {
            let (r, column) = (r as usize, column as usize);
            if r != row {
                row = r;
                weight = g * ex[r];
            }
            let x = weight.mul_base(value);
            if column <= l {
                ap[column] += x;
            } else {
                aw[column - 1 - l] += x;
            }
        }
    }
    (aw, ap)
}

/// $`\sum_j\gamma_j\widetilde M_j(r_x,r_y)`$ for $`r_y=(lo,hi)`$: witness column $`k`$ at index
/// $`k`$, public column $`c`$ at $`n_w+c`$. The entries come by rows, so each row's sum is
/// weighted once.
fn matrices_at(ccs: &Ccs, gamma: &[F2], rx: &[F2], lo: &[F2], hi: F2) -> F2 {
    let ex = SplitEq::new(rx);
    let ey = SplitEq::new(lo);
    let l = ccs.inputs();
    let witness = hi.one_minus();
    let mut total = F2::ZERO;
    for (j, &g) in gamma.iter().enumerate() {
        let mut sum = F2::ZERO;
        let (mut row, mut aw, mut ap) = (usize::MAX, F2::ZERO, F2::ZERO);
        for &(r, column, value) in ccs.matrix(j) {
            let (r, column) = (r as usize, column as usize);
            if r != row {
                if row != usize::MAX {
                    sum += ex.get(row) * (witness * aw + hi * ap);
                }
                (row, aw, ap) = (r, F2::ZERO, F2::ZERO);
            }
            if column <= l {
                ap += ey.get(column).mul_base(value);
            } else {
                aw += ey.get(column - 1 - l).mul_base(value);
            }
        }
        if row != usize::MAX {
            sum += ex.get(row) * (witness * aw + hi * ap);
        }
        total += g * sum;
    }
    total
}

/// $`\sum_ic_i\prod_{j\in S_i}v_j`$.
fn terms_at(ccs: &Ccs, v: &[F2]) -> F2 {
    ccs.terms().iter().fold(F2::ZERO, |s, (c, set)| {
        s + set.iter().fold(F2::from_base(*c), |p, &j| p * v[j])
    })
}

/// Prove that `witness` satisfies `ccs` with `inputs`. Returns the proof's bytes: the
/// commitment, the length (`LE32`) and bytes of the evaluation proof, and the front end's
/// messages.
pub(crate) fn prove(
    prover: &mut Prover<'_>,
    ccs: &Ccs,
    inputs: &[u64],
    witness: &[u64],
    context: &[u8],
) -> Result<Vec<u8>, Error> {
    ccs.check_assignment(inputs, witness)?;
    let shape = Shape::new(prover.pp, ccs)?;
    let products = ccs.products(inputs, witness, 1 << shape.rows_log);
    if !ccs.satisfied_by(&products) {
        return Err(Error::Witness);
    }
    let tables = Tables::Residues(products);
    prove_unchecked(prover, ccs, inputs, witness.to_vec(), tables, context)
}

/// The proof for the witness `w` and its products $`M_jz`$ in `tables`, not checked: the tests
/// give elements outside $`\mathbb Z_q`$. Memory: the products as residues until the first fold,
/// then halved into field elements; the column weights folded in place; the witness released
/// before the evaluation proof.
fn prove_unchecked<T: Slot>(
    prover: &mut Prover<'_>,
    ccs: &Ccs,
    inputs: &[u64],
    mut w: Vec<T>,
    tables: Tables,
    context: &[u8],
) -> Result<Vec<u8>, Error> {
    let pp = prover.pp;
    let shape = Shape::new(pp, ccs)?;
    let n_w = shape.witness();
    w.resize(n_w, T::default());
    let mut p = Vec::with_capacity(inputs.len() + 1);
    p.push(1u64);
    p.extend_from_slice(inputs);
    let (commitment, committed) = prover.commit(polynomial(pp, &w))?;
    let mut ch = Writer::new(statement(pp, ccs, inputs, &commitment, context)?);
    let fields =
        |ch: &mut Writer, n: usize| (0..n).map(|_| ch.field()).collect::<Result<Vec<_>, _>>();

    // 1. The rows.
    let m = 1 << shape.rows_log;
    let tau = fields(&mut ch, shape.rows_log)?;
    let tables = match tables {
        Tables::Residues(mut v) => {
            v.iter_mut().for_each(|t| t.resize(m, 0));
            Tables::Residues(v)
        }
        Tables::Fields(mut v) => {
            v.iter_mut().for_each(|t| t.resize(m, F2::ZERO));
            Tables::Fields(v)
        }
    };
    let terms = ccs
        .terms()
        .iter()
        .map(|(c, s)| (F2::from_base(*c), s.clone()))
        .collect();
    let mut sum = ProductSum::new(tau, tables, terms);
    let mut rx = vec![F2::ZERO; shape.rows_log];
    for k in 0..shape.rows_log {
        ch.fields(&sum.round())?;
        let r = ch.field()?;
        sum.fold(r);
        rx[shape.rows_log - 1 - k] = r;
    }
    let values = sum.finals();
    drop(sum);
    ch.fields(&values)?;

    // 2. The columns, the half bit first.
    let gamma = fields(&mut ch, ccs.matrices())?;
    let (mut aw, ap) = column_weights(ccs, &rx, &gamma, n_w);
    let public_weight = |i: usize| ap.get(i).copied().unwrap_or(F2::ZERO);
    let public = |i: usize| p.get(i).map_or(F2::ZERO, |&x| F2::from_base(x));
    let (mut g0, mut g2) = (F2::ZERO, F2::ZERO);
    for i in 0..n_w {
        let (a0, a1) = (aw[i], public_weight(i));
        let (z0, z1) = (w[i].field(), public(i));
        g0 += w[i].times(a0);
        g2 += (a1 + a1 - a0) * (z1 + z1 - z0);
    }
    ch.fields(&[g0, g2])?;
    let hi = ch.field()?;
    for (i, a) in aw.iter_mut().enumerate() {
        *a += hi * (public_weight(i) - *a);
    }
    let mut ip = InnerProduct {
        a: aw,
        b: (0..n_w)
            .map(|i| {
                let z0 = w[i].field();
                z0 + hi * (public(i) - z0)
            })
            .collect(),
    };
    let mut ry = vec![F2::ZERO; shape.witness_log];
    for k in 0..shape.witness_log {
        ch.fields(&ip.round())?;
        let r = ch.field()?;
        ip.fold(r);
        ry[shape.witness_log - 1 - k] = r;
    }
    drop(ip);

    // 3. The packed elements at the element bits.
    let re = &ry[SLOTS_LOG..];
    let t1 = opening(&w, re);
    ch.uniform(&[t1])?;

    // 4. The opening and its conjugate point in one claim.
    let alpha = ch.field()?;
    let delta = fields(&mut ch, SLOTS)?;
    let mut ip = InnerProduct {
        a: eq_table(re)
            .into_iter()
            .map(|x| x + alpha * x.conj())
            .collect(),
        b: w.as_chunks::<SLOTS>()
            .0
            .iter()
            .map(|e| {
                e.iter()
                    .zip(&delta)
                    .fold(F2::ZERO, |s, (&x, &d)| s + x.times(d))
            })
            .collect(),
    };
    let el = shape.elements_log();
    let mut rs = vec![F2::ZERO; el];
    for k in 0..el {
        ch.fields(&ip.round())?;
        let r = ch.field()?;
        ip.fold(r);
        rs[el - 1 - k] = r;
    }
    drop(ip);
    let t_star = opening(&w, &rs);
    drop(w);
    ch.uniform(&[t_star])?;

    // 5. The evaluation proof.
    let digest = ch.seed();
    let (inner, outer) = point(pp, &rs);
    let (v, proof) = prover.prove(committed, &inner, &outer, &digest)?;
    debug_assert_eq!(v, value(&t_star));
    let mut out = commitment.to_bytes();
    out.extend_from_slice(&(proof.len() as u32).to_le_bytes());
    out.extend_from_slice(proof.as_bytes());
    out.extend_from_slice(&ch.out);
    Ok(out)
}

/// Verify the proof `bytes` of `ccs` with `inputs`.
pub(crate) fn verify(
    pp: &PublicParams,
    ccs: &Ccs,
    inputs: &[u64],
    bytes: &[u8],
    context: &[u8],
) -> Result<(), Error> {
    if inputs.len() != ccs.inputs() {
        return Err(Error::Dimension);
    }
    if inputs.iter().any(|&x| x >= Q) {
        return Err(Error::Encoding);
    }
    let shape = Shape::new(pp, ccs)?;
    let root = pp.root_len() * DEGREE * RESIDUE_BYTES;
    if bytes.len() < root + 4 {
        return Err(Error::Encoding);
    }
    let commitment = Commitment::from_bytes(pp, &bytes[..root])?;
    let len = u32::from_le_bytes(bytes[root..root + 4].try_into().expect("four bytes")) as usize;
    let rest = &bytes[root + 4..];
    if rest.len() < len {
        return Err(Error::Encoding);
    }
    let proof = Proof::from_bytes(rest[..len].to_vec())?;
    let mut ch = Reader::new(
        statement(pp, ccs, inputs, &commitment, context)?,
        &rest[len..],
    );
    let fields =
        |ch: &mut Reader, n: usize| (0..n).map(|_| ch.field()).collect::<Result<Vec<_>, _>>();

    // 1. The rows.
    let tau = fields(&mut ch, shape.rows_log)?;
    let degree = 1 + ccs.degree();
    let mut claim = F2::ZERO;
    let mut rx = vec![F2::ZERO; shape.rows_log];
    for k in 0..shape.rows_log {
        let sent = ch.fields(degree)?;
        let r = ch.field()?;
        claim = next_claim(claim, &sent, r);
        rx[shape.rows_log - 1 - k] = r;
    }
    let values = ch.fields(ccs.matrices())?;
    if claim != eq_eval(&tau, &rx) * terms_at(ccs, &values) {
        return Err(Error::InvalidProof);
    }

    // 2. The columns.
    let gamma = fields(&mut ch, ccs.matrices())?;
    let mut claim = gamma
        .iter()
        .zip(&values)
        .fold(F2::ZERO, |s, (&g, &v)| s + g * v);
    let sent = ch.fields(2)?;
    let hi = ch.field()?;
    claim = next_claim(claim, &sent, hi);
    let mut ry = vec![F2::ZERO; shape.witness_log];
    for k in 0..shape.witness_log {
        let sent = ch.fields(2)?;
        let r = ch.field()?;
        claim = next_claim(claim, &sent, r);
        ry[shape.witness_log - 1 - k] = r;
    }
    let t1 = ch.uniform(1)?[0];
    let slots = eq_table(&ry[..SLOTS_LOG]);
    let w_at = (0..SLOTS).fold(F2::ZERO, |s, j| s + slots[j] * slot(&t1, j));
    let ey = SplitEq::new(&ry);
    let p_at = (0..=ccs.inputs()).fold(F2::ZERO, |s, c| {
        s + ey.get(c).mul_base(if c == 0 { 1 } else { inputs[c - 1] })
    });
    let z_at = hi.one_minus() * w_at + hi * p_at;
    if claim != matrices_at(ccs, &gamma, &rx, &ry, hi) * z_at {
        return Err(Error::InvalidProof);
    }

    // 3 and 4. The opening and its conjugate point.
    let alpha = ch.field()?;
    let delta = fields(&mut ch, SLOTS)?;
    let mut claim = (0..SLOTS).fold(F2::ZERO, |s, j| {
        let x = slot(&t1, j);
        s + delta[j] * (x + alpha * x.conj())
    });
    let re = &ry[SLOTS_LOG..];
    let el = shape.elements_log();
    let mut rs = vec![F2::ZERO; el];
    for k in 0..el {
        let sent = ch.fields(2)?;
        let r = ch.field()?;
        claim = next_claim(claim, &sent, r);
        rs[el - 1 - k] = r;
    }
    let t_star = ch.uniform(1)?[0];
    let re_conj: Vec<F2> = re.iter().map(|x| x.conj()).collect();
    let k_at = eq_eval(re, &rs) + alpha * eq_eval(&re_conj, &rs);
    let phi = (0..SLOTS).fold(F2::ZERO, |s, j| s + delta[j] * slot(&t_star, j));
    if claim != k_at * phi {
        return Err(Error::InvalidProof);
    }
    if !ch.done() {
        return Err(Error::Encoding);
    }

    // 5. The evaluation proof.
    let digest = ch.seed();
    let (inner, outer) = point(pp, &rs);
    super::verify(
        pp,
        &commitment,
        &inner,
        &outer,
        &value(&t_star),
        &proof,
        &digest,
    )
}

#[cfg(test)]
mod tests {
    use super::super::{
        CcsProof, Size,
        ccs::tests::{cubic, fibonacci, plonk_cubic},
        ring,
        ring::tests::TestRng,
        verify_ccs,
    };
    use super::*;

    fn pp() -> PublicParams {
        PublicParams::new(Size::P22, &[9u8; 32]).unwrap()
    }

    /// Slot $`j`$ of $`f(-X)`$ is the conjugate of slot $`j`$ of $`f`$, so an element is fixed by
    /// $`X\mapsto-X`$ exactly when its slots are residues, and slots of residues give no odd
    /// coefficient.
    #[test]
    fn the_frobenius_is_x_to_minus_x() {
        let mut rng = TestRng(21);
        for _ in 0..20 {
            let f: [u64; D] = std::array::from_fn(|_| rng.residue());
            let g: [u64; D] =
                std::array::from_fn(|k| if k % 2 == 1 { ring::neg(f[k]) } else { f[k] });
            let (mut sf, mut sg) = ([0u64; D], [0u64; D]);
            ring::to_slots(&f, &mut sf);
            ring::to_slots(&g, &mut sg);
            for j in 0..SLOTS {
                assert_eq!(slot(&sg, j), slot(&sf, j).conj());
            }
        }
        let mut s = [0u64; D];
        for x in s[..SLOTS].iter_mut() {
            *x = rng.residue();
        }
        let mut c = [0u64; D];
        from_slots(&s, &mut c);
        assert!(c.iter().skip(1).step_by(2).all(|&x| x == 0));
        assert!(c.iter().step_by(2).any(|&x| x != 0));
    }

    /// The digits are below $`2^{25}`$ in magnitude and recompose the packed elements, whose
    /// slots are the witness; the point of the evaluation proof selects the recomposition.
    #[test]
    fn packing_digits_and_point() {
        let pp = pp();
        let mut rng = TestRng(23);
        let w: Vec<F2> = (0..4 * SLOTS)
            .map(|_| F2::from_base(rng.residue()))
            .collect();
        let poly = polynomial(&pp, &w);
        let elements = w.len() / SLOTS;
        for e in 0..elements {
            let mut c = [0u64; D];
            for k in 0..D {
                let (d0, d1) = (
                    ring::center(poly[e * D + k]),
                    ring::center(poly[(elements + e) * D + k]),
                );
                assert!(d0.abs() <= 1 << 24 && d1.abs() <= 1 << 24);
                c[k] = ring::lift_any(d0 + (d1 << DIGIT_LOG));
            }
            let mut s = [0u64; D];
            ring::to_slots(&c, &mut s);
            for j in 0..SLOTS {
                assert_eq!(slot(&s, j), w[e * SLOTS + j]);
            }
        }
        assert!(poly[2 * elements * D..].iter().all(|&x| x == 0));
        // The evaluation at the point is the opening divided by B + 1.
        let r: Vec<F2> = (0..2)
            .map(|_| F2::new(rng.residue(), rng.residue()))
            .collect();
        let (inner, outer) = point(&pp, &r);
        let mut prover = Prover::new(&pp);
        let (_, committed) = prover.commit(poly).unwrap();
        let (v, _) = prover.prove(committed, &inner, &outer, b"t").unwrap();
        assert_eq!(v, value(&opening(&w, &r)));
    }

    /// The point of the evaluation proof weights the digits as the recomposition needs at every
    /// set: by the evaluation proof's own tensor expansion, the element at index $`dE+e`$ gets
    /// $`\mathrm{eq}(r,e)`$ times $`1/(B+1)`$ or $`B/(B+1)`$, and every other element 0, for a small
    /// witness and for one that fills the set.
    #[test]
    fn the_point_selects_the_digits_at_every_set() {
        let mut rng = TestRng(41);
        let b = 1u64 << DIGIT_LOG;
        let low = inv(b + 1);
        let high = mul(b, low);
        for size in [Size::P22, Size::P24, Size::P26, Size::P28, Size::P30] {
            let c = super::super::params::chain(size, 2);
            let (h, w) = (c.poly_height, c.poly_width);
            let full = (h * w).trailing_zeros() as usize - 1;
            for el in [2, full] {
                let r: Vec<F2> = (0..el)
                    .map(|_| F2::new(rng.residue(), rng.residue()))
                    .collect();
                let (inner, outer) = point_for(h, w, &r);
                let to = |v: &[Element]| -> Vec<R> {
                    v.iter()
                        .map(|e| {
                            let mut s = [0u64; D];
                            ring::to_slots(e, &mut s);
                            s
                        })
                        .collect()
                };
                let (ti, to_) = (
                    super::super::round::expand(&to(&inner)),
                    super::super::round::expand(&to(&outer)),
                );
                let weight = |idx: usize| {
                    let (i, j) = (idx % h, idx / h);
                    slot(&ti[i * D..(i + 1) * D], 0) * slot(&to_[j * D..(j + 1) * D], 0)
                };
                let elements = 1usize << el;
                let eq = |e: usize| {
                    (0..el).fold(F2::ONE, |acc, k| {
                        acc * if (e >> k) & 1 == 1 {
                            r[k]
                        } else {
                            r[k].one_minus()
                        }
                    })
                };
                let samples: Vec<usize> = if el == 2 {
                    (0..h * w).take(64).collect()
                } else {
                    (0..200).map(|_| (rng.next() as usize) % (h * w)).collect()
                };
                for idx in samples {
                    let want = if idx < elements {
                        eq(idx).mul_base(low)
                    } else if idx < 2 * elements {
                        eq(idx - elements).mul_base(high)
                    } else {
                        F2::ZERO
                    };
                    assert_eq!(weight(idx), want, "{size:?}, {el} bits, index {idx}");
                }
            }
        }
    }

    /// The cubic R1CS: a proof verifies and round trips; another input, context or system, a
    /// changed, cut or extended proof, an unsatisfying witness and wrong lengths are refused.
    #[test]
    fn r1cs_proofs_verify_and_bind_the_statement() {
        let pp = pp();
        let s = cubic();
        let mut prover = Prover::new(&pp);
        let proof = prover.prove_ccs(&s, &[35], &[3, 9, 27], b"app").unwrap();
        verify_ccs(&pp, &s, &[35], &proof, b"app").unwrap();
        let copy = CcsProof::from_bytes(proof.as_bytes().to_vec()).unwrap();
        verify_ccs(&pp, &s, &[35], &copy, b"app").unwrap();
        assert!(verify_ccs(&pp, &s, &[36], &proof, b"app").is_err());
        assert!(verify_ccs(&pp, &s, &[35], &proof, b"apq").is_err());
        // The constant 5 becomes 6.
        let a = vec![(0, 2, 1), (1, 3, 1), (2, 4, 1), (2, 2, 1), (2, 0, 6)];
        let b = vec![(0, 2, 1), (1, 2, 1), (2, 0, 1)];
        let c = vec![(0, 3, 1), (1, 4, 1), (2, 1, 1)];
        let other = Ccs::r1cs(3, 1, 3, a, b, c).unwrap();
        assert!(verify_ccs(&pp, &other, &[35], &proof, b"app").is_err());
        assert_eq!(
            verify_ccs(&pp, &s, &[], &proof, b"app"),
            Err(Error::Dimension)
        );
        assert_eq!(
            verify_ccs(&pp, &s, &[Q], &proof, b"app"),
            Err(Error::Encoding)
        );

        let bytes = proof.as_bytes();
        let root = pp.root_len() * DEGREE * RESIDUE_BYTES;
        let len = u32::from_le_bytes(bytes[root..root + 4].try_into().unwrap()) as usize;
        let front = root + 4 + len;
        for at in [
            0,
            root - 1,
            root,
            root + 4,
            root + 4 + len / 2,
            front,
            front + 7,
            bytes.len() - 1,
        ] {
            let mut b = bytes.to_vec();
            b[at] ^= 1;
            let changed = CcsProof::from_bytes(b).unwrap();
            assert!(
                verify_ccs(&pp, &s, &[35], &changed, b"app").is_err(),
                "byte {at}"
            );
        }
        let mut b = bytes.to_vec();
        b.pop();
        assert!(verify_ccs(&pp, &s, &[35], &CcsProof::from_bytes(b).unwrap(), b"app").is_err());
        let mut b = bytes.to_vec();
        b.push(0);
        assert!(verify_ccs(&pp, &s, &[35], &CcsProof::from_bytes(b).unwrap(), b"app").is_err());
        let b = bytes[..root + 2].to_vec();
        assert!(verify_ccs(&pp, &s, &[35], &CcsProof::from_bytes(b).unwrap(), b"app").is_err());

        assert_eq!(
            prover.prove_ccs(&s, &[35], &[3, 9, 28], b"app").err(),
            Some(Error::Witness)
        );
        assert_eq!(
            prover.prove_ccs(&s, &[35], &[3, 9], b"app").err(),
            Some(Error::Dimension)
        );
        assert_eq!(
            prover.prove_ccs(&s, &[35], &[3, 9, Q], b"app").err(),
            Some(Error::Encoding)
        );
        // A witness the set cannot hold.
        let big = Ccs::new(1, 0, (1 << 20) + 1).unwrap();
        assert_eq!(
            verify_ccs(&pp, &big, &[], &proof, b"app"),
            Err(Error::Dimension)
        );
    }

    /// A random system with terms of degrees 3, 2 and 1, 37 inputs and 1300 witness entries
    /// over 1000 rows: the last 1000 witness entries are chosen to satisfy it.
    #[test]
    fn random_systems_prove_and_verify() {
        let mut rng = TestRng(29);
        let (rows, inputs, free) = (1000usize, 37usize, 300usize);
        let witness = free + rows;
        let x: Vec<u64> = (0..inputs).map(|_| rng.residue()).collect();
        let r: Vec<u64> = (0..free).map(|_| rng.residue()).collect();
        // Three random matrices over (1, x, r), four entries per row.
        let mut entries = || -> Vec<(usize, usize, u64)> {
            let mut m = Vec::new();
            for row in 0..rows {
                let mut cols: Vec<usize> = (0..4)
                    .map(|_| (rng.next() as usize) % (1 + inputs + free))
                    .collect();
                cols.sort_unstable();
                cols.dedup();
                m.extend(cols.into_iter().map(|c| (row, c, rng.residue())));
            }
            m
        };
        let (m0, m1, m2) = (entries(), entries(), entries());
        let mut s = Ccs::new(rows, inputs, witness).unwrap();
        for m in [m0, m1, m2] {
            s.add_matrix(m).unwrap();
        }
        // M3 selects the last block of the witness.
        s.add_matrix((0..rows).map(|i| (i, 1 + inputs + free + i, 1)))
            .unwrap();
        let (c0, c1, c2) = (rng.residue(), rng.residue(), rng.residue());
        s.add_term(c0, &[0, 1, 2]).unwrap();
        s.add_term(c1, &[0, 1]).unwrap();
        s.add_term(c2, &[3]).unwrap();
        // u = -(c0 M0z M1z M2z + c1 M0z M1z) / c2 with z = (1, x, r, 0).
        let mut w = r.clone();
        w.resize(witness, 0);
        let v = s.products(&x, &w, rows);
        let ic2 = ring::inv(c2);
        for i in 0..rows {
            let p01 = mul(v[0][i], v[1][i]);
            let t = ring::add(mul(c0, mul(p01, v[2][i])), mul(c1, p01));
            w[free + i] = ring::neg(mul(t, ic2));
        }
        assert!(s.is_satisfied(&x, &w).unwrap());
        let pp = pp();
        let mut prover = Prover::new(&pp);
        let proof = prover.prove_ccs(&s, &x, &w, b"").unwrap();
        verify_ccs(&pp, &s, &x, &proof, b"").unwrap();
        let mut y = x.clone();
        y[36] = ring::add(y[36], 1);
        assert_eq!(
            verify_ccs(&pp, &s, &y, &proof, b""),
            Err(Error::InvalidProof)
        );
    }

    /// The times of a random arithmetic circuit that fills a set (`JALI_ROKOKO_SET`, `p-22` by
    /// default, and `JALI_ROKOKO_REPS`): `cargo test --release -p jali-rokoko
    /// --lib ccs_proof::tests::bench -- --ignored --nocapture`. Row $`i`$ of the R1CS sets
    /// $`w_{i+1}=(aw_j+b)(cw_k+d)`$ for random $`j,k\le i`$ and coefficients, so it has
    /// $`n_w-1`$ rows and five entries per row.
    #[test]
    #[ignore = "benchmark"]
    fn bench() {
        let set = std::env::var("JALI_ROKOKO_SET").unwrap_or_else(|_| "p-22".into());
        let reps: usize = std::env::var("JALI_ROKOKO_REPS")
            .ok()
            .and_then(|r| r.parse().ok())
            .unwrap_or(3);
        let size = match set.as_str() {
            "p-22" => Size::P22,
            "p-24" => Size::P24,
            "p-26" => Size::P26,
            "p-28" => Size::P28,
            "p-30" => Size::P30,
            other => panic!("unknown set {other}"),
        };
        let t = std::time::Instant::now();
        let pp = PublicParams::new(size, &[9u8; 32]).unwrap();
        let n_w = SLOTS / 2 * pp.rows() * pp.columns();
        // Row i's choices, replayed from the seed for the witness and for each matrix, so that
        // only the system and the witness are held.
        let choices = || {
            let mut rng = TestRng(31);
            (0..n_w - 1).map(move |i| {
                let (j, k) = (
                    (rng.next() as usize) % (i + 1),
                    (rng.next() as usize) % (i + 1),
                );
                (
                    i,
                    j,
                    k,
                    rng.residue(),
                    rng.residue(),
                    rng.residue(),
                    rng.residue(),
                )
            })
        };
        let mut w = vec![0u64; n_w];
        w[0] = 1;
        for (i, j, k, x0, x1, y0, y1) in choices() {
            w[i + 1] = mul(ring::add(mul(x0, w[j]), x1), ring::add(mul(y0, w[k]), y1));
        }
        let a = choices().flat_map(|(i, j, _, x0, x1, _, _)| [(i, 1 + j, x0), (i, 0, x1)]);
        let b = choices().flat_map(|(i, _, k, _, _, y0, y1)| [(i, 1 + k, y0), (i, 0, y1)]);
        let c = choices().map(|(i, ..)| (i, 2 + i, 1));
        let ccs = Ccs::r1cs(n_w - 1, 0, n_w, a, b, c).unwrap();
        eprintln!(
            "{set} setup {:.3} s, {} witness entries, {} rows",
            t.elapsed().as_secs_f64(),
            n_w,
            n_w - 1
        );
        let mut prover = Prover::new(&pp);
        for rep in 0..reps {
            let t0 = std::time::Instant::now();
            let proof = prover.prove_ccs(&ccs, &[], &w, b"bench").unwrap();
            let t1 = std::time::Instant::now();
            verify_ccs(&pp, &ccs, &[], &proof, b"bench").unwrap();
            let t2 = std::time::Instant::now();
            eprintln!(
                "{set} rep {rep}: prove {:.3} s, verify {:.1} ms, proof {} bytes",
                (t1 - t0).as_secs_f64(),
                (t2 - t1).as_secs_f64() * 1e3,
                proof.len()
            );
        }
    }

    /// An AIR (Fibonacci over 1000 steps) and a Plonkish system (PLONK's gate) prove and
    /// verify, and another output or input is refused.
    #[test]
    fn air_and_plonkish_proofs() {
        let pp = pp();
        let mut prover = Prover::new(&pp);
        let (s, x, w) = fibonacci(1000);
        let proof = prover.prove_ccs(&s, &x, &w, b"air").unwrap();
        verify_ccs(&pp, &s, &x, &proof, b"air").unwrap();
        let mut y = x.clone();
        y[2] = ring::add(y[2], 1);
        assert_eq!(
            verify_ccs(&pp, &s, &y, &proof, b"air"),
            Err(Error::InvalidProof)
        );
        let p = plonk_cubic();
        let proof = prover.prove_ccs(&p, &[35], &[3, 9, 27], b"plonk").unwrap();
        verify_ccs(&pp, &p, &[35], &proof, b"plonk").unwrap();
        assert_eq!(
            verify_ccs(&pp, &p, &[36], &proof, b"plonk"),
            Err(Error::InvalidProof)
        );
    }

    /// The proofs of two statements are pinned by their FNV-1a hash, so that any change of the
    /// proofs' bytes shows: the cubic R1CS, and an R1CS of 4000 rows that sets
    /// $`3w_iw_{i+1}`$ against the constant column.
    #[test]
    fn proofs_are_pinned() {
        let pp = pp();
        let mut prover = Prover::new(&pp);
        let fnv = |b: &[u8]| {
            b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
                (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3)
            })
        };
        let proof = prover
            .prove_ccs(&cubic(), &[35], &[3, 9, 27], b"pin")
            .unwrap();
        assert_eq!(
            (proof.len(), fnv(proof.as_bytes())),
            (112_156, 0x769d_e5aa_e676_5e86)
        );
        let w: Vec<u64> = (0..5000u64).map(|i| (i * i + 7) % 1000).collect();
        let a = (0..4000).map(|i| (i, 1 + i, 3));
        let b = (0..4000).map(|i| (i, 2 + i, 1));
        let c: Vec<_> = (0..4000)
            .map(|i| (i, 0, mul(mul(3, w[i]), w[i + 1])))
            .collect();
        let s = Ccs::r1cs(4000, 0, 5000, a, b, c).unwrap();
        assert!(s.is_satisfied(&[], &w).unwrap());
        let proof = prover.prove_ccs(&s, &[], &w, b"pin").unwrap();
        assert_eq!(
            (proof.len(), fnv(proof.as_bytes())),
            (113_046, 0xa355_3dc4_325c_66b5)
        );
    }

    /// 100 inputs and two witness entries, so that the inputs set the width ($`n_w=128`$, two
    /// elements), and a term of 16 matrices: row 0 is $`(x_1+\dots+x_{100})w_0=w_1`$ and row 1 is
    /// $`w_0^{16}=2^{16}`$.
    #[test]
    fn inputs_set_the_width_and_terms_the_degree() {
        let mut rng = TestRng(37);
        let x: Vec<u64> = (0..100).map(|_| rng.residue()).collect();
        let total = x.iter().fold(0, |s, &v| ring::add(s, v));
        let mut s = Ccs::new(2, 100, 2).unwrap();
        let sum = s.add_matrix((1..=100).map(|c| (0, c, 1))).unwrap();
        let w0 = s.add_matrix(vec![(0, 101, 1)]).unwrap();
        let w1 = s.add_matrix(vec![(0, 102, 1)]).unwrap();
        let w0_row1 = s.add_matrix(vec![(1, 101, 1)]).unwrap();
        let k = s.add_matrix(vec![(1, 0, 1 << 16)]).unwrap();
        s.add_term(1, &[sum, w0]).unwrap();
        s.add_term(Q - 1, &[w1]).unwrap();
        s.add_term(1, &[w0_row1; 16]).unwrap();
        s.add_term(Q - 1, &[k]).unwrap();
        assert_eq!(s.degree(), 16);
        let w = vec![2, mul(2, total)];
        assert!(s.is_satisfied(&x, &w).unwrap());
        assert!(!s.is_satisfied(&x, &[3, mul(3, total)]).unwrap());
        let pp = pp();
        let mut prover = Prover::new(&pp);
        let proof = prover.prove_ccs(&s, &x, &w, b"w").unwrap();
        verify_ccs(&pp, &s, &x, &proof, b"w").unwrap();
        let mut y = x.clone();
        y[0] = ring::add(y[0], 1);
        assert_eq!(
            verify_ccs(&pp, &s, &y, &proof, b"w"),
            Err(Error::InvalidProof)
        );
    }

    /// $`x^2=3`$ has no solution in $`\mathbb Z_q`$ (3 is a non-residue) but $`Y`$ solves it in
    /// $`\mathbb F`$. A prover that commits to $`Y`$ and follows the protocol otherwise passes
    /// the first two sums and is refused by the conjugate check.
    #[test]
    fn witnesses_outside_the_residues_are_refused() {
        let s = Ccs::r1cs(1, 0, 1, vec![(0, 1, 1)], vec![(0, 1, 1)], vec![(0, 0, 3)]).unwrap();
        assert!((0..2000u64).all(|x| !s.is_satisfied(&[], &[x]).unwrap()));
        let y = F2::new(0, 1);
        assert_eq!(y * y, F2::from_base(3));
        let pp = pp();
        let mut prover = Prover::new(&pp);
        let products = Tables::Fields(vec![vec![y], vec![y], vec![F2::from_base(3)]]);
        let bytes = prove_unchecked(&mut prover, &s, &[], vec![y], products, b"").unwrap();
        assert_eq!(verify(&pp, &s, &[], &bytes, b""), Err(Error::InvalidProof));
        // The same prover with a residue witness that satisfies x^2 = 4 is accepted.
        let four = Ccs::r1cs(1, 0, 1, vec![(0, 1, 1)], vec![(0, 1, 1)], vec![(0, 0, 4)]).unwrap();
        let two = F2::from_base(2);
        let products = Tables::Fields(vec![vec![two], vec![two], vec![F2::from_base(4)]]);
        let bytes = prove_unchecked(&mut prover, &four, &[], vec![two], products, b"").unwrap();
        verify(&pp, &four, &[], &bytes, b"").unwrap();
    }
}
