//! The whole argument: commit to a polynomial, prove an evaluation by the chain of rounds, and
//! verify it.
//!
//! The polynomial is a matrix $`P\in\mathcal R_q^{h_0\times w_0}`$ with coefficients of
//! magnitude below $`2^{30}`$, its evaluation at a point $`(x_{in},x_{out})`$ is
//! $`t=\mathrm{tensor}(x_{in})^TP\,\mathrm{tensor}(x_{out})`$. What is committed is the matrix
//! $`W`$ of its two digits in base $`B=2^{16}`$ (row $`2i+d`$ holds digit $`d`$ of row $`i`$),
//! and the first round opens $`W`$ at $`(x_{in}\|s,x_{out})`$ with $`s=B/(B+1)`$, where the
//! value is $`t/(B+1)`$.
use super::{
    channel::{Reader, Writer},
    commit::{Acc, Keys, ProverKeys, Slots, commit_tree, rows_times_slots},
    decompose::digit_coefficients,
    gadgets::{R, rconst},
    layout::{TreeId, trees},
    params::{COEFFICIENT_BOUND, Chain, POLY_BASE_LOG, POLY_CHUNKS},
    ring::{D, inv, mul, to_slots},
    round::{self, NextShape, Opening, RoundWitness, expand},
};
use crate::{
    Error,
    transcript::{Protocol, Transcript},
};

/// The prover's state after committing.
pub(crate) struct Committed {
    pub(crate) root: Vec<R>,
    pub(crate) wit: RoundWitness,
}

/// Commit to the polynomial given by its coefficients (`h0 x w0` ring elements by columns,
/// residues of magnitude below [`COEFFICIENT_BOUND`]), which the prover's state keeps: their
/// digits are computed where they are read, for the commitment here and twice in the proof.
pub(crate) fn commit(
    chain: &Chain,
    pk: &mut ProverKeys,
    coeffs: Vec<u64>,
) -> Result<Committed, Error> {
    let (h0, w0) = (chain.poly_height, chain.poly_width);
    if coeffs.len() != h0 * w0 * D {
        return Err(Error::Dimension);
    }
    let first = &chain.rounds[0];
    let h = first.height;
    debug_assert_eq!(h, h0 * POLY_CHUNKS);
    pk.prepare(h, first.rank);
    let keyrows: Vec<&[u64]> = (0..first.rank).map(|i| pk.row(h, i)).collect();
    let w = Slots::Digits(coeffs);
    let mut y = vec![0u64; first.rank * w0 * D];
    // The bound is checked on the coefficients as they are decomposed (residues only).
    if rows_times_slots(&keyrows, &w, h, &mut y) >= COEFFICIENT_BOUND {
        return Err(Error::Witness);
    }
    // The digits' coefficients are kept only if the first round projects.
    let mut coef = Vec::new();
    if first.projection != super::params::Projection::Skip {
        let Slots::Digits(p) = &w else { unreachable!() };
        coef = vec![0i32; h * w0 * D];
        for (e, src) in p.as_chunks::<D>().0.iter().enumerate() {
            let (col, row) = (e / h0, e % h0);
            digit_coefficients(
                src,
                POLY_BASE_LOG,
                POLY_CHUNKS,
                &mut coef[(col * h + POLY_CHUNKS * row) * D..],
                D,
            );
        }
    }
    let shapes = trees(first);
    let cshape = &shapes
        .iter()
        .find(|(t, _, _)| *t == TreeId::Commitment)
        .expect("tree")
        .2;
    for s in cshape {
        pk.prepare(s.committed_len, s.rank);
    }
    let tree = commit_tree(pk, cshape, &y);
    let root = tree
        .last()
        .expect("level")
        .commitment
        .as_chunks::<D>()
        .0
        .to_vec();
    Ok(Committed {
        root,
        wit: RoundWitness { w, coef, tree },
    })
}

/// The opening of the committed digits $`T=\ell^TW`$ at the inner point with the digit layer
/// $`s=B/(B+1)`$: row $`\ell k+d`$ of $`W`$ has weight $`\ell'_k\,s_d`$ with
/// $`(s_0,s_1)=(1/(B+1),B/(B+1))`$, so $`T=(B+1)^{-1}\sum_k\ell'_kP_k`$ over the rows $`P_k`$
/// of the polynomial, without its digits.
fn digit_opening(inner: &[R], poly: &[u64], h0: usize, w0: usize) -> Vec<u64> {
    debug_assert_eq!(POLY_CHUNKS, 2);
    const K: usize = 64;
    let l = expand(inner);
    let scale = inv((1 << POLY_BASE_LOG) + 1);
    let mut accs: Vec<Acc> = (0..w0).map(|_| Acc::new()).collect();
    let mut buf = vec![0u64; K * D];
    // Blocks of rows: the block of l stays in cache while every column reads it.
    for k0 in (0..h0).step_by(K) {
        let kn = K.min(h0 - k0);
        for (c, acc) in accs.iter_mut().enumerate() {
            for (k, s) in buf.as_chunks_mut::<D>().0.iter_mut().take(kn).enumerate() {
                to_slots(&poly[(c * h0 + k0 + k) * D..][..D], s);
            }
            acc.mac_many(&l[k0 * D..(k0 + kn) * D], D, &buf, D, kn);
        }
    }
    let mut out = vec![0u64; w0 * D];
    for (o, acc) in out.as_chunks_mut::<D>().0.iter_mut().zip(&accs) {
        acc.reduce_into(o);
        for x in o.iter_mut() {
            *x = mul(*x, scale);
        }
    }
    out
}

/// The opening of the committed digits: the point with the digit layer and the value scaled.
fn first_opening(inner: &[R], outer: &[R], value: &R) -> Opening {
    let b = 1u64 << POLY_BASE_LOG;
    let s = mul(b, inv(b + 1));
    let mut inner = inner.to_vec();
    inner.push(rconst(s));
    let mut claim = *value;
    super::ring::scale_assign(&mut claim, inv(b + 1));
    Opening {
        inner,
        outer: outer.to_vec(),
        claim,
    }
}

/// The transcript after the statement.
fn statement(
    chain: &Chain,
    pp_seed: &[u8; 32],
    context: &[u8],
    root: &[R],
    inner: &[R],
    outer: &[R],
    value: &R,
) -> Result<Transcript, Error> {
    let mut t = Transcript::new(Protocol::Rokoko, context)?;
    t.absorb(pp_seed);
    t.absorb_varlen(chain.name.as_bytes())?;
    let mut w = Writer::new(t);
    w.uniform(root)?;
    w.uniform(inner)?;
    w.uniform(outer)?;
    w.uniform(&[*value])?;
    Ok(w.t)
}

/// Check the point's shape.
fn check_point(chain: &Chain, inner: &[R], outer: &[R]) -> Result<(), Error> {
    if inner.len() != chain.poly_height.trailing_zeros() as usize
        || outer.len() != chain.poly_width.trailing_zeros() as usize
    {
        return Err(Error::Dimension);
    }
    Ok(())
}

/// Prove the evaluation at `(inner, outer)`. Returns the value and the proof.
pub(crate) fn prove(
    chain: &Chain,
    pp_seed: &[u8; 32],
    pk: &mut ProverKeys,
    committed: Committed,
    inner: &[R],
    outer: &[R],
    context: &[u8],
) -> Result<(R, Vec<u8>), Error> {
    check_point(chain, inner, outer)?;
    // The opening of the digits, T = l^T W, gives the value: <T, r> = t / (B + 1).
    let first = &chain.rounds[0];
    let pre = match &committed.wit.w {
        Slots::Digits(p) => digit_opening(inner, p, chain.poly_height, chain.poly_width),
        stored => {
            let mut pre = vec![0u64; first.width * D];
            let digit_inner = first_opening(inner, outer, &[0u64; D]).inner;
            rows_times_slots(&[&expand(&digit_inner)], stored, first.height, &mut pre);
            pre
        }
    };
    let mut scaled = [0u64; D];
    super::commit::dot(&expand(outer), &pre, &mut scaled);
    let mut value = scaled;
    super::ring::scale_assign(&mut value, (1 << POLY_BASE_LOG) + 1);
    let t = statement(
        chain,
        pp_seed,
        context,
        &committed.root,
        inner,
        outer,
        &value,
    )?;
    let mut ch = Writer::new(t);
    let mut openings = vec![first_opening(inner, outer, &value)];
    let mut pre = Some(pre);
    let mut commitment = committed.root;
    let mut wit = committed.wit;
    for (i, r) in chain.rounds.iter().enumerate() {
        let next = NextShape {
            round: chain.rounds.get(i + 1),
            last: &chain.last,
        };
        let (o, n) = round::prove_round(
            r,
            i as u32,
            &next,
            &commitment,
            &openings,
            wit,
            pre.take(),
            pk,
            &mut ch,
        )?;
        openings = o;
        match n {
            round::Next::Round(nw) => {
                commitment = nw
                    .tree
                    .last()
                    .expect("level")
                    .commitment
                    .as_chunks::<D>()
                    .0
                    .to_vec();
                wit = nw;
            }
            round::Next::Last { w, coef, .. } => {
                round::prove_last(
                    &chain.last,
                    chain.rounds.len() as u32,
                    &openings,
                    &w,
                    &coef,
                    &mut ch,
                )?;
                return Ok((value, ch.out));
            }
        }
    }
    Err(Error::Parameter("a chain ends with its last round"))
}

/// What a verifier derives from the public parameters once: the key layers and the expanded rows
/// of the last round's key.
pub(crate) struct VerifierKey {
    pub(crate) keys: Keys,
    pub(crate) last_rows: Vec<Vec<u64>>,
}

impl VerifierKey {
    pub(crate) fn new(chain: &Chain, keys: Keys) -> Self {
        let m = chain.last.height.trailing_zeros() as usize;
        let last_rows = (0..chain.last.rank).map(|i| keys.expand(i, m)).collect();
        Self { keys, last_rows }
    }
}

/// Verify a proof of the evaluation `value` at `(inner, outer)` of the committed polynomial.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify(
    chain: &Chain,
    pp_seed: &[u8; 32],
    vk: &VerifierKey,
    root: &[R],
    inner: &[R],
    outer: &[R],
    value: &R,
    proof: &[u8],
    context: &[u8],
) -> Result<(), Error> {
    check_point(chain, inner, outer)?;
    if root.len() != chain.rounds[0].commitment.root_len() {
        return Err(Error::Dimension);
    }
    let t = statement(chain, pp_seed, context, root, inner, outer, value)?;
    let mut ch = Reader::new(t, proof);
    let mut openings = vec![first_opening(inner, outer, value)];
    let mut commitment = root.to_vec();
    for (i, r) in chain.rounds.iter().enumerate() {
        let next = NextShape {
            round: chain.rounds.get(i + 1),
            last: &chain.last,
        };
        let (o, c) = round::verify_round(
            r,
            i as u32,
            &next,
            &commitment,
            &openings,
            &vk.keys,
            &mut ch,
        )?;
        openings = o;
        commitment = c;
    }
    round::verify_last(
        &chain.last,
        chain.rounds.len() as u32,
        &openings,
        &commitment,
        &vk.last_rows,
        &mut ch,
    )?;
    if !ch.done() {
        return Err(Error::Encoding);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{
        params::{Size, chain},
        ring::{lift, tests::TestRng, to_slots},
    };
    use super::*;

    fn random_poly(rng: &mut TestRng, chain: &Chain) -> Vec<u64> {
        let n = chain.poly_height * chain.poly_width * D;
        (0..n)
            .map(|_| lift((rng.next() % (1 << 31)) as i64 - (1 << 30) + 1))
            .collect()
    }

    fn ternary_point(rng: &mut TestRng, n: usize) -> Vec<R> {
        (0..n)
            .map(|_| {
                let c: Vec<u64> = (0..D)
                    .map(|_| match rng.next() % 4 {
                        0 => 1,
                        1 => lift(-1),
                        _ => 0,
                    })
                    .collect();
                let mut s = [0u64; D];
                to_slots(&c, &mut s);
                s
            })
            .collect()
    }

    fn prove_and_verify(size: Size) {
        let c = chain(size, 2);
        let seed = [11u8; 32];
        let keys = Keys::new(&seed).unwrap();
        let mut pk = ProverKeys::new(keys.clone());
        let vk = VerifierKey::new(&c, keys.clone());
        let mut rng = TestRng(80);
        let coeffs = random_poly(&mut rng, &c);
        let poly = coeffs.clone();
        let t0 = std::time::Instant::now();
        let committed = commit(&c, &mut pk, poly).unwrap();
        let root = committed.root.clone();
        let t1 = std::time::Instant::now();
        let inner = ternary_point(&mut rng, c.poly_height.trailing_zeros() as usize);
        let outer = ternary_point(&mut rng, c.poly_width.trailing_zeros() as usize);
        let (value, proof) = prove(&c, &seed, &mut pk, committed, &inner, &outer, b"test").unwrap();
        let t2 = std::time::Instant::now();
        verify(
            &c, &seed, &vk, &root, &inner, &outer, &value, &proof, b"test",
        )
        .unwrap();
        let t3 = std::time::Instant::now();
        // The value is the polynomial's evaluation, computed directly.
        let (li, lo) = (expand(&inner), expand(&outer));
        let mut direct = Acc::new();
        let mut e = [0u64; D];
        let mut s = [0u64; D];
        for col in 0..c.poly_width {
            let mut acc = Acc::new();
            for k in 0..c.poly_height {
                to_slots(&coeffs[(col * c.poly_height + k) * D..][..D], &mut s);
                acc.mac(&li[k * D..(k + 1) * D], &s);
            }
            acc.reduce_into(&mut e);
            direct.mac(&lo[col * D..(col + 1) * D], &e);
        }
        direct.reduce_into(&mut e);
        assert_eq!(e, value, "the value is the evaluation");
        // FNV-1a of the proof, to compare proofs across builds and machines.
        let fnv = proof.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        eprintln!(
            "{}: commit {:?}, prove {:?}, verify {:?}, proof {} bytes, fnv {fnv:016x}",
            c.name,
            t1 - t0,
            t2 - t1,
            t3 - t2,
            proof.len()
        );
        // A wrong value, context or proof is rejected.
        let mut bad = value;
        bad[0] = super::super::ring::add(bad[0], 1);
        assert!(verify(&c, &seed, &vk, &root, &inner, &outer, &bad, &proof, b"test").is_err());
        assert!(
            verify(
                &c, &seed, &vk, &root, &inner, &outer, &value, &proof, b"tesu"
            )
            .is_err()
        );
        for at in [0, proof.len() / 3, proof.len() / 2, proof.len() - 1] {
            let mut p2 = proof.clone();
            p2[at] ^= 4;
            assert!(verify(&c, &seed, &vk, &root, &inner, &outer, &value, &p2, b"test").is_err());
        }
    }

    /// The opening of the digits from the polynomial equals the opening of the digits' slots.
    #[test]
    fn digit_opening_matches_the_digits() {
        let mut rng = TestRng(82);
        let (h0, w0) = (8usize, 3usize);
        let poly: Vec<u64> = (0..h0 * w0 * D)
            .map(|_| lift((rng.next() % (1 << 31)) as i64 - (1 << 30) + 1))
            .collect();
        let inner = ternary_point(&mut rng, 3);
        let digit_inner = first_opening(&inner, &[], &[0u64; D]).inner;
        let mut want = vec![0u64; w0 * D];
        rows_times_slots(
            &[&expand(&digit_inner)],
            &Slots::Digits(poly.clone()),
            2 * h0,
            &mut want,
        );
        assert_eq!(digit_opening(&inner, &poly, h0, w0), want);
    }

    #[test]
    fn p22_proves_and_verifies() {
        prove_and_verify(Size::P22);
    }

    #[test]
    #[ignore = "slow: a whole proof at 2^24 coefficients"]
    fn p24_proves_and_verifies() {
        prove_and_verify(Size::P24);
    }

    #[test]
    #[ignore = "slow: a whole proof at 2^26 coefficients"]
    fn p26_proves_and_verifies() {
        prove_and_verify(Size::P26);
    }

    /// One proof of `JALI_ROKOKO_SET`, verified `JALI_ROKOKO_REPS` times (for a profiler).
    #[test]
    #[ignore = "benchmark"]
    fn verify_loop() {
        let set = std::env::var("JALI_ROKOKO_SET").unwrap_or_else(|_| "p-22".into());
        let reps: usize = std::env::var("JALI_ROKOKO_REPS")
            .ok()
            .and_then(|r| r.parse().ok())
            .unwrap_or(100);
        let size = match set.as_str() {
            "p-22" => Size::P22,
            "p-24" => Size::P24,
            _ => Size::P26,
        };
        let c = chain(size, 2);
        let seed = [11u8; 32];
        let keys = Keys::new(&seed).unwrap();
        let vk = VerifierKey::new(&c, keys.clone());
        let mut pk = ProverKeys::new(keys);
        let mut rng = TestRng(81);
        let coeffs = random_poly(&mut rng, &c);
        let inner = ternary_point(&mut rng, c.poly_height.trailing_zeros() as usize);
        let outer = ternary_point(&mut rng, c.poly_width.trailing_zeros() as usize);
        let committed = commit(&c, &mut pk, coeffs).unwrap();
        let root = committed.root.clone();
        let (value, proof) =
            prove(&c, &seed, &mut pk, committed, &inner, &outer, b"bench").unwrap();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            verify(
                &c, &seed, &vk, &root, &inner, &outer, &value, &proof, b"bench",
            )
            .unwrap();
        }
        eprintln!(
            "{set}: verify {:.3} ms",
            t.elapsed().as_secs_f64() * 1e3 / reps as f64
        );
    }

    /// `JALI_ROKOKO_SET=p-26 JALI_ROKOKO_REPS=3 cargo test --release -p jali-rokoko --lib
    /// chain::tests::bench -- --ignored --nocapture`: one line per repetition with the times and
    /// the proof size.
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
        let c = chain(size, 2);
        let seed = [11u8; 32];
        let t = std::time::Instant::now();
        let keys = Keys::new(&seed).unwrap();
        let vk = VerifierKey::new(&c, keys.clone());
        let mut pk = ProverKeys::new(keys);
        let first = &c.rounds[0];
        pk.prepare(first.height, first.rank);
        eprintln!("{set} setup {:.3} s", t.elapsed().as_secs_f64());
        let mut rng = TestRng(81);
        let coeffs = random_poly(&mut rng, &c);
        let inner = ternary_point(&mut rng, c.poly_height.trailing_zeros() as usize);
        let outer = ternary_point(&mut rng, c.poly_width.trailing_zeros() as usize);
        for rep in 0..reps {
            let poly = coeffs.clone();
            let t0 = std::time::Instant::now();
            let committed = commit(&c, &mut pk, poly).unwrap();
            let root = committed.root.clone();
            let t1 = std::time::Instant::now();
            let (value, proof) =
                prove(&c, &seed, &mut pk, committed, &inner, &outer, b"bench").unwrap();
            let t2 = std::time::Instant::now();
            verify(
                &c, &seed, &vk, &root, &inner, &outer, &value, &proof, b"bench",
            )
            .unwrap();
            let t3 = std::time::Instant::now();
            eprintln!(
                "{set} rep {rep}: commit {:.3} s, prove {:.3} s, verify {:.3} ms, proof {} B ({:.2} KiB)",
                (t1 - t0).as_secs_f64(),
                (t2 - t1).as_secs_f64(),
                (t3 - t2).as_secs_f64() * 1e3,
                proof.len(),
                proof.len() as f64 / 1024.0
            );
        }
    }
}
