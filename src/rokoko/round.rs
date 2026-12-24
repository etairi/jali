//! One round of the chain, prover and verifier: commit-project ($`\Pi^{\mathrm{proj}}`$),
//! fold-split ($`\Pi^{\mathrm{fold\text-split}}`$) and linearise ($`\Pi^{\mathrm{lin}}`$) of the
//! paper, with the reference's gadgets and order of messages, and the last round, which sends
//! the folded witness, the projection images and the opening in the clear.
use super::{
    channel::{Reader, Writer},
    commit::{
        Acc, Blocks, Keys, LevelData, ProverKeys, Slots, commit_tree, dot, rows_times_matrix,
        rows_times_slots,
    },
    decompose::{MAX_CHUNKS, decompose_slots_coef, norm_sq_slots},
    field::{F2, embedded, slot},
    gadgets::{self, Factor, Gadget, R, Term, one, rmul, rneg, rsub},
    layout::{Layout, LevelShape, Part, TreeId, trees},
    params::{BATCHES, Last, POLY_BASE_LOG, POLY_CHUNKS, PROJECTION_HEIGHT, Projection, Round},
    project,
    ring::{D, Q, conj_slots, ct_slots, from_slots, inv, mul_slots, to_slots},
    sample::{ChallengeBytes, TernaryMatrix, Uniform, folding_challenge, purpose},
    sumcheck::{self, complete, eval_poly},
};
use crate::{Error, rand::PublicAes};
use std::sync::Arc;

/// An opening: $`\mathrm{tensor}(x_{in})^TW\,\mathrm{tensor}(x_{out})=t`$, the layers most
/// significant first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Opening {
    pub(crate) inner: Vec<R>,
    pub(crate) outer: Vec<R>,
    pub(crate) claim: R,
}

/// The expanded tensor of layers (most significant first), in slots.
pub(crate) fn expand(layers: &[R]) -> Vec<u64> {
    let mut v: Vec<R> = vec![one()];
    for a in layers {
        let om = gadgets::one_minus(a);
        v = v.iter().flat_map(|x| [rmul(x, &om), rmul(x, a)]).collect();
    }
    v.concat()
}

/// The witness of a sumcheck round: $`W`$ ($`h\times w`$ by columns, slots) and its commitment
/// tree (of $`Y=FW`$).
pub(crate) struct RoundWitness {
    pub(crate) w: Slots,
    /// The coefficients of $`W`$ (small integers), 128 per element.
    pub(crate) coef: Vec<i32>,
    pub(crate) tree: Vec<LevelData>,
}

/// What follows a round: the next round's witness, or the last round's.
pub(crate) enum Next {
    Round(RoundWitness),
    /// The last round's witness (its basic commitment is in the transcript).
    Last {
        w: Vec<u64>,
        coef: Vec<i32>,
    },
}

/// The challenges of a projection, public.
enum ProjData {
    Skip,
    Coarse {
        phi0: Vec<F2>,
        phi: Vec<F2>,
        m: Vec<F2>,
    },
    Fine {
        batches: Vec<FineBatch>,
        kappa: Vec<R>,
    },
}

struct FineBatch {
    c0: Vec<u64>,
    c2: Vec<u64>,
    e0: Vec<u64>,
    e: R,
    jb: Vec<R>,
}

fn ilog(x: usize) -> usize {
    x.trailing_zeros() as usize
}

/// The squeezed layers of a fine batch: $`c_0`$ ($`\log_2d`$), $`c_1`$ (8) and $`c_2`$
/// ($`\log_2w`$, none in the last round).
fn fine_layers(
    zq: &mut impl FnMut(usize) -> Result<Vec<u64>, Error>,
    d: usize,
    w: usize,
) -> Result<Vec<[Vec<u64>; 3]>, Error> {
    let mut out = Vec::with_capacity(BATCHES);
    for _ in 0..BATCHES {
        let c0 = zq(ilog(d))?;
        let c1 = zq(ilog(PROJECTION_HEIGHT))?;
        let c2 = zq(ilog(w))?;
        out.push([c0, c1, c2]);
    }
    Ok(out)
}

fn fine_batches(j: &TernaryMatrix, layers: &[[Vec<u64>; 3]]) -> Vec<FineBatch> {
    debug_assert_eq!(layers.len(), 2);
    let c1a = project::tensor_zq(&layers[0][1]);
    let c1b = project::tensor_zq(&layers[1][1]);
    let (jba, jbb) = project::jb2(j, &c1a, &c1b);
    // c1 = e0 (x) e1 with e0 the first log2(H / 128) layers.
    let split = ilog(PROJECTION_HEIGHT / D);
    layers
        .iter()
        .zip([jba, jbb])
        .map(|(l, jb)| {
            let [c0l, c1l, c2l] = l;
            let e1 = project::tensor_zq(&c1l[split..]);
            FineBatch {
                c0: c0l.clone(),
                c2: c2l.clone(),
                e0: c1l[..split].to_vec(),
                e: project::conj_poly(&e1),
                jb,
            }
        })
        .collect()
}

fn f_layers(v: &[u64]) -> Vec<F2> {
    v.iter().map(|&x| F2::from_base(x)).collect()
}

/// The gadgets of a sumcheck round, in the order of their batching coefficients, without the
/// two norm claims.
#[allow(clippy::too_many_arguments)]
fn build_gadgets(
    round: &Round,
    openings: &[Opening],
    c: &[R],
    proj: &ProjData,
    roots: &[(TreeId, Vec<R>)],
) -> Vec<Gadget> {
    let (h, w) = (round.height, round.width);
    let shapes = trees(round);
    let shape = |id: TreeId| -> &Vec<LevelShape> {
        &shapes.iter().find(|(t, _, _)| *t == id).expect("tree").2
    };
    let tree0 = |id: TreeId, row: usize| Part::Tree {
        tree: id,
        level: 0,
        row,
    };
    let mut out = Vec::new();
    let zero = [0u64; D];
    let cs = shape(TreeId::Commitment)[0].clone();
    let c = Arc::new(c.to_vec());
    // CommitmentFold: <CK_i, Wc> - <c, C_i> = 0.
    for i in 0..round.rank {
        out.push(Gadget {
            terms: vec![
                Term {
                    part: Part::Folded,
                    plane_len: h,
                    base_log: round.fold_base_log,
                    coef: one(),
                    factor: Factor::Key { m: ilog(h), row: i },
                },
                Term {
                    part: tree0(TreeId::Commitment, i),
                    plane_len: w,
                    base_log: cs.base_log,
                    coef: rneg(&one()),
                    factor: Factor::Dense(c.clone()),
                },
            ],
            claim: zero,
        });
    }
    let os = shape(TreeId::Opening)[0].clone();
    // InnerEvalFold: <l_j, Wc> - <c, T_j> = 0.
    for (j, o) in openings.iter().enumerate() {
        out.push(Gadget {
            terms: vec![
                Term {
                    part: Part::Folded,
                    plane_len: h,
                    base_log: round.fold_base_log,
                    coef: one(),
                    factor: Factor::Tensor(Arc::new(o.inner.clone())),
                },
                Term {
                    part: tree0(TreeId::Opening, j),
                    plane_len: w,
                    base_log: os.base_log,
                    coef: rneg(&one()),
                    factor: Factor::Dense(c.clone()),
                },
            ],
            claim: zero,
        });
    }
    // OuterEvalClaim: <r_j, T_j> = t_j.
    for (j, o) in openings.iter().enumerate() {
        out.push(Gadget {
            terms: vec![Term {
                part: tree0(TreeId::Opening, j),
                plane_len: w,
                base_log: os.base_log,
                coef: one(),
                factor: Factor::Tensor(Arc::new(o.outer.clone())),
            }],
            claim: o.claim,
        });
    }
    match (&round.projection, proj) {
        (Projection::Coarse { ratio, .. }, ProjData::Coarse { phi0, phi, m }) => {
            let vs = shape(TreeId::Coarse)[0].clone();
            let h_img = h / ratio;
            out.push(Gadget {
                terms: vec![
                    Term {
                        part: Part::Folded,
                        plane_len: h,
                        base_log: round.fold_base_log,
                        coef: one(),
                        factor: Factor::Kron {
                            hi: Box::new(Factor::TensorF(Arc::new(phi0.clone()))),
                            lo: Box::new(Factor::DenseF(Arc::new(m.clone()))),
                            lo_bits: ilog(ratio * PROJECTION_HEIGHT) as u32,
                        },
                    },
                    Term {
                        part: tree0(TreeId::Coarse, 0),
                        plane_len: h_img * w,
                        base_log: vs.base_log,
                        coef: rneg(&one()),
                        factor: Factor::Kron {
                            hi: Box::new(Factor::Dense(c.clone())),
                            lo: Box::new(Factor::TensorF(Arc::new(phi.clone()))),
                            lo_bits: ilog(h_img) as u32,
                        },
                    },
                ],
                claim: zero,
            });
        }
        (Projection::Fine { ratio, .. }, ProjData::Fine { batches, kappa }) => {
            let ct = shape(TreeId::FineCt)[0].clone();
            let bs = shape(TreeId::FineBatched)[0].clone();
            let h_img = h / ratio;
            let iw = ratio * PROJECTION_HEIGHT / D;
            for (b, fb) in batches.iter().enumerate() {
                out.push(Gadget {
                    terms: vec![
                        Term {
                            part: Part::Folded,
                            plane_len: h,
                            base_log: round.fold_base_log,
                            coef: one(),
                            factor: Factor::Kron {
                                hi: Box::new(Factor::TensorF(Arc::new(f_layers(&fb.c0)))),
                                lo: Box::new(Factor::Dense(Arc::new(fb.jb.clone()))),
                                lo_bits: ilog(iw) as u32,
                            },
                        },
                        Term {
                            part: tree0(TreeId::FineBatched, 0),
                            plane_len: BATCHES * w,
                            base_log: bs.base_log,
                            coef: rneg(&one()),
                            factor: Factor::Kron {
                                hi: Box::new(Factor::OneHot(b)),
                                lo: Box::new(Factor::Dense(c.clone())),
                                lo_bits: ilog(w) as u32,
                            },
                        },
                    ],
                    claim: zero,
                });
                let mut layers = f_layers(&fb.c2);
                layers.extend(f_layers(&fb.c0));
                layers.extend(f_layers(&fb.e0));
                out.push(Gadget {
                    terms: vec![
                        Term {
                            part: tree0(TreeId::FineBatched, 0),
                            plane_len: BATCHES * w,
                            base_log: bs.base_log,
                            coef: one(),
                            factor: Factor::Kron {
                                hi: Box::new(Factor::OneHot(b)),
                                lo: Box::new(Factor::TensorF(Arc::new(f_layers(&fb.c2)))),
                                lo_bits: ilog(w) as u32,
                            },
                        },
                        Term {
                            part: tree0(TreeId::FineCt, 0),
                            plane_len: h_img * w,
                            base_log: ct.base_log,
                            coef: rneg(&fb.e),
                            factor: Factor::TensorF(Arc::new(layers)),
                        },
                    ],
                    claim: kappa[b],
                });
            }
        }
        _ => {}
    }
    // ComVerify: every level of every tree.
    for (id, _, levels) in &shapes {
        let root = &roots.iter().find(|(t, _)| t == id).expect("root").1;
        for (l, s) in levels.iter().enumerate() {
            let m = ilog(s.committed_len);
            #[allow(clippy::needless_range_loop)] // `i` is also the one-hot position
            for i in 0..s.rank {
                let mut terms = Vec::new();
                for row in 0..s.rows {
                    terms.push(Term {
                        part: Part::Tree {
                            tree: *id,
                            level: l,
                            row,
                        },
                        plane_len: s.component_size().next_power_of_two(),
                        base_log: 0,
                        coef: one(),
                        factor: Factor::Shift {
                            inner: Box::new(Factor::Key { m, row: i }),
                            offset: s.committed_index(row, 0, 0),
                        },
                    });
                }
                let claim = match levels.get(l + 1) {
                    Some(next) => {
                        terms.push(Term {
                            part: Part::Tree {
                                tree: *id,
                                level: l + 1,
                                row: 0,
                            },
                            plane_len: s.rank,
                            base_log: next.base_log,
                            coef: rneg(&one()),
                            factor: Factor::OneHot(i),
                        });
                        zero
                    }
                    None => root[i],
                };
                out.push(Gadget { terms, claim });
            }
        }
    }
    out
}

/// The indicator of the innermost levels' components.
fn innermost(round: &Round, layout: &Layout) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (id, _, levels) in trees(round) {
        let l = levels.len() - 1;
        for row in 0..levels[l].rows {
            for b in &layout
                .part(Part::Tree {
                    tree: id,
                    level: l,
                    row,
                })
                .blocks
            {
                out.push((b.start, b.len));
            }
        }
    }
    out
}

/// $`\sum_{x\in S}\mathrm{eq}(x,r)`$ for the indicator of the blocks.
fn indicator_mle(blocks: &[(usize, usize)], r: &[F2]) -> F2 {
    let n = r.len();
    let mut s = F2::ZERO;
    for &(start, len) in blocks {
        let l = ilog(len);
        s += r[l..n].iter().enumerate().fold(F2::ONE, |acc, (k, &rk)| {
            acc * if (start >> (l + k)) & 1 == 1 {
                rk
            } else {
                rk.one_minus()
            }
        });
    }
    s
}

/// The batching coefficients: the gadgets', then $`\gamma_v`$ and $`\gamma_{mi}`$, and
/// $`\delta`$, from a squeezed seed.
fn batching(seed: &[u8; 32], count: usize) -> Result<(Vec<R>, Vec<F2>), Error> {
    let aes = PublicAes::new(seed);
    let mut u = Uniform::new(&aes, purpose::BATCHING, 0);
    let mut gammas = vec![[0u64; D]; count];
    for g in gammas.iter_mut() {
        u.fill(g)?;
    }
    let mut delta = Vec::with_capacity(64);
    for _ in 0..64 {
        let c0 = u.next()?;
        let c1 = u.next()?;
        delta.push(F2::new(c0, c1));
    }
    Ok((gammas, delta))
}

/// The `count` folding challenges of a round, in slots.
fn challenges(seed: &[u8; 32], count: usize) -> Result<Vec<R>, Error> {
    Ok(challenge_coefficients(seed, count)?
        .iter()
        .map(|c| {
            let mut s = [0u64; D];
            to_slots(c, &mut s);
            s
        })
        .collect())
}

/// The folding challenges of [`challenges`] as coefficients.
fn challenge_coefficients(seed: &[u8; 32], count: usize) -> Result<Vec<[u64; D]>, Error> {
    let aes = PublicAes::new(seed);
    let mut bytes = ChallengeBytes::new(&aes, 0);
    (0..count).map(|_| folding_challenge(&mut bytes)).collect()
}

/// [`fold`] of the committed polynomial's digits ([`Slots::Digits`]) in coefficients: a challenge
/// has [`CHALLENGE_WEIGHT`] entries $`\pm1`$, so its product with a digit plane is that many
/// signed negacyclic rotations, summed as integers (below $`2^{31}`$ in magnitude for up to
/// 2048 columns of digits below $`2^{15}`$) and then lifted. Equal to [`fold`] of the digits.
fn fold_digits(poly: &[u64], height: usize, c: &[[u64; D]]) -> Vec<u64> {
    use super::ring::lift_any;
    use super::sample::CHALLENGE_WEIGHT;
    let l = POLY_CHUNKS;
    let h0 = height / l;
    // Each term as the offset of its rotation in [x, -x, x]: +X^p x at 2D - p, -X^p x at D - p.
    let terms: Vec<[usize; CHALLENGE_WEIGHT]> = c
        .iter()
        .map(|cc| {
            let mut t = [0usize; CHALLENGE_WEIGHT];
            let mut n = 0;
            for (p, &x) in cc.iter().enumerate() {
                if x != 0 {
                    t[n] = if x == 1 { 2 * D - p } else { D - p };
                    n += 1;
                }
            }
            assert_eq!(n, CHALLENGE_WEIGHT, "a ternary challenge of full weight");
            t
        })
        .collect();
    let sums = crate::vectorize::vectorize_wide(FoldDigits {
        poly,
        h0,
        terms: &terms,
    });
    let mut out = vec![0u64; height * D];
    let mut e = [0u64; D];
    for (k, acc) in sums.iter().enumerate() {
        for (x, &v) in e.iter_mut().zip(acc) {
            *x = lift_any(i64::from(v));
        }
        to_slots(&e, &mut out[k * D..(k + 1) * D]);
    }
    out
}

struct FoldDigits<'a> {
    poly: &'a [u64],
    h0: usize,
    terms: &'a [[usize; super::sample::CHALLENGE_WEIGHT]],
}

impl crate::vectorize::Vectorize for FoldDigits<'_> {
    /// Row `POLY_CHUNKS * r + d`: the sum over columns of challenge times digit plane `d` of
    /// element `r`, as integers.
    type Output = Vec<[i32; D]>;

    #[inline(always)]
    fn run(self) -> Vec<[i32; D]> {
        const ROWS: usize = 16;
        let FoldDigits { poly, h0, terms } = self;
        let l = POLY_CHUNKS;
        let b = POLY_BASE_LOG;
        let mut out = vec![[0i32; D]; l * h0];
        // Plane d of an element as [x, -x, x]: X^p x is ext[2D - p..3D - p] and -X^p x is
        // ext[D - p..2D - p] (negacyclic, X^D = -1).
        let mut ext = [[0i32; 3 * D]; POLY_CHUNKS];
        let mut shifted = [0i64; D];
        let k = (0..l)
            .map(|i| (1i64 << (b - 1)) << (b as usize * i))
            .sum::<i64>();
        let (half, mask) = (1i64 << (b - 1), (1i64 << b) - 1);
        for r0 in (0..h0).step_by(ROWS) {
            let rn = ROWS.min(h0 - r0);
            for (j, t) in terms.iter().enumerate() {
                for r in r0..r0 + rn {
                    // The digits as `decompose::digits_of` cuts them, plane by plane.
                    let src: &[u64; D] = poly[(j * h0 + r) * D..][..D]
                        .try_into()
                        .expect("an element");
                    for (x, &v) in shifted.iter_mut().zip(src) {
                        let c = if v > Q / 2 {
                            (v as i64).wrapping_sub(Q as i64)
                        } else {
                            v as i64
                        };
                        *x = c.wrapping_add(k);
                    }
                    for (d, e) in ext.iter_mut().enumerate() {
                        let sh = b as usize * d;
                        let top = d + 1 == l;
                        let (a, rest) = e.split_at_mut(D);
                        let (m, z) = rest.split_at_mut(D);
                        for i in 0..D {
                            let y = shifted[i] >> sh;
                            let x = ((if top { y } else { y & mask }) - half) as i32;
                            a[i] = x;
                            m[i] = x.wrapping_neg();
                            z[i] = x;
                        }
                    }
                    for (d, e) in ext.iter().enumerate() {
                        // A local copy stays in registers over the terms.
                        let mut acc = out[l * r + d];
                        for &off in t {
                            let src: &[i32; D] = e[off..off + D].try_into().expect("a rotation");
                            for i in 0..D {
                                acc[i] = acc[i].wrapping_add(src[i]);
                            }
                        }
                        out[l * r + d] = acc;
                    }
                }
            }
        }
        out
    }
}

/// $`Wc`$: `out[k] = sum_col c[col] W[k][col]`, by blocks of rows whose sums stay in cache
/// while every column adds into them.
fn fold<B: Blocks + ?Sized>(w: &B, height: usize, c: &[R]) -> Vec<u64> {
    const K: usize = 64;
    let mut out = vec![0u64; height * D];
    let mut buf = Vec::new();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if c.len() <= 2048 {
        let mut sums = vec![0u64; K * 2 * D];
        let mut ok = true;
        for k0 in (0..height).step_by(K) {
            let kn = K.min(height - k0);
            sums.fill(0);
            for (col, cc) in c.iter().enumerate() {
                let (block, _) = w.block(height, col, k0, kn, &mut buf);
                ok &= crate::simd::rokoko_axpy(&mut sums, cc, block, kn);
            }
            if !ok {
                break;
            }
            for k in 0..kn {
                let s = &sums[k * 2 * D..(k + 1) * 2 * D];
                for j in 0..D / 2 {
                    let e = u128::from(s[j]) + (u128::from(s[D / 2 + j]) << 52);
                    let o = u128::from(s[D + j]) + (u128::from(s[D + D / 2 + j]) << 52);
                    out[(k0 + k) * D + j] = crate::rokoko::ring::reduce128(e);
                    out[(k0 + k) * D + D / 2 + j] = crate::rokoko::ring::reduce128(o);
                }
            }
        }
        if ok {
            return out;
        }
    }
    let mut accs: Vec<Acc> = (0..K).map(|_| Acc::new()).collect();
    for k0 in (0..height).step_by(K) {
        let kn = K.min(height - k0);
        for a in &mut accs[..kn] {
            *a = Acc::new();
        }
        for (col, cc) in c.iter().enumerate() {
            let (block, _) = w.block(height, col, k0, kn, &mut buf);
            for (k, a) in accs[..kn].iter_mut().enumerate() {
                a.mac(&block[k * D..(k + 1) * D], cc);
            }
        }
        for (k, a) in accs[..kn].iter().enumerate() {
            a.reduce_into(&mut out[(k0 + k) * D..(k0 + k + 1) * D]);
        }
    }
    out
}

/// Paste the levels of a tree into $`\hat w`$.
fn paste_tree(
    what: &mut [u64],
    what_coef: &mut [i32],
    layout: &Layout,
    id: TreeId,
    data: &[LevelData],
) {
    for (l, d) in data.iter().enumerate() {
        let s = &d.shape;
        for row in 0..s.rows {
            let placed = layout.part(Part::Tree {
                tree: id,
                level: l,
                row,
            });
            let base = s.committed_index(row, 0, 0);
            for b in &placed.blocks {
                let range = (base + b.local) * D..(base + b.local + b.len) * D;
                what[b.start * D..(b.start + b.len) * D]
                    .copy_from_slice(&d.committed[range.clone()]);
                what_coef[b.start * D..(b.start + b.len) * D]
                    .copy_from_slice(&d.committed_coef[range]);
            }
        }
    }
}

/// The point after the sumcheck, as the next openings' layers: the inner (row) layers are the
/// low $`\log_2h'`$ variables, the outer (column) layers the rest, both most significant
/// first.
fn next_point(r: &[F2], next_h: usize) -> (Vec<R>, Vec<R>) {
    let lh = ilog(next_h);
    let inner: Vec<R> = r[..lh].iter().rev().map(|&f| embedded(f)).collect();
    let outer: Vec<R> = r[lh..].iter().rev().map(|&f| embedded(f)).collect();
    (inner, outer)
}

/// The statement of the round after this one: `count` openings at the point (the point is
/// fixed by $`\sigma`$, so the conjugate openings coincide), each with the claim $`z_0`$.
fn next_openings(r: &[F2], next_h: usize, z0: &R, count: usize) -> Vec<Opening> {
    let (inner, outer) = next_point(r, next_h);
    (0..count)
        .map(|_| Opening {
            inner: inner.clone(),
            outer: outer.clone(),
            claim: *z0,
        })
        .collect()
}

/// The roots that the gadgets check, by tree.
fn tree_roots(
    round: &Round,
    commitment: &[R],
    opening: Vec<R>,
    proj: Vec<(TreeId, Vec<R>)>,
) -> Vec<(TreeId, Vec<R>)> {
    let _ = round;
    let mut out = vec![
        (TreeId::Commitment, commitment.to_vec()),
        (TreeId::Opening, opening),
    ];
    out.extend(proj);
    out
}

/// The shape of what follows `round`: its height, width and basic rank.
pub(crate) struct NextShape<'a> {
    pub(crate) round: Option<&'a Round>,
    pub(crate) last: &'a Last,
}

impl NextShape<'_> {
    fn height(&self) -> usize {
        self.round.map_or(self.last.height, |r| r.height)
    }
    fn rank(&self) -> usize {
        self.round.map_or(self.last.rank, |r| r.rank)
    }
    fn openings(&self) -> usize {
        self.round.map_or(self.last.openings, |r| r.openings)
    }
}

fn slots_vec(v: &[u64]) -> Vec<R> {
    v.as_chunks::<D>().0.to_vec()
}

/// The prover of a sumcheck round. Returns the next statement (openings) and witness.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_round(
    round: &Round,
    index: u32,
    next: &NextShape<'_>,
    commitment: &[R],
    openings: &[Opening],
    wit: RoundWitness,
    opened: Option<Vec<u64>>,
    pk: &mut ProverKeys,
    ch: &mut Writer,
) -> Result<(Vec<Opening>, Next), Error> {
    let (h, w) = (round.height, round.width);
    let layout = Layout::of(round);
    let shapes = trees(round);
    let shape = |id: TreeId| {
        shapes
            .iter()
            .find(|(t, _, _)| *t == id)
            .map(|s| s.2.clone())
            .expect("tree")
    };
    for (_, _, levels) in &shapes {
        for s in levels {
            pk.prepare(s.committed_len, s.rank);
        }
    }
    pk.prepare(h, round.rank);
    // 1. The opening T = (l_j^T W)_j and its tree.
    let t = match opened {
        Some(t) if openings.len() == 1 && t.len() == w * D => t,
        _ => {
            let ls: Vec<Vec<u64>> = openings.iter().map(|o| expand(&o.inner)).collect();
            let lrefs: Vec<&[u64]> = ls.iter().map(|v| &v[..]).collect();
            let mut t = vec![0u64; openings.len() * w * D];
            rows_times_slots(&lrefs, &wit.w, h, &mut t);
            t
        }
    };
    let opening_tree = commit_tree(pk, &shape(TreeId::Opening), &t);
    let opening_root = slots_vec(&opening_tree.last().expect("level").commitment);
    ch.uniform(&opening_root)?;
    // 2. The projection.
    let mut proj_trees: Vec<(TreeId, Vec<LevelData>)> = Vec::new();
    let mut proj_roots: Vec<(TreeId, Vec<R>)> = Vec::new();
    let mut fine: Option<(Vec<FineBatch>, Vec<u64>, Vec<u64>)> = None;
    let mut coarse_j: Option<TernaryMatrix> = None;
    match &round.projection {
        Projection::Skip => {}
        Projection::Coarse { ratio, .. } => {
            let seed = ch.seed();
            let j =
                TernaryMatrix::sample(&seed, index, PROJECTION_HEIGHT, ratio * PROJECTION_HEIGHT)?;
            let v = project::coarse_image(&j, &wit.coef, h);
            let tree = commit_tree(pk, &shape(TreeId::Coarse), &v);
            let root = slots_vec(&tree.last().expect("level").commitment);
            ch.uniform(&root)?;
            proj_roots.push((TreeId::Coarse, root));
            proj_trees.push((TreeId::Coarse, tree));
            coarse_j = Some(j);
        }
        Projection::Fine { ratio, .. } => {
            let seed = ch.seed();
            let j =
                TernaryMatrix::sample(&seed, index, PROJECTION_HEIGHT, ratio * PROJECTION_HEIGHT)?;
            let (v, _) = project::fine_image(&j, &wit.coef, h);
            let ct_tree = commit_tree(pk, &shape(TreeId::FineCt), &v);
            let ct_root = slots_vec(&ct_tree.last().expect("level").commitment);
            ch.uniform(&ct_root)?;
            let iw = ratio * PROJECTION_HEIGHT / D;
            let mut zq = |n| ch.zq(n);
            let layers = fine_layers(&mut zq, h / iw, w)?;
            let batches = fine_batches(&j, &layers);
            let mut brow = Vec::with_capacity(BATCHES * w * D);
            let computed;
            let ws = match &wit.w {
                Slots::Stored(ws) => ws,
                digits => {
                    computed = digits.to_vec(h);
                    &computed
                }
            };
            for fb in &batches {
                brow.extend(project::batched_row(
                    ws,
                    h,
                    &project::tensor_zq(&fb.c0),
                    &fb.jb,
                ));
            }
            let b_tree = commit_tree(pk, &shape(TreeId::FineBatched), &brow);
            let b_root = slots_vec(&b_tree.last().expect("level").commitment);
            ch.uniform(&b_root)?;
            proj_roots.push((TreeId::FineCt, ct_root));
            proj_roots.push((TreeId::FineBatched, b_root));
            proj_trees.push((TreeId::FineCt, ct_tree));
            proj_trees.push((TreeId::FineBatched, b_tree));
            fine = Some((batches, v, brow));
        }
    }
    // 3. Fold.
    let cseed = ch.seed();
    let cc = challenge_coefficients(&cseed, w)?;
    let c: Vec<R> = cc
        .iter()
        .map(|x| {
            let mut s = [0u64; D];
            to_slots(x, &mut s);
            s
        })
        .collect();
    let z = match &wit.w {
        Slots::Digits(p) if w <= 2048 => fold_digits(p, h, &cc),
        stored => fold(stored, h, &c),
    };
    // 4. The next witness.
    let mut what = vec![0u64; layout.len() * D];
    let mut what_coef = vec![0i32; layout.len() * D];
    {
        // Plane i of element k (local index i h + k) goes where the layout places it.
        let placed = layout.part(Part::Folded);
        let mut dest = vec![usize::MAX; round.fold_chunks * h];
        for b in &placed.blocks {
            for t in 0..b.len {
                dest[b.local + t] = b.start + t;
            }
        }
        let mut planes = [0u64; MAX_CHUNKS * D];
        let mut planes_coef = [0i32; MAX_CHUNKS * D];
        for k in 0..h {
            decompose_slots_coef(
                &z[k * D..(k + 1) * D],
                round.fold_base_log,
                round.fold_chunks,
                &mut planes,
                Some(&mut planes_coef),
                D,
            );
            for i in 0..round.fold_chunks {
                let d = dest[i * h + k];
                if d != usize::MAX {
                    what[d * D..(d + 1) * D].copy_from_slice(&planes[i * D..(i + 1) * D]);
                    what_coef[d * D..(d + 1) * D].copy_from_slice(&planes_coef[i * D..(i + 1) * D]);
                }
            }
        }
    }
    paste_tree(
        &mut what,
        &mut what_coef,
        &layout,
        TreeId::Commitment,
        &wit.tree,
    );
    paste_tree(
        &mut what,
        &mut what_coef,
        &layout,
        TreeId::Opening,
        &opening_tree,
    );
    for (id, tree) in &proj_trees {
        paste_tree(&mut what, &mut what_coef, &layout, *id, tree);
    }
    // 5. Commit to the next witness U (h' x w' by columns: U = what).
    let nh = next.height();
    let nrank = next.rank();
    pk.prepare(nh, nrank);
    let keyrows: Vec<&[u64]> = (0..nrank).map(|i| pk.row(nh, i)).collect();
    let nw = layout.len() / nh;
    let mut y = vec![0u64; nrank * nw * D];
    rows_times_matrix(&keyrows, &what, nh, &mut y);
    let next_wit = match next.round {
        Some(nr) => {
            let nshapes = trees(nr);
            let cshape = nshapes
                .iter()
                .find(|(t, _, _)| *t == TreeId::Commitment)
                .expect("tree")
                .2
                .clone();
            for s in &cshape {
                pk.prepare(s.committed_len, s.rank);
            }
            let ntree = commit_tree(pk, &cshape, &y);
            let root = slots_vec(&ntree.last().expect("level").commitment);
            ch.uniform(&root)?;
            Next::Round(RoundWitness {
                w: Slots::Stored(what),
                coef: what_coef,
                tree: ntree,
            })
        }
        None => {
            ch.uniform(&slots_vec(&y))?;
            Next::Last {
                w: what,
                coef: what_coef,
            }
        }
    };
    // The next witness, which the sumcheck reads without a copy.
    let what: &[u64] = match &next_wit {
        Next::Round(RoundWitness {
            w: Slots::Stored(w),
            ..
        })
        | Next::Last { w, .. } => w,
        Next::Round(_) => unreachable!("a round's next witness is stored"),
    };
    // 6. The coarse flattener.
    let proj = match (&round.projection, coarse_j, fine) {
        (Projection::Coarse { ratio, .. }, Some(j), _) => {
            let h_img = h / ratio;
            let s: Vec<F2> = (0..ilog(h_img))
                .map(|_| ch.field())
                .collect::<Result<_, _>>()?;
            let split = ilog(h_img) - ilog(PROJECTION_HEIGHT);
            let phi1 = project::tensor_f(&s[split..]);
            let m = project::row_combination_f(&j, &phi1);
            ProjData::Coarse {
                phi0: s[..split].to_vec(),
                phi: s,
                m,
            }
        }
        (Projection::Fine { ratio, .. }, _, Some((batches, v, brow))) => {
            // kappa_b = <c2, B_b> - e_b <c2 (x) c0 (x) e0, V'>.
            let h_img = h / ratio;
            let mut kappa = Vec::with_capacity(BATCHES);
            for (b, fb) in batches.iter().enumerate() {
                let c2 = project::tensor_zq(&fb.c2);
                let mut layers = fb.c2.clone();
                layers.extend(&fb.c0);
                layers.extend(&fb.e0);
                let t = project::tensor_zq(&layers);
                let mut s1 = [0u64; D];
                for (col, &c2c) in c2.iter().enumerate() {
                    let x = scale(&brow[(b * w + col) * D..][..D], c2c);
                    s1 = gadgets::radd(&s1, &x);
                }
                let mut s2 = [0u64; D];
                for (e, &te) in t.iter().enumerate().take(h_img * w) {
                    let x = scale(&v[e * D..(e + 1) * D], te);
                    s2 = gadgets::radd(&s2, &x);
                }
                kappa.push(rsub(&s1, &rmul(&fb.e, &s2)));
            }
            ProjData::Fine { batches, kappa }
        }
        _ => ProjData::Skip,
    };
    // 7. The norm claims.
    let n = layout.len();
    let inner_blocks = innermost(round, &layout);
    let mut v = Acc::new();
    let mut vmi = Acc::new();
    let mut cx = [0u64; D];
    for x in 0..n {
        conj_slots(&what[x * D..(x + 1) * D], &mut cx);
        v.mac(&what[x * D..(x + 1) * D], &cx);
    }
    for &(start, len) in &inner_blocks {
        for x in start..start + len {
            conj_slots(&what[x * D..(x + 1) * D], &mut cx);
            vmi.mac(&what[x * D..(x + 1) * D], &cx);
        }
    }
    let (mut vr, mut vmir) = ([0u64; D], [0u64; D]);
    v.reduce_into(&mut vr);
    vmi.reduce_into(&mut vmir);
    ch.uniform(&[vr, vmir])?;
    if let ProjData::Fine { kappa, .. } = &proj {
        ch.uniform(kappa)?;
    }
    // 8. Batching and the sumcheck.
    let roots = tree_roots(round, commitment, opening_root, proj_roots);
    let gadgets = build_gadgets(round, openings, &c, &proj, &roots);
    let bseed = ch.seed();
    let (gammas, delta) = batching(&bseed, gadgets.len() + 1)?;
    let a = gadgets::table(&gadgets, &gammas[..gadgets.len()], &layout, pk);
    let gmi = gammas[gadgets.len()];
    let mut sparse: Vec<(usize, R)> = inner_blocks
        .iter()
        .flat_map(|&(start, len)| (start..start + len).map(|x| (x, gmi)))
        .collect();
    sparse.sort_unstable_by_key(|e| e.0);
    let mut sc = sumcheck::Prover::new(a, std::borrow::Cow::Borrowed(what), sparse, delta);
    let mut point = Vec::with_capacity(layout.n as usize);
    for _ in 0..layout.n {
        let c = sc.round();
        ch.field3(&c)?;
        let f = ch.field()?;
        sc.fold(f);
        point.push(f);
    }
    let z0 = sc.z0();
    ch.uniform(&[z0])?;
    Ok((next_openings(&point, nh, &z0, next.openings()), next_wit))
}

fn scale(a: &[u64], s: u64) -> R {
    let mut out: R = a.try_into().expect("D words");
    crate::rokoko::ring::scale_assign(&mut out, s);
    out
}

/// Bounds: $`\sqrt{\mathrm{ct}(v)}\le\beta`$ for $`\mathrm{ct}(v)\in[0,q)`$.
fn norm_ok(v: &R, bound: f64) -> bool {
    let ct = ct_slots(v);
    (ct as f64).sqrt() <= bound
}

/// The verifier of a sumcheck round. Returns the next openings and the next commitment (the
/// root of the next round's tree, or the last round's basic commitment).
pub(crate) fn verify_round(
    round: &Round,
    index: u32,
    next: &NextShape<'_>,
    commitment: &[R],
    openings: &[Opening],
    keys: &Keys,
    ch: &mut Reader<'_>,
) -> Result<(Vec<Opening>, Vec<R>), Error> {
    let (h, w) = (round.height, round.width);
    let layout = Layout::of(round);
    let shapes = trees(round);
    let root_len = |id: TreeId| {
        shapes
            .iter()
            .find(|(t, _, _)| *t == id)
            .expect("tree")
            .1
            .root_len()
    };
    let opening_root = ch.uniform(root_len(TreeId::Opening))?;
    let mut proj_roots = Vec::new();
    let mut coarse_j = None;
    let mut fine_batches = None;
    match &round.projection {
        Projection::Skip => {}
        Projection::Coarse { ratio, .. } => {
            let seed = ch.seed();
            coarse_j = Some(TernaryMatrix::sample(
                &seed,
                index,
                PROJECTION_HEIGHT,
                ratio * PROJECTION_HEIGHT,
            )?);
            proj_roots.push((TreeId::Coarse, ch.uniform(root_len(TreeId::Coarse))?));
        }
        Projection::Fine { ratio, .. } => {
            let seed = ch.seed();
            let j =
                TernaryMatrix::sample(&seed, index, PROJECTION_HEIGHT, ratio * PROJECTION_HEIGHT)?;
            proj_roots.push((TreeId::FineCt, ch.uniform(root_len(TreeId::FineCt))?));
            let iw = ratio * PROJECTION_HEIGHT / D;
            let mut zq = |n| ch.zq(n);
            let layers = fine_layers(&mut zq, h / iw, w)?;
            fine_batches = Some(self::fine_batches(&j, &layers));
            proj_roots.push((
                TreeId::FineBatched,
                ch.uniform(root_len(TreeId::FineBatched))?,
            ));
        }
    }
    let cseed = ch.seed();
    let c = challenges(&cseed, w)?;
    let next_commitment = match next.round {
        Some(nr) => ch.uniform(nr.commitment.root_len())?,
        None => ch.uniform(next.rank() * (layout.len() / next.height()))?,
    };
    let proj = match (&round.projection, coarse_j, fine_batches) {
        (Projection::Coarse { ratio, .. }, Some(j), _) => {
            let h_img = h / ratio;
            let s: Vec<F2> = (0..ilog(h_img))
                .map(|_| ch.field())
                .collect::<Result<_, _>>()?;
            let split = ilog(h_img) - ilog(PROJECTION_HEIGHT);
            let phi1 = project::tensor_f(&s[split..]);
            let m = project::row_combination_f(&j, &phi1);
            ProjData::Coarse {
                phi0: s[..split].to_vec(),
                phi: s,
                m,
            }
        }
        (Projection::Fine { .. }, _, Some(batches)) => ProjData::Fine {
            batches,
            kappa: Vec::new(),
        },
        _ => ProjData::Skip,
    };
    let norms = ch.uniform(2)?;
    let (v, vmi) = (norms[0], norms[1]);
    let proj = match proj {
        ProjData::Fine { batches, .. } => {
            let kappa = ch.uniform(BATCHES)?;
            if kappa.iter().any(|k| ct_slots(k) != 0) {
                return Err(Error::InvalidProof);
            }
            ProjData::Fine { batches, kappa }
        }
        p => p,
    };
    if !norm_ok(&v, round.norm_bound) || !norm_ok(&vmi, round.inner_norm_bound) {
        return Err(Error::InvalidProof);
    }
    let roots = tree_roots(round, commitment, opening_root, proj_roots);
    let gadgets = build_gadgets(round, openings, &c, &proj, &roots);
    let bseed = ch.seed();
    let (gammas, delta) = batching(&bseed, gadgets.len() + 1)?;
    let gmi = gammas[gadgets.len()];
    let mut total = gadgets::claims(&gadgets, &gammas[..gadgets.len()]);
    total = gadgets::radd(&total, &v);
    total = gadgets::radd(&total, &rmul(&gmi, &vmi));
    let mut claim = sumcheck::phi(&delta, &total);
    let mut point = Vec::with_capacity(layout.n as usize);
    for _ in 0..layout.n {
        let sent = ch.field3()?;
        let full = complete(sent, claim);
        let f = ch.field()?;
        claim = eval_poly(&full, f);
        point.push(f);
    }
    let z0 = ch.uniform(1)?[0];
    let mut z1 = [0u64; D];
    conj_slots(&z0, &mut z1);
    let a = gadgets::evaluate(&gadgets, &gammas[..gadgets.len()], &layout, keys, &point);
    let s = indicator_mle(&innermost(round, &layout), &point);
    let bval = gadgets::radd(&one(), &gadgets::rmul_f(&gmi, s));
    let fin = gadgets::radd(&rmul(&a, &z0), &rmul(&rmul(&bval, &z0), &z1));
    if sumcheck::phi(&delta, &fin) != claim {
        return Err(Error::InvalidProof);
    }
    Ok((
        next_openings(&point, next.height(), &z0, next.openings()),
        next_commitment,
    ))
}

/// The prover of the last round.
pub(crate) fn prove_last(
    last: &Last,
    index: u32,
    openings: &[Opening],
    w_mat: &[u64],
    coef: &[i32],
    ch: &mut Writer,
) -> Result<(), Error> {
    let (h, w) = (last.height, last.width);
    // T without its last column.
    let ls: Vec<Vec<u64>> = openings.iter().map(|o| expand(&o.inner)).collect();
    let lrefs: Vec<&[u64]> = ls.iter().map(|v| &v[..]).collect();
    let mut t = vec![0u64; openings.len() * w * D];
    rows_times_matrix(&lrefs, w_mat, h, &mut t);
    let mut sent = Vec::new();
    for j in 0..openings.len() {
        for col in 0..w - 1 {
            sent.push(t[(j * w + col) * D..][..D].try_into().expect("D words"));
        }
    }
    ch.uniform(&sent)?;
    let seed = ch.seed();
    let j = TernaryMatrix::sample(
        &seed,
        index,
        PROJECTION_HEIGHT,
        last.ratio * PROJECTION_HEIGHT,
    )?;
    let (v, _) = project::fine_image(&j, coef, h);
    ch.short(&slots_vec(&v))?;
    let iw = last.ratio * PROJECTION_HEIGHT / D;
    let mut zq = |n| ch.zq(n);
    let layers = fine_layers(&mut zq, h / iw, 1)?;
    let mut brow = Vec::new();
    for fb in &fine_batches(&j, &layers) {
        brow.extend(project::batched_row(
            w_mat,
            h,
            &project::tensor_zq(&fb.c0),
            &fb.jb,
        ));
    }
    ch.uniform(&slots_vec(&brow))?;
    let cseed = ch.seed();
    let c = challenges(&cseed, w)?;
    let z = fold(w_mat, h, &c);
    ch.gaussian(&slots_vec(&z))?;
    Ok(())
}

/// $`\mathrm{tensor}(x)^Tz`$, in $`\mathbb F`$ when every layer is in the diagonal copy.
fn tensor_dot(layers: &[R], z: &[u64]) -> R {
    let fl: Option<Vec<F2>> = layers
        .iter()
        .map(|a| crate::rokoko::field::as_embedded(a))
        .collect();
    let mut out = [0u64; D];
    match fl {
        Some(fl) => {
            let t = project::tensor_f(&fl);
            let mut acc = [F2::ZERO; 64];
            for (k, &tk) in t.iter().enumerate() {
                let e = &z[k * D..(k + 1) * D];
                for (jj, a) in acc.iter_mut().enumerate() {
                    *a += slot(e, jj) * tk;
                }
            }
            for (jj, a) in acc.iter().enumerate() {
                crate::rokoko::field::set_slot(&mut out, jj, *a);
            }
        }
        None => dot(&expand(layers), z, &mut out),
    }
    out
}

/// The verifier of the last round, given the basic commitment $`Y`$ of its witness.
pub(crate) fn verify_last(
    last: &Last,
    index: u32,
    openings: &[Opening],
    y: &[R],
    key_rows: &[Vec<u64>],
    ch: &mut Reader<'_>,
) -> Result<(), Error> {
    let (h, w) = (last.height, last.width);
    let k = openings.len();
    let sent = ch.uniform(k * (w - 1))?;
    // Rebuild the last column of T from the claims.
    let mut t: Vec<R> = Vec::with_capacity(k * w);
    for (j, o) in openings.iter().enumerate() {
        let r = expand(&o.outer);
        let mut s = o.claim;
        for col in 0..w - 1 {
            let x = rmul(
                &sent[j * (w - 1) + col],
                r[col * D..(col + 1) * D].try_into().expect("D words"),
            );
            s = rsub(&s, &x);
        }
        let last_r: R = r[(w - 1) * D..w * D].try_into().expect("D words");
        let mut inv_r = [0u64; D];
        for jj in 0..64 {
            let f = slot(&last_r, jj);
            if f.is_zero() {
                return Err(Error::InvalidProof);
            }
            crate::rokoko::field::set_slot(&mut inv_r, jj, f.inv());
        }
        t.extend_from_slice(&sent[j * (w - 1)..(j + 1) * (w - 1)]);
        t.push(rmul(&s, &inv_r));
    }
    let seed = ch.seed();
    let j = TernaryMatrix::sample(
        &seed,
        index,
        PROJECTION_HEIGHT,
        last.ratio * PROJECTION_HEIGHT,
    )?;
    let h_img = h / last.ratio;
    let v = ch.short(h_img * w)?;
    let iw = last.ratio * PROJECTION_HEIGHT / D;
    let mut zq = |n| ch.zq(n);
    let layers = fine_layers(&mut zq, h / iw, 1)?;
    let batches = fine_batches(&j, &layers);
    let brow = ch.uniform(BATCHES * w)?;
    let cseed = ch.seed();
    let c = challenges(&cseed, w)?;
    let (z, zc) = ch.gaussian(h)?;
    let z_flat = z.concat();
    // The commitment: F z = sum_col Y[i][col] c_col.
    for (i, row) in key_rows.iter().enumerate().take(last.rank) {
        let mut lhs = [0u64; D];
        dot(row, &z_flat, &mut lhs);
        let mut rhs = [0u64; D];
        for col in 0..w {
            let p = rmul(&y[i * w + col], &c[col]);
            rhs = gadgets::radd(&rhs, &p);
        }
        if lhs != rhs {
            return Err(Error::InvalidProof);
        }
    }
    // The openings: <l_j, z> = sum_col T[j][col] c_col.
    let mut seen: Vec<(&Opening, R)> = Vec::new();
    for (jj, o) in openings.iter().enumerate() {
        let lhs = match seen.iter().find(|(p, _)| p.inner == o.inner) {
            Some((_, v)) => *v,
            None => {
                let v = tensor_dot(&o.inner, &z_flat);
                seen.push((o, v));
                v
            }
        };
        let mut rhs = [0u64; D];
        for col in 0..w {
            rhs = gadgets::radd(&rhs, &rmul(&t[jj * w + col], &c[col]));
        }
        if lhs != rhs {
            return Err(Error::InvalidProof);
        }
    }
    // The projection: <z, jb_b> = sum_col B_b[col] c_col and ct(B_b[col]) = c1^T V_tr[:, col].
    let out_len = PROJECTION_HEIGHT / D;
    for (b, fb) in batches.iter().enumerate() {
        let mut lhs = [0u64; D];
        dot(&fb.jb.concat(), &z_flat, &mut lhs);
        let mut rhs = [0u64; D];
        for col in 0..w {
            rhs = gadgets::radd(&rhs, &rmul(&brow[b * w + col], &c[col]));
        }
        if lhs != rhs {
            return Err(Error::InvalidProof);
        }
        let c1 = project::tensor_zq(&layers[b][1]);
        for col in 0..w {
            let mut s = 0u64;
            for m in 0..out_len {
                let mut coeffs = [0u64; D];
                from_slots(&v[col * h_img + m], &mut coeffs);
                for (l, &x) in coeffs.iter().enumerate() {
                    s = crate::rokoko::ring::add(s, crate::rokoko::ring::mul(c1[m * D + l], x));
                }
            }
            if ct_slots(&brow[b * w + col]) != s {
                return Err(Error::InvalidProof);
            }
        }
    }
    let zn: u128 = zc
        .iter()
        .flatten()
        .map(|&x| (i128::from(x) * i128::from(x)) as u128)
        .sum();
    let vn: u128 = v.iter().map(|e| norm_sq_slots(e)).sum();
    if (zn as f64).sqrt() > last.witness_norm_bound
        || (vn as f64).sqrt() > last.projection_norm_bound
    {
        return Err(Error::InvalidProof);
    }
    let _ = (inv(1), mul_slots as fn(&[u64], &[u64], &mut [u64]));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ring::{add_assign, mul_slots, tests::TestRng};
    use super::*;

    /// The fold of the committed digits in coefficients equals the fold of their slots, at the
    /// coefficient bound and with 2048 columns.
    #[test]
    fn coefficient_fold_matches_the_slot_fold() {
        use super::super::ring::lift;
        let mut rng = TestRng(96);
        for &(h0, width) in &[(3usize, 5usize), (40, 3), (2, 2048)] {
            let edge = (1i64 << 30) - 1;
            let poly: Vec<u64> = (0..h0 * width * D)
                .map(|i| match i % 7 {
                    0 => lift(edge),
                    1 => lift(-edge),
                    _ => lift((rng.next() % (1 << 31)) as i64 - (1 << 30) + 1),
                })
                .collect();
            let cc = challenge_coefficients(&[3u8; 32], width).unwrap();
            let c = challenges(&[3u8; 32], width).unwrap();
            let want = fold(&Slots::Digits(poly.clone()), 2 * h0, &c);
            assert_eq!(
                fold_digits(&poly, 2 * h0, &cc),
                want,
                "h0={h0} width={width}"
            );
        }
    }

    /// The fold against products and sums, with a partial last block of rows.
    #[test]
    fn fold_matches_products() {
        let mut rng = TestRng(95);
        let (height, width) = (70usize, 5usize);
        let w: Vec<u64> = (0..height * width * D).map(|_| rng.residue()).collect();
        let c: Vec<R> = (0..width)
            .map(|_| core::array::from_fn(|_| rng.residue()))
            .collect();
        let z = fold(w.as_slice(), height, &c);
        for k in [0usize, 1, 63, 64, 69] {
            let mut want = [0u64; D];
            for (col, cc) in c.iter().enumerate() {
                let mut p = [0u64; D];
                mul_slots(&w[(col * height + k) * D..][..D], cc, &mut p);
                add_assign(&mut want, &p);
            }
            assert_eq!(&z[k * D..(k + 1) * D], &want[..], "row {k}");
        }
    }
}
