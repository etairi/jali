//! The parameter sets: chains of rounds, each with its witness shape, ranks, decompositions,
//! projection and norm bounds, as in the reference implementation of the paper (sets `p-22` to
//! `p-30`, the `instantiation.rs` of commit `b2a29ce`), so that sizes and work compare.
//!
//! The norm bounds are the reference's measured norms times 1.85: they hold for honest proofs
//! with a margin that was measured, not derived (see `docs/rokoko.md`).

/// One level of a recursive commitment: its input is decomposed into `chunks` digits of
/// `base_log` bits and committed with `rank` key rows, and `next` commits that commitment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Level {
    pub(crate) base_log: u32,
    pub(crate) chunks: usize,
    pub(crate) rank: usize,
    pub(crate) next: Option<Box<Level>>,
}

impl Level {
    pub(crate) fn new(base_log: u32, chunks: usize, rank: usize, next: Option<Level>) -> Self {
        Self {
            base_log,
            chunks,
            rank,
            next: next.map(Box::new),
        }
    }

    /// The levels from this one inwards.
    pub(crate) fn levels(&self) -> Vec<&Level> {
        let mut out = vec![self];
        let mut l = self;
        while let Some(n) = &l.next {
            out.push(n);
            l = n;
        }
        out
    }

    /// The rank of the innermost level: the number of ring elements of the tree's root.
    pub(crate) fn root_len(&self) -> usize {
        self.levels().last().expect("one level").rank
    }
}

/// The innermost level of every tree of the sets: base $`2^5`$, 11 digits, rank 1.
fn last() -> Level {
    Level::new(5, 11, 1, None)
}

/// The random projection of a round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Projection {
    /// No projection (the first round, where the extracted witness may keep slack).
    Skip,
    /// $`\Pi^{\mathrm{proj\text-c}}`$: ring elements, image committed by `tree`.
    Coarse { ratio: usize, tree: Level },
    /// $`\Pi^{\mathrm{proj\text-f}}`$: coefficients, the image committed by `ct_tree`, the two
    /// batched rows by `batched_tree`.
    Fine {
        ratio: usize,
        ct_tree: Level,
        batched_tree: Level,
    },
}

/// The rows of every projection matrix.
pub(crate) const PROJECTION_HEIGHT: usize = 256;
/// The batches of a fine projection.
pub(crate) const BATCHES: usize = 2;

/// A round with a sumcheck: commit-project, fold-split and linearise.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Round {
    pub(crate) height: usize,
    pub(crate) width: usize,
    /// Rows of the basic commitment $`F W`$.
    pub(crate) rank: usize,
    pub(crate) openings: usize,
    pub(crate) commitment: Level,
    pub(crate) opening: Level,
    pub(crate) projection: Projection,
    /// The decomposition of the folded witness.
    pub(crate) fold_base_log: u32,
    pub(crate) fold_chunks: usize,
    /// Bounds on $`\lVert\hat w\rVert_2`$ and on the norm of the innermost levels.
    pub(crate) norm_bound: f64,
    pub(crate) inner_norm_bound: f64,
}

/// The last round: the folded witness, the projection images and the opening in the clear.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Last {
    pub(crate) height: usize,
    pub(crate) width: usize,
    pub(crate) ratio: usize,
    pub(crate) rank: usize,
    pub(crate) openings: usize,
    pub(crate) witness_norm_bound: f64,
    pub(crate) projection_norm_bound: f64,
}

/// A parameter set: the committed polynomial's shape and the chain of rounds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Chain {
    /// The name, for example `p-26`, absorbed into the transcript.
    pub(crate) name: &'static str,
    /// The polynomial: `height x width` ring elements with coefficients of magnitude below
    /// $`2^{30}`$, committed as two digits of base $`2^{16}`$ (twice the height).
    pub(crate) poly_height: usize,
    pub(crate) poly_width: usize,
    pub(crate) rounds: Vec<Round>,
    pub(crate) last: Last,
}

/// Coefficients of the committed polynomial are below this in magnitude.
pub const COEFFICIENT_BOUND: u64 = 1 << 30;
/// The decomposition of the committed polynomial: two digits of base $`2^{16}`$.
pub(crate) const POLY_BASE_LOG: u32 = 16;
pub(crate) const POLY_CHUNKS: usize = 2;

/// The margin of the reference over its measured norms.
const MARGIN: f64 = 1.85;

/// The measured norms of the reference, by round (`instantiation.rs`, columns: whole witness,
/// innermost levels).
const NB_22: [[f64; 2]; 6] = [
    [31586.04321531901, 664.4343458913003],
    [32242.99688304423, 933.3954146019788],
    [40528.49433423354, 941.2194218140635],
    [21462.925103536098, 934.9283394998785],
    [20031.19666919578, 18862.171296009376],
    [93834.292153775, 230467.703379454],
];
const NB_24: [[f64; 2]; 6] = [
    [44646.33795732859, 668.5746031670661],
    [42464.83648855839, 933.2770221107986],
    [44926.57335030127, 934.2628109905692],
    [21945.911623808202, 942.6595355694441],
    [20090.157814213406, 18923.73945603775],
    [94437.21929408977, 230698.74991208775],
];
const NB_26: [[f64; 2]; 7] = [
    [52962.016615684115, 939.7074012691397],
    [75752.96866790106, 812.7305826656211],
    [42387.67135618563, 931.4075370105182],
    [46470.407336282304, 940.3568471596301],
    [21745.98323829024, 942.3990662134593],
    [20040.361049641797, 18885.146729639142],
    [93821.23664714722, 227687.86020778533],
];
const NB_28: [[f64; 2]; 7] = [
    [75056.30693685908, 932.2210038397548],
    [97065.21574693995, 815.1349581511028],
    [53440.1325410033, 935.6115646997957],
    [49837.24499809354, 936.1751972787999],
    [22030.68394308266, 940.0765926242393],
    [20048.31496660006, 18881.50155575557],
    [93816.50766256437, 234175.65906814483],
];
const NB_30: [[f64; 2]; 7] = [
    [159046.0282811237, 943.0524905857574],
    [130226.10125086292, 931.624924527033],
    [47236.84904817424, 936.0571563745453],
    [53478.4027154888, 933.0096462523846],
    [22158.50157388807, 936.5121462106084],
    [20022.482063920048, 18852.281347359527],
    [93772.40590920125, 230425.2675077106],
];

/// A parameter set of the reference implementation, by the number of coefficients of its
/// polynomials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    /// $`2^{22}`$ coefficients.
    P22,
    /// $`2^{24}`$ coefficients.
    P24,
    /// $`2^{26}`$ coefficients.
    P26,
    /// $`2^{28}`$ coefficients.
    P28,
    /// $`2^{30}`$ coefficients.
    P30,
}

fn pick<T>(size: Size, small: T, medium: T, large: T) -> T {
    match size {
        Size::P22 | Size::P24 | Size::P26 => small,
        Size::P28 => medium,
        Size::P30 => large,
    }
}

fn tree(base_log: u32, chunks: usize, rank: usize) -> Level {
    Level::new(base_log, chunks, rank, Some(last()))
}

fn fine(ratio: usize, ct_base_log: u32) -> Projection {
    Projection::Fine {
        ratio,
        ct_tree: tree(ct_base_log, 2, 2),
        batched_tree: tree(7, 8, 2),
    }
}

/// The chain of a set, with `openings` openings in every round after the first (the
/// reference's 2, or 1 where the second is redundant).
pub(crate) fn chain(size: Size, openings: usize) -> Chain {
    let nb: &[[f64; 2]] = match size {
        Size::P22 => &NB_22,
        Size::P24 => &NB_24,
        Size::P26 => &NB_26,
        Size::P28 => &NB_28,
        Size::P30 => &NB_30,
    };
    let mut rounds = Vec::new();
    let short = matches!(size, Size::P22 | Size::P24);
    // The first round: no projection, one opening.
    if short {
        let tiny = size == Size::P24;
        rounds.push(Round {
            height: if tiny { 1 << 11 } else { 1 << 10 },
            width: if tiny { 1 << 7 } else { 1 << 6 },
            rank: 10,
            openings: 1,
            commitment: tree(7, 8, 2),
            opening: tree(7, 8, 2),
            projection: Projection::Skip,
            fold_base_log: 6,
            fold_chunks: 4,
            norm_bound: 0.0,
            inner_norm_bound: 0.0,
        });
    } else {
        rounds.push(Round {
            height: pick(size, 1 << 13, 1 << 14, 1 << 15),
            width: pick(size, 1 << 7, 1 << 8, 1 << 9),
            rank: pick(size, 10, 10, 12),
            openings: 1,
            commitment: tree(7, 8, 4),
            opening: tree(7, 8, 4),
            projection: Projection::Skip,
            fold_base_log: pick(size, 6, 6, 7),
            fold_chunks: 4,
            norm_bound: 0.0,
            inner_norm_bound: 0.0,
        });
        // p_1: a coarse projection.
        let r = pick(size, 2, 2, 4);
        rounds.push(Round {
            height: pick(size, 1 << 13, 1 << 13, 1 << 14),
            width: pick(size, 1 << 3, 1 << 4, 1 << 4),
            rank: 6,
            openings,
            commitment: tree(7, 8, r),
            opening: tree(7, 8, r),
            projection: Projection::Coarse {
                ratio: 1 << 5,
                tree: tree(pick(size, 8, 8, 9), 2, r),
            },
            fold_base_log: 7,
            fold_chunks: 2,
            norm_bound: 0.0,
            inner_norm_bound: 0.0,
        });
    }
    // p_2: the first fine projection.
    rounds.push(Round {
        height: match size {
            Size::P22 => 1 << 9,
            Size::P30 => 1 << 11,
            _ => 1 << 10,
        },
        width: 1 << 5,
        rank: 6,
        openings,
        commitment: tree(7, 8, 2),
        opening: tree(7, 8, 2),
        projection: fine(pick(size, 1 << 6, 1 << 5, 1 << 8), 9),
        fold_base_log: 8,
        fold_chunks: 2,
        norm_bound: 0.0,
        inner_norm_bound: 0.0,
    });
    // P_3, P_4, P_5: shared by all sets.
    rounds.push(Round {
        height: 1 << 8,
        width: 1 << 5,
        rank: 6,
        openings,
        commitment: tree(7, 8, 2),
        opening: tree(7, 8, 2),
        projection: fine(1 << 5, 10),
        fold_base_log: 8,
        fold_chunks: 2,
        norm_bound: 0.0,
        inner_norm_bound: 0.0,
    });
    rounds.push(Round {
        height: 1 << 9,
        width: 1 << 3,
        rank: 5,
        openings,
        commitment: tree(7, 8, 2),
        opening: tree(7, 8, 2),
        projection: fine(1 << 5, 9),
        fold_base_log: 7,
        fold_chunks: 2,
        norm_bound: 0.0,
        inner_norm_bound: 0.0,
    });
    rounds.push(Round {
        height: 1 << 8,
        width: 1 << 3,
        rank: 4,
        openings,
        commitment: Level::new(8, 7, 2, None),
        opening: Level::new(8, 7, 2, None),
        projection: Projection::Fine {
            ratio: 1 << 6,
            ct_tree: Level::new(9, 2, 2, None),
            batched_tree: Level::new(8, 7, 2, None),
        },
        fold_base_log: 7,
        fold_chunks: 2,
        norm_bound: 0.0,
        inner_norm_bound: 0.0,
    });
    assert_eq!(rounds.len() + 1, nb.len(), "one norm row per round");
    for (r, b) in rounds.iter_mut().zip(nb) {
        r.norm_bound = b[0] * MARGIN;
        r.inner_norm_bound = b[1] * MARGIN;
    }
    let lb = nb[nb.len() - 1];
    let name = match size {
        Size::P22 => "p-22",
        Size::P24 => "p-24",
        Size::P26 => "p-26",
        Size::P28 => "p-28",
        Size::P30 => "p-30",
    };
    let first = &rounds[0];
    Chain {
        name,
        poly_height: first.height / POLY_CHUNKS,
        poly_width: first.width,
        last: Last {
            height: 1 << 8,
            width: 1 << 2,
            ratio: 1 << 7,
            rank: 4,
            openings,
            witness_norm_bound: lb[0] * MARGIN,
            projection_norm_bound: lb[1] * MARGIN,
        },
        rounds,
    }
}
