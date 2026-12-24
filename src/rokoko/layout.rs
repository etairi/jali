//! The layout of a round's next witness $`\hat w`$: the components (the digits of the folded
//! witness and of every level of every commitment tree), cut into dyadic blocks and placed in a
//! vector of length $`2^n`$, the next power of two of their total.
//!
//! Components are taken in decreasing size, ties in the order of collection, and each block,
//! largest first, goes to the lowest position aligned to its size whose range is still free.
//! A block of size $`2^s`$ at position $`p`$ is the set of indices whose top $`n-s`$ bits are
//! $`p/2^s`$, so a component is addressed by prefixes (the paper's `pack`, Lemma 3, for
//! components that are not powers of two).
use super::params::{BATCHES, Level, Projection, Round};

/// The commitment trees of a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TreeId {
    /// The basic commitment $`Y=FW`$, one row per key row.
    Commitment,
    /// The opening $`T`$, one row per opening.
    Opening,
    /// The coarse projection image.
    Coarse,
    /// The fine projection image (coefficients).
    FineCt,
    /// The two batched rows of the fine projection.
    FineBatched,
}

/// A component of $`\hat w`$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Part {
    /// The digits of the folded witness, digit-major.
    Folded,
    /// Row `row` of level `level` of a tree, digit-major.
    Tree {
        tree: TreeId,
        level: usize,
        row: usize,
    },
}

/// A dyadic block: component indices `local..local + len` at `start..start + len` of
/// $`\hat w`$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Block {
    pub(crate) local: usize,
    pub(crate) len: usize,
    pub(crate) start: usize,
}

/// A placed component.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Placed {
    pub(crate) part: Part,
    pub(crate) size: usize,
    pub(crate) blocks: Vec<Block>,
}

/// The shape of one level of a commitment tree: `rows` input rows of `row_len` ring elements,
/// committed as `segments` rows of `planes` digit planes of `row_len` elements, the real rows
/// and planes first and zeros elsewhere: a vector of `committed_len` elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LevelShape {
    pub(crate) base_log: u32,
    pub(crate) chunks: usize,
    pub(crate) rank: usize,
    pub(crate) rows: usize,
    pub(crate) row_len: usize,
    pub(crate) segments: usize,
    pub(crate) planes: usize,
    pub(crate) committed_len: usize,
}

impl LevelShape {
    fn new(level: &Level, rows: usize, row_len: usize) -> Self {
        let segments = rows.next_power_of_two();
        let planes = level.chunks.next_power_of_two();
        Self {
            base_log: level.base_log,
            chunks: level.chunks,
            rank: level.rank,
            rows,
            row_len,
            segments,
            planes,
            committed_len: segments * planes * row_len,
        }
    }

    /// The size of one row's component: its real digit planes.
    pub(crate) fn component_size(&self) -> usize {
        self.chunks * self.row_len
    }

    /// The index in the committed vector of digit `plane` of element `col` of row `row`.
    pub(crate) fn committed_index(&self, row: usize, plane: usize, col: usize) -> usize {
        (row * self.planes + plane) * self.row_len + col
    }
}

/// The levels of a tree whose first level commits `rows` rows of `row_len` elements.
pub(crate) fn tree_shapes(top: &Level, rows: usize, row_len: usize) -> Vec<LevelShape> {
    let mut out = Vec::new();
    let (mut rows, mut row_len) = (rows, row_len);
    for l in top.levels() {
        out.push(LevelShape::new(l, rows, row_len));
        if l.next.is_some() {
            assert!(
                l.rank.is_power_of_two(),
                "a level with a next level has a power-of-two rank"
            );
        }
        rows = 1;
        row_len = l.rank;
    }
    out
}

/// The trees of a round with their level shapes, in the order of the protocol.
pub(crate) fn trees(round: &Round) -> Vec<(TreeId, &Level, Vec<LevelShape>)> {
    let (h, w) = (round.height, round.width);
    let mut out = vec![
        (
            TreeId::Commitment,
            &round.commitment,
            tree_shapes(&round.commitment, round.rank, w),
        ),
        (
            TreeId::Opening,
            &round.opening,
            tree_shapes(&round.opening, round.openings, w),
        ),
    ];
    match &round.projection {
        Projection::Skip => {}
        Projection::Coarse { ratio, tree } => {
            out.push((TreeId::Coarse, tree, tree_shapes(tree, 1, h / ratio * w)));
        }
        Projection::Fine {
            ratio,
            ct_tree,
            batched_tree,
        } => {
            out.push((
                TreeId::FineCt,
                ct_tree,
                tree_shapes(ct_tree, 1, h / ratio * w),
            ));
            out.push((
                TreeId::FineBatched,
                batched_tree,
                tree_shapes(batched_tree, 1, BATCHES * w),
            ));
        }
    }
    out
}

/// The layout of a round's next witness.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    /// $`\log_2`$ of the length of $`\hat w`$.
    pub(crate) n: u32,
    /// The sum of the component sizes (the tests compare it with the reference's).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) total: usize,
    /// One past the highest index used (likewise).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) top: usize,
    pub(crate) parts: Vec<Placed>,
}

impl Layout {
    /// The layout of `round`'s next witness.
    pub(crate) fn of(round: &Round) -> Self {
        let mut comps: Vec<(Part, usize)> = vec![(Part::Folded, round.height * round.fold_chunks)];
        for (id, _, shapes) in trees(round) {
            for (level, s) in shapes.iter().enumerate() {
                for row in 0..s.rows {
                    comps.push((
                        Part::Tree {
                            tree: id,
                            level,
                            row,
                        },
                        s.component_size(),
                    ));
                }
            }
        }
        let total: usize = comps.iter().map(|c| c.1).sum();
        let len = total.next_power_of_two();
        let n = len.trailing_zeros();
        // Stable sort by decreasing size.
        let mut order: Vec<usize> = (0..comps.len()).collect();
        order.sort_by(|&a, &b| comps[b].1.cmp(&comps[a].1));
        let mut used: Vec<(usize, usize)> = Vec::new(); // (start, end), sorted
        let mut parts = vec![None; comps.len()];
        for &i in &order {
            let (part, size) = comps[i];
            let mut blocks = Vec::new();
            let mut local = 0;
            for bit in (0..usize::BITS).rev() {
                let blen = 1usize << bit;
                if size & blen == 0 {
                    continue;
                }
                let start = first_fit(&used, blen, len);
                let at = used.partition_point(|&(s, _)| s < start);
                used.insert(at, (start, start + blen));
                blocks.push(Block {
                    local,
                    len: blen,
                    start,
                });
                local += blen;
            }
            parts[i] = Some(Placed { part, size, blocks });
        }
        let top = used.iter().map(|&(_, e)| e).max().unwrap_or(0);
        Self {
            n,
            total,
            top,
            parts: parts.into_iter().map(|p| p.expect("placed")).collect(),
        }
    }

    /// The length of $`\hat w`$.
    pub(crate) fn len(&self) -> usize {
        1 << self.n
    }

    /// The component `part`.
    pub(crate) fn part(&self, part: Part) -> &Placed {
        self.parts
            .iter()
            .find(|p| p.part == part)
            .expect("component of the layout")
    }
}

/// The lowest position aligned to `blen` whose range is free: 0 or an end of a used range
/// rounded up.
fn first_fit(used: &[(usize, usize)], blen: usize, len: usize) -> usize {
    let mut candidates: Vec<usize> = std::iter::once(0)
        .chain(used.iter().map(|&(_, e)| e.next_multiple_of(blen)))
        .collect();
    candidates.sort_unstable();
    for c in candidates {
        if c + blen > len {
            continue;
        }
        let at = used.partition_point(|&(_, e)| e <= c);
        if at == used.len() || used[at].0 >= c + blen {
            return c;
        }
    }
    panic!("no room for a block of the layout")
}

#[cfg(test)]
mod tests {
    use super::super::params::{Size, chain};
    use super::*;

    /// The totals and composed lengths of the reference's chains (two openings after the first
    /// round), from its configuration generator.
    #[test]
    fn composed_lengths_match_the_reference() {
        let want: [(Size, &[usize]); 5] = [
            (Size::P22, &[9772, 4184, 3672, 1944, 1024]),
            (Size::P24, &[19500, 5720, 3672, 1944, 1024]),
            (Size::P26, &[44120, 21058, 5720, 3672, 1944, 1024]),
            (Size::P28, &[88152, 25666, 6744, 3672, 1944, 1024]),
            (Size::P30, &[184408, 50308, 7256, 3672, 1944, 1024]),
        ];
        for (size, totals) in want {
            let c = chain(size, 2);
            assert_eq!(c.rounds.len(), totals.len());
            for (i, r) in c.rounds.iter().enumerate() {
                let l = Layout::of(r);
                assert_eq!(l.total, totals[i], "{size:?} round {i}");
                let (nh, nw) = match c.rounds.get(i + 1) {
                    Some(n) => (n.height, n.width),
                    None => (c.last.height, c.last.width),
                };
                assert_eq!(l.len(), nh * nw, "{size:?} round {i}");
            }
        }
    }

    #[test]
    fn root_layout_of_p26_matches_the_reference() {
        let c = chain(Size::P26, 2);
        let l = Layout::of(&c.rounds[0]);
        assert_eq!(l.top, 44128);
        let f = l.part(Part::Folded);
        assert_eq!(
            f.blocks,
            vec![Block {
                local: 0,
                len: 32768,
                start: 0
            }]
        );
        // Opening level 1: 32 at 44096, 8 at 44080, 4 at 44076 (out of order, a gap of 8).
        let o = l.part(Part::Tree {
            tree: TreeId::Opening,
            level: 1,
            row: 0,
        });
        let starts: Vec<usize> = o.blocks.iter().map(|b| b.start).collect();
        assert_eq!(starts, vec![44096, 44080, 44076]);
        // Every index is used at most once.
        let mut seen = vec![false; l.len()];
        for p in &l.parts {
            for b in &p.blocks {
                assert_eq!(b.start % b.len, 0);
                for x in &mut seen[b.start..b.start + b.len] {
                    assert!(!*x);
                    *x = true;
                }
            }
        }
    }
}
