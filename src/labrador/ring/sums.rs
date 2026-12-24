//! Sums of products in the transform domain.
use super::{Domain, Lanes, Rq};
use crate::math::{
    SmallCrt,
    ntt::{NttPlan, add_mod},
};
use crate::wipe::Secret;
use zeroize::Zeroize;

/// Sums of products of transforms, one for each of a number of polynomials, exact for any number
/// of products. The CRT reconstructs a sum of up to [`Rq::capacity`] products, so a full sum
/// first moves its value modulo $`q`$ out of the transform domain (`Rq::spill`), and
/// [`Rq::finish_into`] adds what was moved. That depends on the number of products, not on
/// their values.
#[derive(Clone, Debug)]
pub(crate) struct HatSums {
    /// The sums side by side, [`Rq::sum_len`] words each: canonical residues, or in 32-bit
    /// lanes the 64-bit sums of the products of residues.
    words: Vec<u64>,
    loads: Vec<Load>,
    /// The canonical coefficients that have left the sums, empty as long as none has.
    pub(super) spilled: Vec<u64>,
}

/// How many products a sum holds.
#[derive(Clone, Copy, Debug, Default)]
struct Load {
    /// The products whose integer coefficients add up in it, at most [`Rq::capacity`].
    products: u32,
    /// The products as which its words count, at most [`Lanes::LIMIT`], in 32-bit lanes.
    lazy: u32,
}

impl Zeroize for HatSums {
    fn zeroize(&mut self) {
        self.words.zeroize();
        self.spilled.zeroize();
    }
}

impl Rq {
    /// The words of a sum in [`HatSums`].
    fn sum_len(&self) -> usize {
        match &self.domain {
            Domain::Lanes(lanes) => 2 * lanes.hat_len(),
            _ => self.hat_len(),
        }
    }

    /// `count` sums of no products.
    pub(crate) fn sums(&self, count: usize) -> HatSums {
        HatSums {
            words: vec![0; count * self.sum_len()],
            loads: vec![Load::default(); count],
            spilled: Vec::new(),
        }
    }

    /// Adds the product of the polynomials with transforms `a` and `b` to sum `x`.
    #[inline]
    pub(crate) fn mac(&self, sums: &mut HatSums, x: usize, a: &[u64], b: &[u64]) {
        debug_assert!(a.len() == self.hat_len() && b.len() == self.hat_len());
        if sums.loads[x].products == self.capacity {
            self.spill(sums, x);
        }
        let len = self.sum_len();
        let words = &mut sums.words[x * len..(x + 1) * len];
        let load = &mut sums.loads[x];
        load.products += 1;
        match &self.domain {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Domain::Ifma { plans, .. } => {
                let blocks = a.chunks_exact(self.d).zip(b.chunks_exact(self.d));
                for ((t, sum), (a, b)) in
                    plans.iter().zip(words.chunks_exact_mut(self.d)).zip(blocks)
                {
                    crate::simd::ifma_mac(t, sum, a, b);
                }
            }
            Domain::Lanes(lanes) => {
                if load.lazy == Lanes::LIMIT {
                    lanes.reduce(words);
                    load.lazy = Lanes::REDUCED;
                }
                lanes.mac(words, a, b);
                load.lazy += 1;
            }
            Domain::Words { plans, .. } => {
                let blocks = a.chunks_exact(self.d).zip(b.chunks_exact(self.d));
                for ((plan, sum), (a, b)) in
                    plans.iter().zip(words.chunks_exact_mut(self.d)).zip(blocks)
                {
                    mac_words(plan, sum, a, b);
                }
            }
        }
    }

    /// Adds each sum of `other` to the sum of the same index.
    pub(crate) fn merge(&self, sums: &mut HatSums, other: &HatSums) {
        debug_assert_eq!(sums.loads.len(), other.loads.len());
        let len = self.sum_len();
        for (x, (load, words)) in other
            .loads
            .iter()
            .zip(other.words.chunks_exact(len))
            .enumerate()
        {
            if sums.loads[x].products > self.capacity - load.products {
                self.spill(sums, x);
            }
            let to = &mut sums.words[x * len..(x + 1) * len];
            let total = &mut sums.loads[x];
            total.products += load.products;
            match &self.domain {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                Domain::Ifma { plans, .. } => {
                    for ((t, a), b) in plans
                        .iter()
                        .zip(to.chunks_exact_mut(self.d))
                        .zip(words.chunks_exact(self.d))
                    {
                        add_residues(a, b, t.plan.modulus());
                    }
                }
                Domain::Lanes(lanes) => {
                    // Reduced, both together count as few enough products. The addition is the
                    // same in signed and in unsigned lanes.
                    let mut reduced;
                    let mut words = words;
                    let mut lazy = load.lazy;
                    if total.lazy + lazy > Lanes::LIMIT {
                        lanes.reduce(to);
                        reduced = Secret::new(words.to_vec());
                        lanes.reduce(&mut reduced);
                        words = &reduced;
                        (total.lazy, lazy) = (Lanes::REDUCED, Lanes::REDUCED);
                    }
                    for (a, b) in to.iter_mut().zip(words) {
                        *a = a.wrapping_add(*b);
                    }
                    total.lazy += lazy;
                }
                Domain::Words { plans, .. } => {
                    for ((plan, a), b) in plans
                        .iter()
                        .zip(to.chunks_exact_mut(self.d))
                        .zip(words.chunks_exact(self.d))
                    {
                        add_residues(a, b, plan.modulus());
                    }
                }
            }
        }
        if !other.spilled.is_empty() {
            sums.spilled.resize(sums.loads.len() * self.d, 0);
            self.add_assign(&mut sums.spilled, &other.spilled);
        }
    }

    /// The canonical coefficients of sum `x`, which is left with no products.
    pub(crate) fn finish_into(&self, sums: &mut HatSums, x: usize, out: &mut [u64]) {
        debug_assert_eq!(out.len(), self.d);
        let len = self.sum_len();
        let words = &mut sums.words[x * len..(x + 1) * len];
        match &self.domain {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            Domain::Ifma { plans, crt, .. } => {
                for (t, block) in plans.iter().zip(words.chunks_exact_mut(self.d)) {
                    crate::simd::ifma_inverse(t, block);
                }
                reconstruct(crt, words, out);
            }
            Domain::Lanes(lanes) => lanes.finish(words, out),
            Domain::Words { plans, crt } => {
                for (plan, block) in plans.iter().zip(words.chunks_exact_mut(self.d)) {
                    plan.inverse_mont(block);
                }
                reconstruct(crt, words, out);
            }
        }
        words.fill(0);
        sums.loads[x] = Load::default();
        if !sums.spilled.is_empty() {
            let spilled = &mut sums.spilled[x * self.d..(x + 1) * self.d];
            self.add_assign(out, spilled);
            spilled.fill(0);
        }
    }

    /// Moves the value of sum `x` modulo $`q`$ out of the transform domain.
    #[cold]
    fn spill(&self, sums: &mut HatSums, x: usize) {
        let mut value = Secret::new(vec![0; self.d]);
        self.finish_into(sums, x, &mut value);
        if sums.spilled.is_empty() {
            sums.spilled = vec![0; sums.loads.len() * self.d];
        }
        sums.spilled[x * self.d..(x + 1) * self.d].copy_from_slice(&value);
    }
}

/// The CRT of the blocks of `words`, at most four, a block for each prime.
fn reconstruct(crt: &SmallCrt, words: &[u64], out: &mut [u64]) {
    let mut residues: [&[u64]; 4] = [&[]; 4];
    let blocks = words.chunks_exact(out.len());
    let count = blocks.len();
    for (slot, block) in residues.iter_mut().zip(blocks) {
        *slot = block;
    }
    crt.reconstruct_into(&residues[..count], out);
}

/// `sum += a ⊙ b` for transforms of `plan`.
#[inline]
fn mac_words(plan: &NttPlan, sum: &mut [u64], a: &[u64], b: &[u64]) {
    let p = plan.modulus();
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::mont_mac(sum, a, b, p, plan.neg_inv()) {
        return;
    }
    for ((x, y), z) in sum.iter_mut().zip(a).zip(b) {
        *x = add_mod(*x, plan.mont_mul(*y, *z), p);
    }
}

/// `a += b` for residues modulo $`p`$.
fn add_residues(a: &mut [u64], b: &[u64], p: u64) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::add_mod(a, b, p) {
        return;
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x = add_mod(*x, *y, p);
    }
}
