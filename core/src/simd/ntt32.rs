//! Products in $`\mathbb Z_q[X]/(X^d+1)`$ for $`q<2^{126}`$ in lanes of 32 bits: the negacyclic
//! transforms, the sums of products of transforms and the exact CRT behind `math::PolyNtt` and
//! `labrador::ring::Rq`, eight lanes at a time with AVX2 (`avx2`) and four with NEON (`neon`).
//!
//! Neither instruction set has the high half of a 64-bit product, which the transforms over the
//! 62-bit primes of `NTT_PRIMES` need for every twiddle. These transforms run over [`PRIMES`],
//! just below $`2^{31}/3`$, instead. A product by a twiddle then takes a few 32-bit
//! multiplications, a value may reach $`3p`$ in signed and $`6p`$ in unsigned lanes, so that few
//! additions need a reduction, and products add up in 64-bit lanes without one
//! ([`Lanes::LIMIT`]). Everything is integer arithmetic without a branch or an address that
//! depends on a value.
//!
//! A transform holds the residues modulo each prime in turn, two in a word and in an order that
//! only its kernel knows. The transforms are the merged ones of `NttPlan`: with
//! $`\zeta_k=\psi^{\mathrm{brv}(k)}`$ for a primitive $`2d`$-th root $`\psi`$, group $`g`$ of the
//! stage with $`m`$ groups takes the twiddle $`\zeta_{m+g}`$. Two stages at a time make a pass,
//! whose group $`k`$ takes $`\zeta_k,\zeta_{2k},\zeta_{2k+1}`$.
//!
//! The CRT. Let $`P=\prod_jp_j`$ and let $`X`$ be a coefficient of a sum, an integer with
//! $`|X|\le\frac{49}{100}P`$. The inverse transform returns
//! $`y_j\equiv X(P/p_j)^{-1}\pmod{p_j}`$, so $`X=\sum_jy_jP/p_j-aP`$ with
//! $`a=\sum_jy_j/p_j-X/P`$, an integer. As $`X/P`$ is within $`0.49`$ of zero, $`a`$ is the
//! integer nearest to any value within $`0.01`$ of $`\sum_jy_j/p_j`$, and
//! $`\frac6{2^{32}}\sum_jy_j`$ is one, since $`1/p_j`$ exceeds $`6/2^{32}`$ by less than
//! $`3\cdot10^{-4}`$ of itself and $`\sum_j|y_j|/p_j`$ is at most $`6`$. With $`W_j`$ the centred
//! residue of $`P/p_j`$ modulo $`q`$, that of $`-P`$ for $`j=k`$, and $`y_k=a`$, the sum
//! $`S=\sum_{j\le k}y_jW_j`$ is $`X`$ modulo $`q`$, and $`S-cq`$ lies in $`(-q,q)`$ for $`c`$ the
//! integer nearest to $`2^{-32}\sum_jy_jF_j`$ with $`F_j=\lfloor W_j2^{32}/q\rceil`$: the error of
//! $`c`$ against $`S/q`$ is at most $`\frac12+2^{-33}\sum_j|y_j|<1`$, as
//! $`\sum_j|y_j|<2^{32}`$. The kernels compute $`S-cq`$ modulo $`2^{64}`$ for $`q<2^{63}`$
//! (`Word`) and modulo $`2^{128}`$ above (`double`), where it is exact, and add $`q`$ if it is
//! negative.
use crate::math::{
    mod128::Mod128,
    ntt::{mul_mod, pow_mod},
};
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
mod avx2;
mod double;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(test)]
mod tests;

#[cfg(target_arch = "x86_64")]
use avx2 as kernel;
use double::Double;
#[cfg(target_arch = "aarch64")]
use neon as kernel;

/// The largest primes below $`2^{31}/3`$ that are 1 modulo 2048, each with a primitive 2048-th
/// root of unity. A sum of 128 products of centred polynomials needs at most five of them below
/// $`2^{63}`$ and ten below $`2^{126}`$, at every degree up to 1024.
const PRIMES: [(u32, u32); 10] = [
    (715825153, 433011414),
    (715804673, 395604217),
    (715798529, 663950527),
    (715788289, 619219484),
    (715773953, 132187145),
    (715732993, 357437901),
    (715726849, 75640848),
    (715708417, 193682877),
    (715694081, 572311145),
    (715683841, 32108050),
];

/// Whether the kernels run: the processor has AVX2 or NEON, and `JALI_SCALAR` is unset. Decided
/// once per process.
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !super::scalar_forced() && kernel::detected())
}

/// The arithmetic of one modulus and degree over the first primes of [`PRIMES`]. A value exists
/// only where the kernels run, which is what makes its methods safe.
#[derive(Debug)]
#[doc(hidden)]
pub struct Lanes {
    d: usize,
    plans: Vec<kernel::Plan>,
    crt: Crt,
}

/// The way of coefficients in and out, by the words that they take.
#[derive(Debug)]
enum Crt {
    /// $`q<2^{63}`$.
    Word(Word),
    /// $`2^{63}\le q<2^{126}`$.
    Double(Double),
}

/// The sum of two sums after [`Lanes::reduce`] is one that it takes.
const _: () = assert!(2 * Lanes::REDUCED <= Lanes::LIMIT);

impl Lanes {
    /// The products of two transforms that a sum may hold when [`Lanes::finish`] or
    /// [`Lanes::reduce`] takes it.
    #[doc(hidden)]
    pub const LIMIT: u32 = kernel::LIMIT;
    /// The products as which a sum counts after [`Lanes::reduce`].
    #[doc(hidden)]
    pub const REDUCED: u32 = kernel::REDUCED;

    /// The primes of [`PRIMES`], in order.
    #[doc(hidden)]
    pub fn primes() -> Vec<u64> {
        PRIMES.iter().map(|(p, _)| u64::from(*p)).collect()
    }

    /// The arithmetic modulo $`2\le q<2^{63}`$ for a power of two from 64 to 1024 as the degree
    /// over the first `k` primes, two to five. `None` where the kernels do not run.
    #[doc(hidden)]
    pub fn new(q: u64, d: usize, k: usize) -> Option<Self> {
        assert!((2..1 << 63).contains(&q) && (2..=5).contains(&k));
        let crt = |primes: &_| Crt::Word(Word::new(q, primes));
        Self::with(d, k, |p| (q % u64::from(p)) as u32, crt)
    }

    /// [`Lanes::new`] for $`2^{63}\le q<2^{126}`$, over two to ten primes.
    #[doc(hidden)]
    pub fn double(q: &Mod128, d: usize, k: usize) -> Option<Self> {
        assert!((2..=PRIMES.len()).contains(&k));
        let crt = |primes: &_| Crt::Double(Double::new(q, primes));
        Self::with(d, k, |p| (q.modulus() % u128::from(p)) as u32, crt)
    }

    /// For $`q`$ given by its residues and the constants of its CRT.
    fn with(
        d: usize,
        k: usize,
        q_mod: impl Fn(u32) -> u32,
        crt: impl FnOnce(&[(u32, u32)]) -> Crt,
    ) -> Option<Self> {
        if !enabled() {
            return None;
        }
        assert!((64..=1024).contains(&d) && d.is_power_of_two());
        let primes = &PRIMES[..k];
        let plans = primes
            .iter()
            .enumerate()
            .map(|(i, &(p, _))| {
                let modulus = u64::from(p);
                let others = primes.iter().filter(|(other, _)| *other != p);
                let cofactor = others.fold(d as u64, |acc, (other, _)| {
                    acc * u64::from(*other) % modulus
                });
                // The last pass of the inverse multiplies by 2^32 d^-1 (P/p)^-1, as a sum enters
                // it divided by 2^32 (Montgomery reduction).
                let scale = (1 << 32) % modulus * pow_mod(cofactor, modulus - 2, modulus);
                kernel::Plan::new(Prime::get(i, d), (scale % modulus) as u32, q_mod(p))
            })
            .collect();
        let crt = crt(primes);
        Some(Self { d, plans, crt })
    }

    /// The words of a transform, $`kd/2`$. A sum of products has twice as many.
    #[doc(hidden)]
    pub fn hat_len(&self) -> usize {
        self.plans.len() * self.d / 2
    }

    /// The transform of canonical coefficients modulo $`q<2^{63}`$, taken as their centred
    /// representatives.
    #[inline]
    #[doc(hidden)]
    pub fn forward(&self, a: &[u64], out: &mut [u64]) {
        assert!(a.len() == self.d && out.len() == self.hat_len());
        let Crt::Word(crt) = &self.crt else {
            panic!("coefficients of one word")
        };
        // SAFETY: a value of this type exists only where the processor has the instructions
        // (`new`), here and in the methods below.
        unsafe { kernel::forward(&self.plans, crt, a, out) }
    }

    /// [`Lanes::forward`] for $`2^{63}\le q<2^{126}`$.
    #[inline]
    #[doc(hidden)]
    pub fn forward_double(&self, a: &[u128], out: &mut [u64]) {
        assert!(a.len() == self.d && out.len() == self.hat_len());
        let Crt::Double(crt) = &self.crt else {
            panic!("coefficients of two words")
        };
        // SAFETY: as in `forward`.
        unsafe { kernel::forward_double(&self.plans, crt, a, out) }
    }

    /// `sums += a ⊙ b` for the transforms `a` and `b`, without a reduction.
    #[inline]
    #[doc(hidden)]
    pub fn mac(&self, sums: &mut [u64], a: &[u64], b: &[u64]) {
        assert!(a.len() == b.len() && sums.len() == 2 * a.len());
        // SAFETY: as in `forward`.
        unsafe { kernel::mac(sums, a, b) }
    }

    /// Reduces a sum of at most [`Lanes::LIMIT`] products so that it counts as
    /// [`Lanes::REDUCED`].
    #[doc(hidden)]
    pub fn reduce(&self, sums: &mut [u64]) {
        assert_eq!(sums.len(), 2 * self.hat_len());
        // SAFETY: as in `forward`.
        unsafe { kernel::reduce(&self.plans, sums) }
    }

    /// The canonical coefficients modulo $`q<2^{63}`$ of a sum of at most [`Lanes::LIMIT`]
    /// products, which it overwrites, if the integers behind them are at most
    /// $`\frac{49}{100}P`$ in magnitude.
    #[doc(hidden)]
    pub fn finish(&self, sums: &mut [u64], out: &mut [u64]) {
        assert!(sums.len() == 2 * self.hat_len() && out.len() == self.d);
        let Crt::Word(crt) = &self.crt else {
            panic!("coefficients of one word")
        };
        // SAFETY: as in `forward`.
        unsafe { kernel::finish(&self.plans, crt, sums, out) }
    }

    /// [`Lanes::finish`] for $`2^{63}\le q<2^{126}`$.
    #[doc(hidden)]
    pub fn finish_double(&self, sums: &mut [u64], out: &mut [u128]) {
        assert!(sums.len() == 2 * self.hat_len() && out.len() == self.d);
        let Crt::Double(crt) = &self.crt else {
            panic!("coefficients of two words")
        };
        // SAFETY: as in `forward`.
        unsafe { kernel::finish_double(&self.plans, crt, sums, out) }
    }
}

/// What a prime $`p`$ needs at one degree, whatever the modulus.
#[derive(Debug)]
struct Prime {
    p: u32,
    /// $`\zeta_1^{-1}`$, $`\zeta_2^{-1}`$ and $`\zeta_3^{-1}`$.
    last: [u32; 3],
    forward: kernel::Tables,
    inverse: kernel::Tables,
}

impl Prime {
    /// Prime `i` of [`PRIMES`] at the degree `d`, made once per process, since the statement
    /// compiler makes a ring for every form that it lowers: at most 50 of them, a little more
    /// than $`16d`$ bytes each.
    fn get(i: usize, d: usize) -> &'static Self {
        static ALL: [[OnceLock<Prime>; 5]; PRIMES.len()] =
            [const { [const { OnceLock::new() }; 5] }; PRIMES.len()];
        ALL[i][d.trailing_zeros() as usize - 6].get_or_init(|| {
            let (p, root) = PRIMES[i];
            Self::new(p, root, d)
        })
    }

    /// For the prime `p` with the 2048-th root `root`.
    fn new(p: u32, root: u32, d: usize) -> Self {
        let modulus = u64::from(p);
        let psi = pow_mod(root.into(), (1024 / d) as u64, modulus);
        // zeta_k for k < d, the powers of psi in bit-reversed order.
        let zetas = |psi: u64| -> Vec<u32> {
            let mut powers = vec![1u64; d];
            for i in 1..d {
                powers[i] = powers[i - 1] * psi % modulus;
            }
            let shift = usize::BITS - d.trailing_zeros();
            (0..d)
                .map(|k| powers[k.reverse_bits() >> shift] as u32)
                .collect()
        };
        let inverse = zetas(pow_mod(psi, modulus - 2, modulus));
        Self {
            p,
            last: [inverse[1], inverse[2], inverse[3]],
            forward: kernel::Tables::new(&zetas(psi), p),
            inverse: kernel::Tables::new(&inverse, p),
        }
    }
}

/// $`p^{-1}\bmod2^{32}`$, by Newton's iteration: each step doubles the correct low bits, one at
/// the start.
fn p_inv(p: u32) -> u32 {
    (0..5).fold(1u32, |x, _| {
        x.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(x)))
    })
}

/// The representative of $`x<p`$ in $`(-p/2,p/2]`$.
#[cfg(target_arch = "aarch64")]
fn centred(x: u32, p: u32) -> i32 {
    if x > p / 2 {
        x as i32 - p as i32
    } else {
        x as i32
    }
}

/// The constants of the CRT (the module's notation) modulo $`q<2^{63}`$: for each $`j\le k`$ the
/// words $`(l,h,F_j)`$ with $`W_j=l+h2^{32}`$ and $`-2^{31}\le l<2^{31}`$, and $`q`$ split the same
/// way, all $`h`$ modulo $`2^{32}`$.
#[derive(Debug)]
struct Word {
    q: u64,
    q_split: (i32, i32),
    terms: Vec<[i32; 3]>,
}

/// $`x=l+h2^{32}`$ with $`-2^{31}\le l<2^{31}`$ and $`h`$ modulo $`2^{32}`$, for $`|x|<2^{63}`$.
fn split(x: i64) -> (i32, i32) {
    let low = x as i32;
    (low, (x.wrapping_sub(low.into()) >> 32) as i32)
}

impl Word {
    fn new(q: u64, primes: &[(u32, u32)]) -> Self {
        let product = |skip: Option<u32>| {
            let factors = primes.iter().map(|(p, _)| *p).filter(|p| Some(*p) != skip);
            factors.fold(1 % q, |acc, p| mul_mod(acc, u64::from(p) % q, q))
        };
        let residues = primes
            .iter()
            .map(|(p, _)| product(Some(*p)))
            .chain([(q - product(None)) % q]);
        let terms = residues
            .map(|w| {
                let mut w = if w > q / 2 {
                    w as i64 - q as i64
                } else {
                    w as i64
                };
                // The nearest integer to w 2^32 / q, in [-2^31, 2^31]. For the upper end, w
                // next to q/2, take w - q instead, which gives -2^31.
                let ratio = |w: i64| {
                    let doubled = 2 * (i128::from(w) << 32) + i128::from(q);
                    doubled.div_euclid(2 * i128::from(q)) as i64
                };
                if ratio(w) == 1 << 31 {
                    w -= q as i64;
                }
                let (low, high) = split(w);
                [
                    low,
                    high,
                    i32::try_from(ratio(w)).expect("at most 2^31 in magnitude"),
                ]
            })
            .collect();
        Self {
            q,
            q_split: split(q as i64),
            terms,
        }
    }
}
