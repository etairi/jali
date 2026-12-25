//! Every transform domain against the primes in words of `NTT_PRIMES`: the exact CRT gives the same
//! coefficients for products and for sums of [`NADDS`] products, at moduli of every width that
//! the domains tell apart and at every degree, on random operands and on the largest ones.
use super::*;
use crate::math::ring::Backend;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// Moduli of one word: tiny ones, both sides of $`2^{31}`$, $`2^{32}`$, $`2^{48}`$ and
/// $`2^{62}`$, and the largest below $`2^{63}`$. Then moduli of two words: the smallest, both sides
/// of $`2^{64}`$, $`2^{69.4}`$, both sides of $`2^{94}`$ and $`2^{96}`$, $`2^{99}`$, $`2^{110}`$, and
/// the largest below $`2^{126}`$. Even and composite ones are among them.
fn moduli() -> Vec<u128> {
    let around = |bits: u32| [(1u128 << bits) - 1, 1 << bits, (1 << bits) + 1];
    let mut out = vec![2, 3, 4, 13, 3329, 65557, 4294967197, 9693066462701];
    out.extend([31, 32, 48, 62].into_iter().flat_map(around));
    out.extend([(1 << 63) - 1, 1 << 63, (1 << 63) + 1]);
    out.extend([64, 94, 96].into_iter().flat_map(around));
    out.extend([800602353498606932557, (1 << 99) + 2829, (1 << 110) - 21]);
    out.extend([(1 << 126) - 2, (1 << 126) - 1]);
    out
}

/// The operands of case 0 have every coefficient $`\lfloor q/2\rfloor`$, the largest centred value,
/// those of case 1 alternate it with the most negative one, and those of case 2 are random.
fn operand(ring: &Arc<Ring>, case: usize, rng: &mut Rng) -> Poly {
    let q = int::to_u128(&ring.q).expect("below 2^128");
    let coefficients = (0..ring.d)
        .map(|i| match (case, i % 2) {
            (0, _) | (1, 0) => q / 2,
            (1, _) => (q / 2 + 1) % q,
            _ => ((u128::from(rng.next()) << 64) | u128::from(rng.next())) % q,
        })
        .map(U256::from_u128)
        .collect();
    Poly::from_canonical(ring.clone(), coefficients)
}

/// What the domain gives for some operands: them back, a product, a sum of [`NADDS`] products
/// each way, and a sum of three.
fn results(ring: &Arc<Ring>, case: usize) -> Vec<Vec<U256>> {
    let mut rng = Rng(77);
    let polys: Vec<Poly> = (0..4).map(|_| operand(ring, case, &mut rng)).collect();
    let hats: Vec<PolyNtt> = polys.iter().map(Poly::to_ntt).collect();
    for (poly, hat) in polys.iter().zip(&hats) {
        assert_eq!(hat.to_poly().unwrap(), *poly);
    }
    let mut lazy = LazySum::new(ring);
    let mut eager: Option<RnsProduct> = None;
    let mut out = vec![hats[0].product(&hats[1]).unwrap().reduce().unwrap()];
    for i in 0..NADDS {
        let (a, b) = (&hats[i % 2], &hats[2 + i / 2 % 2]);
        lazy.mac(a, b).unwrap();
        let product = a.product(b).unwrap();
        match &mut eager {
            Some(sum) => sum.add_assign(&product).unwrap(),
            None => eager = Some(product),
        }
        if i == 2 {
            out.push(eager.as_ref().unwrap().reduce().unwrap());
        }
    }
    assert_eq!(lazy.mac(&hats[0], &hats[1]), Err(Error::Overflow));
    out.push(eager.unwrap().reduce().unwrap());
    out.push(lazy.reduce().unwrap());
    assert_eq!(out[2], out[3], "the two sums");
    out.iter().map(|p| p.coefficients().to_vec()).collect()
}

fn check(degree: usize) {
    let mut lanes = 0;
    for q in moduli() {
        let q = U256::from_u128(q);
        let reference = Ring::over(q, degree, &[Backend::Words]).unwrap().unwrap();
        let expected: Vec<_> = (0..3).map(|case| results(&reference, case)).collect();
        for backend in Backend::ALL {
            let Some(ring) = Ring::over(q, degree, &[*backend]).unwrap() else {
                continue;
            };
            lanes += usize::from(*backend == Backend::Lanes);
            for (case, expected) in expected.iter().enumerate() {
                let got = results(&ring, case);
                assert_eq!(got, *expected, "q {q} d {degree} {backend:?} case {case}");
            }
        }
    }
    // The lanes serve all of these moduli or, where their kernels do not run, none.
    assert!(lanes == 0 || lanes == moduli().len(), "{lanes}");
}

#[test]
fn every_domain_gives_the_same_products_at_degrees_64_and_128() {
    check(64);
    check(128);
}

#[test]
fn every_domain_gives_the_same_products_at_degrees_256_and_512() {
    check(256);
    check(512);
}

#[test]
fn every_domain_gives_the_same_products_at_degree_1024() {
    check(1024);
}

/// Rings of the same modulus and degree are equal, also over different backends, where their
/// transforms may even have the same length. Debug builds catch a product of the two.
#[cfg(debug_assertions)]
#[test]
fn transforms_over_two_backends_do_not_mix() {
    let over = |backend| Ring::over(U256::from_u64(3329), 64, &[backend]).unwrap();
    let Some(lanes) = over(Backend::Lanes) else {
        return;
    };
    let words = over(Backend::Words).unwrap();
    assert_eq!(lanes, words);
    let one = |ring| Poly::constant(ring, 1).to_ntt();
    let (a, b) = (one(lanes), one(words));
    assert_eq!(a.residues.0.len(), b.residues.0.len());
    let product = std::panic::AssertUnwindSafe(|| a.product(&b).is_ok());
    assert!(std::panic::catch_unwind(product).is_err());
}
