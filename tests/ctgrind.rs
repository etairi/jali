//! Memcheck's constant-time check of the provers (feature `ctgrind`), meant to run under Valgrind
//! (`tools/ctgrind.sh`). The witnesses and the proof seeds are marked undefined, so that Memcheck
//! reports every branch and memory address that depends on them. The crate marks public what
//! the protocols reveal by design (`src/ct.rs`), so that the check passes with no report. The
//! relations are those of `examples/possession.rs` (plain mode, also at proof moduli of two
//! words), `examples/extractable.rs` (both modes), one of `tests/placement.rs` with the forms
//! that the witness mapping writes in digits (plain mode) and one with a large approximate bound
//! (plain mode). Outside Valgrind the test only runs the operations.
#![cfg(feature = "lnp")]
#![cfg(feature = "ctgrind")]

use jali::{
    math::{Poly, PolyVec, Ring, U256},
    params::{kyber1024_d64, kyber1024_d64_extraction},
    statement::{Norm, Placement, Statement},
};
use side_channel_toolkit::ctgrind::{running_on_valgrind, secret};
use std::{collections::BTreeMap, sync::Arc};

mod common;
use common::{
    SplitMix64,
    params::{even_divisors, fit_upward, fit_wide, lifting_threshold, power_plus, range_width},
    ring::poly,
};

fn phase(name: &str) {
    if running_on_valgrind() {
        eprintln!("==PHASE== {name}");
    }
}

/// A polynomial whose coefficients are secret: each the sum of its value and a secret zero, so
/// that only the values are undefined (marking a temporary buffer could leave undefined bytes in
/// memory that the allocator hands out again).
fn secret_poly(ring: &Arc<Ring>, c: Vec<i128>) -> Poly {
    let mut zeros = [0i128; 8];
    secret(&mut zeros[..]);
    let c: Vec<i128> = c
        .iter()
        .enumerate()
        .map(|(i, &x)| x + zeros[i % 8])
        .collect();
    Poly::new(ring.clone(), c).unwrap()
}

/// A secret seed of the prover's randomness.
fn secret_seed(b: u8) -> [u8; 32] {
    let mut seed = [b; 32];
    secret(&mut seed[..]);
    seed
}

#[test]
fn provers_under_memcheck() {
    #[cfg(feature = "serde")]
    possession();
    two_words();
    large_values();
    kyber();
    forms();
    phase("done");
}

/// The possession relation, (s0 - 1)(5 - x0) - 1 = 0 mod 13, and its secret witness with
/// s0 = 5 and x0 = -5.
fn possession_relation() -> (Statement, BTreeMap<String, Vec<Poly>>) {
    let source = Ring::new(13, 128).unwrap();
    let mut statement = Statement::new(source.clone());
    statement.var("s", 8, Norm::L2Squared(128)).unwrap();
    statement.var("x", 2, Norm::L2Squared(64)).unwrap();
    let constant = |n| statement.constant(Poly::constant(source.clone(), n));
    let left = statement
        .variable("s", 0)
        .unwrap()
        .add(&constant(-1).unwrap())
        .unwrap();
    let right = constant(5)
        .unwrap()
        .add(
            &statement
                .variable("x", 0)
                .unwrap()
                .scale(&Poly::constant(source.clone(), -1))
                .unwrap(),
        )
        .unwrap();
    let equation = left
        .product_affine(&right)
        .unwrap()
        .add(&constant(-1).unwrap())
        .unwrap();
    statement.eq_mod_p(equation).unwrap();
    let with = |first: i128, count: usize| -> Vec<Poly> {
        (0..count)
            .map(|i| {
                let mut c = vec![0i128; 128];
                c[0] = if i == 0 { first } else { 0 };
                secret_poly(&source, c)
            })
            .collect()
    };
    let witness = BTreeMap::from([("s".into(), with(5, 8)), ("x".into(), with(-5, 2))]);
    (statement, witness)
}

/// The possession relation with the parameters of the example, which are read from JSON, hence
/// the feature `serde`.
#[cfg(feature = "serde")]
fn possession() {
    let (statement, witness) = possession_relation();
    let params =
        jali::params::TboxParams::from_json(include_str!("../examples/fixtures/possession.json"))
            .unwrap();
    let compiled = statement.compile(params).unwrap();
    phase("possession: prove (plain)");
    let proof = compiled
        .prove_bytes_with_seed([33; 32], &witness, b"ctgrind/possession", secret_seed(44))
        .unwrap();
    phase("possession: verify");
    compiled
        .verify_bytes([33; 32], &proof, b"ctgrind/possession")
        .unwrap();
}

/// The factorization of $`2^{120}+524`$, from Sage.
const FACTORS_120: [(&str, u32); 6] = [
    ("2", 2),
    ("3", 1),
    ("5", 2),
    ("7", 1),
    ("786763", 1),
    ("804518911385679509648308237", 1),
];

/// The possession relation at two proof moduli of two words, with parameters fitted for this
/// test only: a prime of 70 bits at degree 128 and $`2^{120}+525`$ at degree 64. The kernels in
/// lanes of 32 bits split a coefficient of two words into three digits below $`2^{94}`$ and into
/// four above. The factorizations of $`q-1`$ are from Sage.
fn two_words() {
    const FACTORS_70: [(&str, u32); 6] = [
        ("2", 2),
        ("3", 1),
        ("239", 1),
        ("2357", 1),
        ("16333", 1),
        ("7253008849", 1),
    ];
    let (statement, witness) = possession_relation();
    let q70 = U256::from_u128(800_797_850_806_849_111_093);
    let cases = [
        ("ctgrind-70-bits-test-only", q70, 128, FACTORS_70),
        (
            "ctgrind-121-bits-test-only",
            power_plus(120, 525),
            64,
            FACTORS_120,
        ),
    ];
    for (id, q, degree, factors) in cases {
        let req = statement.requirements(degree, q).unwrap();
        let params = fit_wide(&req, id, q, &even_divisors(&q, &factors), degree).unwrap();
        let compiled = statement.compile(params).unwrap();
        phase(&format!("{id}: prove (plain)"));
        let proof = compiled
            .prove_bytes_with_seed([34; 32], &witness, b"ctgrind/wide", secret_seed(47))
            .unwrap();
        phase(&format!("{id}: verify"));
        compiled
            .verify_bytes([34; 32], &proof, b"ctgrind/wide")
            .unwrap();
    }
}

/// The relation $`x+s_0=c`$ modulo the proof modulus $`2^{120}+525`$ itself, at degree 64, for a
/// binary `s` and a block `x` with $`\|x\|_\infty\le2^{58}`$, proven approximately. Its bound is
/// too large for a projection of its 64 coefficients in 64-bit sums, and `x` has coefficients
/// above their limit.
fn large_values() {
    const BOUND: u64 = 1 << 58;
    let q = power_plus(120, 525);
    let ring = Ring::with_modulus(q, 64).unwrap();
    let mut rng = SplitMix64(0x2567_0b04);
    let x: Vec<i128> = (0..64)
        .map(|_| rng.below(2 * BOUND + 1) as i128 - i128::from(BOUND))
        .collect();
    assert!(x.iter().any(|x| x.unsigned_abs() > 1 << 57));
    let s: Vec<Vec<i128>> = (0..10).map(|_| rng.binary(64)).collect();
    let sum = x.iter().zip(&s[0]).map(|(x, s)| x + s).collect();
    let mut statement = Statement::new(ring.clone());
    statement.var("s", 10, Norm::Binary).unwrap();
    statement
        .var_placed("x", 1, Norm::Linf(BOUND), Placement::Bdlop)
        .unwrap();
    let variable = |name: &str| statement.variable(name, 0).unwrap();
    let form = variable("x")
        .add(&variable("s"))
        .unwrap()
        .add(&statement.constant(poly(&ring, sum).neg()).unwrap())
        .unwrap();
    statement.eq_mod_p(form).unwrap();
    let req = statement.requirements(64, q).unwrap();
    let id = "ctgrind-large-values-test-only";
    let params = fit_wide(&req, id, q, &even_divisors(&q, &FACTORS_120), 64).unwrap();
    let compiled = statement.compile(params).unwrap();
    let secret = |c: &Vec<i128>| secret_poly(&ring, c.clone());
    let witness = BTreeMap::from([
        ("s".to_string(), s.iter().map(secret).collect()),
        ("x".to_string(), vec![secret(&x)]),
    ]);
    phase("large values: prove (plain)");
    let proof = compiled
        .prove_bytes_with_seed([35; 32], &witness, b"ctgrind/large", secret_seed(48))
        .unwrap();
    phase("large values: verify");
    compiled
        .verify_bytes([35; 32], &proof, b"ctgrind/large")
        .unwrap();
}

/// The Kyber-1024 key relation: A w = t, w ternary. t is computed from w before w is marked
/// secret, as the statement is public.
fn kyber() {
    let ring = Ring::new(3329, 256).unwrap();
    let mut x = 1u64;
    let mut sample = |m: u64| {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 33) % m) as i128
    };
    let w_coeffs: Vec<Vec<i128>> = (0..8)
        .map(|_| (0..256).map(|_| sample(3) - 1).collect())
        .collect();
    let w_public: Vec<Poly> = w_coeffs
        .iter()
        .map(|c| Poly::new(ring.clone(), c.clone()).unwrap())
        .collect();
    let mut statement = Statement::new(ring.clone());
    statement.var("w", 8, Norm::L2Squared(2950)).unwrap();
    for _ in 0..4 {
        let row: Vec<Poly> = (0..8)
            .map(|_| Poly::new(ring.clone(), (0..256).map(|_| sample(3329)).collect()).unwrap())
            .collect();
        let mut t = Poly::zero(ring.clone());
        for (a, wj) in row.iter().zip(&w_public) {
            t = t.sub(&a.mul(wj).unwrap()).unwrap();
        }
        let mut form = statement.constant(t).unwrap();
        for (j, a) in row.iter().enumerate() {
            form = form
                .add(&statement.variable("w", j).unwrap().scale(a).unwrap())
                .unwrap();
        }
        statement.eq_mod_p(form).unwrap();
    }
    let compiled = statement.compile(kyber1024_d64()).unwrap();
    let w: Vec<Poly> = w_coeffs
        .into_iter()
        .map(|c| secret_poly(&ring, c))
        .collect();
    let witness = BTreeMap::from([("w".to_string(), w)]);
    let extraction = kyber1024_d64_extraction();
    let context = b"ctgrind/kyber";
    phase("kyber: prove (extractable)");
    let proof = compiled
        .prove_extractable_bytes_with_seed([7; 32], &extraction, &witness, context, secret_seed(9))
        .unwrap();
    phase("kyber: verify (extractable)");
    compiled
        .verify_extractable_bytes([7; 32], &extraction, &proof, context)
        .unwrap();
    phase("kyber: prove (plain)");
    let plain = compiled
        .prove_bytes_with_seed([7; 32], &witness, context, secret_seed(10))
        .unwrap();
    phase("kyber: verify (plain)");
    compiled.verify_bytes([7; 32], &plain, context).unwrap();
}

/// The relation of `tests/placement.rs` over $`\mathbb Z_{1313}`$, degree 128, with the norms
/// that the witness mapping writes in digits: `s` with $`5\le\|s\|^2\le64`$ (the bits of
/// $`\|s\|^2-5`$) and `y` with $`\|y\|_\infty\le2`$ exactly (the bits of every coefficient),
/// beside `a` ($`\|a\|^2\le640`$) and a binary `x`. Two constraints: $`g\,s_0+h\,x+i\,y+j\,a_0+c=0`$
/// modulo 1313 and $`\mathrm{ct}(3s_1y+k\,x+c')=0`$ modulo 13, whose committed carry the mapping
/// checks by divisibility. The parameters come from the test port of the parameter tool
/// (`common::params`), on public data, before anything is marked.
fn forms() {
    const Q: u64 = 1099511627917;
    let ring = Ring::new(1313, 128).unwrap();
    let r13 = Ring::new(13, 128).unwrap();
    let mut rng = SplitMix64(0x2567_0b03);
    let mut w: Vec<Vec<i128>> = Vec::new();
    for _ in 0..7 {
        let mut c = vec![0i128; 128];
        for _ in 0..16 {
            c[rng.below(128) as usize] = rng.below(3) as i128 - 1;
        }
        w.push(c);
    }
    w.push(rng.binary(128));
    let mut y: Vec<i128> = (0..128).map(|_| rng.below(5) as i128 - 2).collect();
    (y[0], y[1]) = (2, -2);
    w.push(y);
    let norm: i128 = w[5..7].iter().flatten().map(|v| v * v).sum();
    assert!(
        (5..=64).contains(&norm),
        "the norm of s, {norm}, is outside the range"
    );
    let mut st = Statement::new(ring.clone());
    st.var("a", 5, Norm::L2Squared(640)).unwrap();
    st.var("s", 2, Norm::L2SquaredRange { min: 5, max: 64 })
        .unwrap();
    st.var("x", 1, Norm::Binary).unwrap();
    st.var("y", 1, Norm::LinfExact(2)).unwrap();
    let mut sparse = |r: &Arc<Ring>| {
        let mut c = vec![0i128; 128];
        for _ in 0..4 {
            c[rng.below(128) as usize] = rng.below(13) as i128 - 6;
        }
        poly(r, c)
    };
    let v = |r: &Arc<Ring>, name: &str, i: usize| st.variable_in(r, name, i).unwrap();
    let over = |r: &Arc<Ring>| {
        PolyVec::new(r.clone(), w.iter().map(|c| poly(r, c.clone())).collect()).unwrap()
    };
    let linear = [("s", 0), ("x", 0), ("y", 0), ("a", 0)]
        .into_iter()
        .map(|(name, i)| v(&ring, name, i).scale(&sparse(&ring)).unwrap())
        .reduce(|x, y| x.add(&y).unwrap())
        .unwrap();
    let value = linear.evaluate(&over(&ring)).unwrap();
    let first = linear.add(&st.constant(value.neg()).unwrap()).unwrap();
    let clause = v(&r13, "s", 1)
        .product_affine(&v(&r13, "y", 0))
        .unwrap()
        .scale(&Poly::constant(r13.clone(), 3))
        .unwrap()
        .add(&v(&r13, "x", 0).scale(&sparse(&r13)).unwrap())
        .unwrap();
    let value = clause
        .evaluate(&over(&r13))
        .unwrap()
        .coefficient_i128(0)
        .unwrap();
    let second = clause
        .add(&st.constant_in(Poly::constant(r13, -value)).unwrap())
        .unwrap();
    st.eq_mod_p(first).unwrap();
    st.const_coeff_zero(second).unwrap();
    let req = st.requirements(64, U256::from_u64(Q)).unwrap();
    let threshold = lifting_threshold(&req, 1313, range_width(&req, 64));
    let params = fit_upward(
        &req,
        "ctgrind-forms-test-only",
        64,
        (threshold as u64 + 1).max(Q),
    )
    .1;
    let compiled = st.compile(params).unwrap();
    let names = [("a", 0..5), ("s", 5..7), ("x", 7..8), ("y", 8..9)];
    let witness: BTreeMap<String, Vec<Poly>> = names
        .into_iter()
        .map(|(name, range)| {
            let polys = w[range]
                .iter()
                .map(|c| secret_poly(&ring, c.clone()))
                .collect();
            (name.to_string(), polys)
        })
        .collect();
    phase("forms: prove (plain)");
    let proof = compiled
        .prove_bytes_with_seed([3; 32], &witness, b"ctgrind/forms", secret_seed(46))
        .unwrap();
    phase("forms: verify");
    compiled
        .verify_bytes([3; 32], &proof, b"ctgrind/forms")
        .unwrap();
}
