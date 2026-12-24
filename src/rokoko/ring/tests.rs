use super::*;

/// SplitMix64, a deterministic generator for tests.
pub(crate) struct TestRng(pub(crate) u64);

impl TestRng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub(crate) fn residue(&mut self) -> u64 {
        self.next() % Q
    }
    pub(crate) fn poly(&mut self) -> Vec<u64> {
        (0..D).map(|_| self.residue()).collect()
    }
}

fn brv6_slow(x: usize) -> usize {
    (0..6).fold(0, |r, i| r | (((x >> i) & 1) << (5 - i)))
}

fn mul_slow(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % Q as u128) as u64
}

fn pow_slow(a: u64, e: u64) -> u64 {
    let mut r = 1u64;
    for _ in 0..e {
        r = mul_slow(r, a);
    }
    r
}

/// The negacyclic product by schoolbook.
fn schoolbook(f: &[u64], g: &[u64]) -> Vec<u64> {
    let mut out = vec![0i128; D];
    for i in 0..D {
        for j in 0..D {
            let p = (f[i] as i128 * g[j] as i128) % Q as i128;
            if i + j < D {
                out[i + j] += p;
            } else {
                out[i + j - D] -= p;
            }
        }
    }
    out.iter().map(|x| x.rem_euclid(Q as i128) as u64).collect()
}

#[test]
fn modulus_and_root() {
    assert!(crate::math::int::is_prime(Q));
    assert_eq!((Q - 1).trailing_zeros(), 7);
    assert_eq!(pow_slow(ZETA, 64), Q - 1);
    assert_eq!(pow(ZETA, 128), 1);
    // ζ is a non-residue, so no 256-th root exists and every ψ_i is a non-residue.
    assert_eq!(pow(ZETA, (Q - 1) / 2), Q - 1);
}

#[test]
fn tables_match_definitions() {
    let t = &TABLES;
    for k in 0..64 {
        assert_eq!(t.zetas[k], pow(ZETA, brv6_slow(k) as u64));
        assert_eq!(mul(t.zetas[k], t.zetas_inv[k]), 1);
        assert_eq!(t.zetas_shoup[k], shoup(t.zetas[k]));
        assert_eq!(t.psi[k], pow(ZETA, 2 * brv6_slow(k) as u64 + 1));
        // ψ_{63-k} = ψ_k^{-1}
        assert_eq!(mul(t.psi[k], t.psi[63 - k]), 1);
        assert_eq!(pow(t.psi[k], 64), Q - 1);
        // 3 μ_k^2 = ψ_k, and the pairing that makes σ a pure reversal: ψ_k μ_{63-k} = μ_k.
        assert_eq!(mul(3, mul(t.mu[k], t.mu[k])), t.psi[k]);
        assert_eq!(mul(t.psi[k], t.mu[63 - k]), t.mu[k]);
        assert_eq!(t.mu_shoup[k], shoup(t.mu[k]));
        assert_eq!(mul(mul(t.mu_inv64[k], t.mu[k]), 64), 1);
    }
    for &m in &t.mu[..32] {
        assert!(m <= Q / 2);
    }
    assert_eq!(mul(t.inv64, 64), 1);
}

#[test]
fn reductions() {
    let mut rng = TestRng(1);
    let edge = [
        0u64,
        1,
        Q - 1,
        Q,
        Q + 1,
        2 * Q - 1,
        2 * Q,
        u64::MAX,
        (1 << 50) - 1,
        1 << 50,
    ];
    for &x in &edge {
        assert_eq!(reduce64(x), x % Q);
    }
    for _ in 0..10_000 {
        let x = rng.next();
        assert_eq!(reduce64(x), x % Q);
        let w = (rng.next() as u128) << 64 | rng.next() as u128;
        assert_eq!(reduce128(w), (w % Q as u128) as u64);
        let w = w >> 14;
        assert_eq!(reduce_wide(w), (w % Q as u128) as u64);
        let (a, b) = (rng.residue(), rng.residue());
        assert_eq!(mul(a, b), mul_slow(a, b));
        assert_eq!(
            mul_shoup(x, b, shoup(b)),
            ((x as u128 * b as u128) % Q as u128) as u64
        );
        assert_eq!(add(a, b), ((a as u128 + b as u128) % Q as u128) as u64);
        assert_eq!(
            sub(a, b),
            ((a as u128 + Q as u128 - b as u128) % Q as u128) as u64
        );
        assert_eq!(add(a, neg(a)), 0);
        assert_eq!(lift(center(a)), a);
    }
    for w in [
        0u128,
        u128::MAX,
        (Q as u128) * (Q as u128),
        (1u128 << 114) - 1,
    ] {
        assert_eq!(reduce128(w), (w % Q as u128) as u64);
    }
    assert_eq!(
        reduce_wide((1u128 << 114) - 1),
        (((1u128 << 114) - 1) % Q as u128) as u64
    );
    assert_eq!(mul(Q - 1, Q - 1), 1);
    assert_eq!(inv(2), Q.div_ceil(2));
}

#[test]
fn slots_are_scaled_evaluations_at_the_slot_roots() {
    let mut rng = TestRng(2);
    let f = rng.poly();
    let mut a = [0u64; D];
    to_slots(&f, &mut a);
    for i in 0..SLOTS {
        let psi = TABLES.psi[i];
        let (mut e, mut o, mut p) = (0u64, 0u64, 1u64);
        for k in 0..SLOTS {
            e = add(e, mul(f[2 * k], p));
            o = add(o, mul(f[2 * k + 1], p));
            p = mul(p, psi);
        }
        assert_eq!((a[i], a[SLOTS + i]), (e, mul(o, TABLES.mu[i])), "slot {i}");
    }
    let mut back = [0u64; D];
    from_slots(&a, &mut back);
    assert_eq!(&back[..], &f[..]);
}

#[test]
fn products_match_schoolbook() {
    let mut rng = TestRng(3);
    for _ in 0..20 {
        let (f, g) = (rng.poly(), rng.poly());
        let mut h = [0u64; D];
        mul_coeffs(&f, &g, &mut h);
        assert_eq!(&h[..], &schoolbook(&f, &g)[..]);
        let (mut a, mut b, mut acc) = ([0u64; D], [0u64; D], [0u64; D]);
        to_slots(&f, &mut a);
        to_slots(&g, &mut b);
        let start = rng.poly();
        let mut s = [0u64; D];
        to_slots(&start, &mut s);
        acc.copy_from_slice(&s);
        mul_acc_slots(&a, &b, &mut acc);
        let mut prod = [0u64; D];
        mul_slots(&a, &b, &mut prod);
        add_assign(&mut prod, &s);
        assert_eq!(acc, prod);
    }
}

#[test]
fn conjugation_and_constant_term() {
    let mut rng = TestRng(4);
    for _ in 0..20 {
        let f = rng.poly();
        let mut fc = [0u64; D];
        conj_coeffs(&f, &mut fc);
        let (mut a, mut ac, mut want) = ([0u64; D], [0u64; D], [0u64; D]);
        to_slots(&f, &mut a);
        conj_slots(&a, &mut ac);
        to_slots(&fc, &mut want);
        assert_eq!(ac, want);
        assert_eq!(ct_slots(&a), f[0]);
        // ct(f σ(f)) is the squared norm of the centred coefficients, modulo q.
        let small: Vec<u64> = (0..D)
            .map(|_| lift((rng.next() % 2001) as i64 - 1000))
            .collect();
        let (mut s, mut sc, mut p) = ([0u64; D], [0u64; D], [0u64; D]);
        to_slots(&small, &mut s);
        conj_slots(&s, &mut sc);
        mul_slots(&s, &sc, &mut p);
        let norm: i64 = small.iter().map(|&x| center(x) * center(x)).sum();
        assert_eq!(ct_slots(&p), norm as u64);
    }
}

#[test]
fn conjugation_fixes_the_diagonal_field() {
    // Every slot equal: σ reverses the slots, so it fixes the element.
    let mut rng = TestRng(5);
    let (f0, f1) = (rng.residue(), rng.residue());
    let mut a = [0u64; D];
    a[..SLOTS].fill(f0);
    a[SLOTS..].fill(f1);
    let mut c = [0u64; D];
    conj_slots(&a, &mut c);
    assert_eq!(a, c);
    // And its coefficients are fixed by X -> X^{-1}.
    let mut coeffs = [0u64; D];
    from_slots(&a, &mut coeffs);
    let mut cc = [0u64; D];
    conj_coeffs(&coeffs, &mut cc);
    assert_eq!(coeffs, cc);
}

#[test]
fn edge_values_in_products_and_transforms() {
    let edges = [0u64, 1, 2, Q - 1, Q - 2, Q / 2, Q / 2 + 1];
    for &x in &edges {
        for &y in &edges {
            let f = vec![x; D];
            let g = vec![y; D];
            let mut h = [0u64; D];
            mul_coeffs(&f, &g, &mut h);
            assert_eq!(&h[..], &schoolbook(&f, &g)[..], "x={x} y={y}");
            let (mut a, mut b) = ([0u64; D], [0u64; D]);
            to_slots(&f, &mut a);
            from_slots(&a, &mut b);
            assert_eq!(&b[..], &f[..]);
            // Slot products against the formula with remainders.
            let (av, bv): (Vec<u64>, Vec<u64>) =
                ((0..D).map(|i| edges[i % 7]).collect(), vec![y; D]);
            let mut p = [0u64; D];
            mul_slots(&av, &bv, &mut p);
            for j in 0..SLOTS {
                let (a0, a1, b0, b1) = (
                    av[j] as u128,
                    av[SLOTS + j] as u128,
                    bv[j] as u128,
                    bv[SLOTS + j] as u128,
                );
                let q = Q as u128;
                assert_eq!(p[j] as u128, (a0 * b0 + 3 * (a1 * b1 % q)) % q);
                assert_eq!(p[SLOTS + j] as u128, (a0 * b1 + a1 * b0) % q);
            }
        }
    }
}
