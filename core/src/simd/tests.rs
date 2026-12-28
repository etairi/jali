//! The AVX-512 transforms against the scalar ones: every NTT prime, every degree from 16 to
//! 1024, random residues and the edges 0 and p - 1, forward, inverse and one after the other.
//! On a processor without AVX-512 the test says so and passes, the scalar code being the only
//! code that runs there.
use crate::math::moduli::NTT_PRIMES;
use crate::math::ntt::{NttPlan, pow_mod};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[test]
fn avx512_transforms_equal_the_scalar_ones() {
    if !super::avx512() {
        eprintln!("no AVX-512 here (or JALI_SCALAR set): only the scalar transforms run");
        return;
    }
    let mut rng = Rng(41);
    for (p, root) in NTT_PRIMES {
        for d in [16usize, 32, 64, 128, 256, 512, 1024] {
            let plan = NttPlan::new(p, d, pow_mod(root, (1024 / d) as u64, p)).unwrap();
            for case in 0..5 {
                let a: Vec<u64> = (0..d)
                    .map(|i| match (case, i % 7) {
                        (0, _) => 0,
                        (1, _) => p - 1,
                        (2, 0) => p - 1,
                        (2, 1) => 0,
                        _ => rng.next() % p,
                    })
                    .collect();
                let (mut scalar, mut vector) = (a.clone(), a.clone());
                plan.forward_mont_scalar(&mut scalar);
                assert!(super::forward_mont(&plan.simd_tables(), &mut vector));
                assert_eq!(vector, scalar, "forward p {p} d {d} case {case}");
                let (mut scalar, mut vector) = (a.clone(), a.clone());
                plan.inverse_mont_scalar(&mut scalar);
                assert!(super::inverse_mont(&plan.simd_tables(), &mut vector));
                assert_eq!(vector, scalar, "inverse p {p} d {d} case {case}");
                let mut x = a.clone();
                plan.forward_mont(&mut x);
                plan.inverse_mont(&mut x);
                assert_eq!(x, a, "round trip p {p} d {d} case {case}");
            }
        }
    }
}

/// Jali's kernel wherever the processor has BMI1 and BMI2, also where AVX-512 makes the sponge
/// use the `keccak` crate's permutation, and the sponge's choice, against the `keccak` crate.
#[test]
fn the_bmi_permutation_equals_the_keccak_crate() {
    if !super::bmi() {
        eprintln!("no BMI1 and BMI2 here (or JALI_SCALAR set): the keccak crate permutes");
        return;
    }
    let mut rng = Rng(43);
    let keccak = keccak::Keccak::new();
    for case in 0..2000 {
        let mut a: [u64; 25] = core::array::from_fn(|_| match case {
            0 => 0,
            1 => u64::MAX,
            _ => rng.next(),
        });
        let (mut b, mut c) = (a, a);
        keccak.with_f1600(|f| f(&mut a));
        // SAFETY: the processor has BMI1 and BMI2 (`bmi`), all the kernel needs.
        unsafe { super::keccak_bmi::f1600(&mut b) };
        assert_eq!(a, b, "case {case}");
        if !super::keccak_f1600(&mut c) {
            keccak.with_f1600(|f| f(&mut c));
        }
        assert_eq!(a, c, "case {case}");
    }
}

#[test]
fn elementwise_kernels_equal_the_scalar_formulas() {
    use crate::math::ntt::{add_mod, shoup, shoup_mul, sub_mod};
    if !super::avx512() {
        eprintln!("no AVX-512 here (or JALI_SCALAR set): only the scalar loops run");
        return;
    }
    let mut rng = Rng(44);
    // The NTT primes, LaBRADOR moduli (32, 61.1 bits) and a small one, every length up to 40.
    let mut moduli: Vec<u64> = NTT_PRIMES.iter().map(|(p, _)| *p).collect();
    moduli.extend([4294967197, 2402958527344632421, 65557]);
    for &p in &moduli {
        for len in 0..=40usize {
            let mut value = |i: usize| match i % 9 {
                0 => 0,
                1 => p - 1,
                _ => rng.next() % p,
            };
            let a: Vec<u64> = (0..len).map(&mut value).collect();
            let b: Vec<u64> = (0..len).map(|i| value(i + 4)).collect();
            let w = rng.next() % p;
            let ws = shoup(w, p);
            let check = |kernel: &dyn Fn(&mut [u64]) -> bool,
                         scalar: &dyn Fn(u64, u64) -> u64,
                         what: &str| {
                let mut x = a.clone();
                assert!(kernel(&mut x), "{what} ran");
                let expect: Vec<u64> = a.iter().zip(&b).map(|(x, y)| scalar(*x, *y)).collect();
                assert_eq!(x, expect, "{what} p {p} len {len}");
            };
            check(
                &|x| super::add_mod(x, &b, p),
                &|x, y| add_mod(x, y, p),
                "add_mod",
            );
            check(
                &|x| super::sub_mod(x, &b, p),
                &|x, y| sub_mod(x, y, p),
                "sub_mod",
            );
            check(
                &|x| super::add_scaled(x, &b, w, ws, p),
                &|x, y| add_mod(x, shoup_mul(y, w, ws, p), p),
                "add_scaled",
            );
            check(
                &|x| super::sub_scaled(x, &b, w, ws, p),
                &|x, y| sub_mod(x, shoup_mul(y, w, ws, p), p),
                "sub_scaled",
            );
            check(
                &|x| super::scale(x, w, ws, p),
                &|x, _| shoup_mul(x, w, ws, p),
                "scale",
            );
        }
    }
    // The Montgomery accumulation for each NTT prime, and the centred residues of each
    // LaBRADOR modulus below it.
    for (p, root) in NTT_PRIMES {
        let plan = NttPlan::new(p, 64, pow_mod(root, 16, p)).unwrap();
        for len in 0..=40usize {
            let a: Vec<u64> = (0..len)
                .map(|i| if i == 0 { p - 1 } else { rng.next() % p })
                .collect();
            let b: Vec<u64> = (0..len)
                .map(|i| if i == 1 { p - 1 } else { rng.next() % p })
                .collect();
            let acc: Vec<u64> = (0..len).map(|_| rng.next() % p).collect();
            let mut x = acc.clone();
            assert!(super::mont_mac(&mut x, &a, &b, p, plan.neg_inv()));
            let expect: Vec<u64> = (0..len)
                .map(|i| add_mod(acc[i], plan.mont_mul(a[i], b[i]), p))
                .collect();
            assert_eq!(x, expect, "mont_mac p {p} len {len}");
            for q in [4294967197u64, 2402958527344632421, 65557] {
                let v: Vec<u64> = (0..len)
                    .map(|i| match i % 5 {
                        0 => 0,
                        1 => q - 1,
                        2 => q / 2,
                        3 => q / 2 + 1,
                        _ => rng.next() % q,
                    })
                    .collect();
                let mut out = vec![0; len];
                assert!(super::centred(&v, q, p, &mut out));
                let expect: Vec<u64> = v
                    .iter()
                    .map(|&x| if x > q / 2 { p - (q - x) } else { x })
                    .collect();
                assert_eq!(out, expect, "centred q {q} p {p} len {len}");
            }
        }
    }
}

#[test]
fn rns_kernels_equal_the_scalar_formulas() {
    use crate::math::ntt::{add_mod, shoup, shoup_mul, sub_mod};
    if !super::avx512() {
        eprintln!("no AVX-512 here (or JALI_SCALAR set): only the scalar loops run");
        return;
    }
    let mut rng = Rng(45);
    let wide = |rng: &mut Rng| (u128::from(rng.next()) << 64) | u128::from(rng.next());
    for (p, _) in NTT_PRIMES {
        let c = ((1u128 << 64) % u128::from(p)) as u64;
        // Moduli on both sides of 2^64 and up to 2^126, and one-word ones below 2^63.
        for q in [
            (1u128 << 63) + 25,
            (1u128 << 64) + 13,
            800_602_353_498_606_932_557,
            (1u128 << 126) - 137,
        ] {
            let k = super::ResidueConstants {
                p,
                c,
                c_shoup: shoup(c, p),
                one_shoup: shoup(1, p),
                q_mod_p: (q % u128::from(p)) as u64,
            };
            let half = q >> 1;
            for len in [0usize, 1, 7, 8, 9, 16, 64, 67] {
                let values: Vec<u128> = (0..len)
                    .map(|i| match i % 7 {
                        0 => 0,
                        1 => q - 1,
                        2 => half,
                        3 => half + 1,
                        // the high word of half, the low word around it
                        4 => (half & !u128::from(u64::MAX)) | u128::from(rng.next()),
                        _ => wide(&mut rng) % q,
                    })
                    .collect();
                let mut out = vec![0; len];
                assert!(super::centred_wide(&values, half, &k, &mut out));
                let expect: Vec<u64> = values
                    .iter()
                    .map(|&v| {
                        let r = add_mod(
                            shoup_mul((v >> 64) as u64, c, k.c_shoup, p),
                            shoup_mul(v as u64, 1, k.one_shoup, p),
                            p,
                        );
                        if v > half {
                            sub_mod(r, k.q_mod_p, p)
                        } else {
                            r
                        }
                    })
                    .collect();
                assert_eq!(out, expect, "centred_wide p {p} q {q} len {len}");
            }
        }
        for q in [3u64, 65557, 1099511627917, (1 << 62) + 135, (1 << 63) - 25] {
            let (half, qp) = (q / 2, q % p);
            for len in [0usize, 5, 8, 13, 64] {
                let values: Vec<u64> = (0..len)
                    .map(|i| match i % 5 {
                        0 => 0,
                        1 => q - 1,
                        2 => half,
                        3 => half + 1,
                        _ => rng.next() % q,
                    })
                    .collect();
                let mut out = vec![0; len];
                assert!(super::centred_word(&values, half, p, qp, &mut out));
                let expect: Vec<u64> = values
                    .iter()
                    .map(|&v| {
                        let r = v % p;
                        if v > half { sub_mod(r, qp, p) } else { r }
                    })
                    .collect();
                assert_eq!(out, expect, "centred_word p {p} q {q} len {len}");
            }
        }
        // Sums of up to 15 products of residues on sums below p, as the lazy sums bound them.
        for len in [0usize, 3, 8, 11, 64] {
            let mut sums: Vec<u128> = (0..len).map(|_| u128::from(rng.next() % p)).collect();
            let mut expect = sums.clone();
            for _ in 0..15 {
                let x: Vec<u64> = (0..len)
                    .map(|i| if i == 0 { p - 1 } else { rng.next() % p })
                    .collect();
                let y: Vec<u64> = (0..len)
                    .map(|i| if i == 0 { p - 1 } else { rng.next() % p })
                    .collect();
                assert!(super::lazy_mac(&mut sums, &x, &y));
                for ((e, a), b) in expect.iter_mut().zip(&x).zip(&y) {
                    *e += u128::from(*a) * u128::from(*b);
                }
            }
            assert_eq!(sums, expect, "lazy_mac p {p} len {len}");
        }
    }
}

/// The AVX-512 byte kernel of LaBRADOR's projection against the portable update, for
/// coefficients up to ±127 in chunks of the flush length, with columns of every entry (all +1,
/// all −1, cancelling bits) and random ones.
#[test]
fn byte_projection_equals_the_portable_update() {
    if !super::avx512bw() {
        eprintln!("no AVX-512BW here (or JALI_SCALAR set): only the portable loops run");
        return;
    }
    let mut rng = Rng(46);
    for max in [1i8, 2, 63, 127] {
        let flush = 127 / max as usize;
        for len in [0usize, 1, 3, flush] {
            let mut columns: Vec<[u8; 64]> = vec![[0x55; 64], [0xaa; 64], [0xff; 64]];
            columns.extend((3..len.max(3)).map(|_| core::array::from_fn(|_| rng.next() as u8)));
            columns.truncate(len);
            let values: Vec<i8> = (0..len)
                .map(|i| {
                    let m = if i % 3 == 0 {
                        max
                    } else {
                        1 + (rng.next() % max as u64) as i8
                    };
                    if rng.next().is_multiple_of(2) { m } else { -m }
                })
                .collect();
            let mut got = [[0i8; 64]; 4];
            assert!(super::project_bytes(&mut got, &columns, &values));
            let mut expect = [[0i8; 64]; 4];
            for (column, s) in columns.iter().zip(&values) {
                for (e, lane) in expect.iter_mut().enumerate() {
                    for (a, b) in lane.iter_mut().zip(column) {
                        let entry = i8::from((b >> (2 * e)) & 1 == 1)
                            - i8::from((b >> (2 * e + 1)) & 1 == 1);
                        *a += entry * s;
                    }
                }
            }
            assert_eq!(got, expect, "max {max} len {len}");
        }
    }
}

/// The AVX-512 word kernel of LaBRADOR's projection equals the portable update in 16-bit lanes,
/// for coefficients up to ±2047 and ±32767 in batches of up to the flush length, with columns
/// of every entry (all +1, all −1, cancelling bits) and random ones, on lanes that start from
/// nonzero values.
#[test]
fn word_projection_equals_the_portable_update() {
    if !super::avx512bw() {
        eprintln!("no AVX-512BW here (or JALI_SCALAR set): only the portable loops run");
        return;
    }
    let mut rng = Rng(47);
    for max in [1i16, 2, 63, 495, 2047, 32767] {
        let flush = (32767 / max as usize).min(64);
        for len in [0usize, 1, 3, flush] {
            let mut columns: Vec<[u8; 64]> = vec![[0x55; 64], [0xaa; 64], [0xff; 64]];
            columns.extend((3..len.max(3)).map(|_| core::array::from_fn(|_| rng.next() as u8)));
            columns.truncate(len);
            let values: Vec<i16> = (0..len)
                .map(|i| {
                    let m = if i % 3 == 0 {
                        max
                    } else {
                        1 + (rng.next() % max as u64) as i16
                    };
                    if rng.next().is_multiple_of(2) { m } else { -m }
                })
                .collect();
            let start: [[i16; 64]; 4] =
                core::array::from_fn(|e| core::array::from_fn(|g| (e * 64 + g) as i16 - 128));
            let mut got = start;
            assert!(super::project_words(&mut got, &columns, &values));
            let mut expect = start;
            for (column, s) in columns.iter().zip(&values) {
                for (e, lane) in expect.iter_mut().enumerate() {
                    for (a, b) in lane.iter_mut().zip(column) {
                        let entry = i16::from((b >> (2 * e)) & 1 == 1)
                            - i16::from((b >> (2 * e + 1)) & 1 == 1);
                        *a = a.wrapping_add(entry.wrapping_mul(*s));
                    }
                }
            }
            assert_eq!(got, expect, "max {max} len {len}");
        }
    }
}

/// The primes of `IFMA_PRIMES` are prime, below 2^51, congruent to 1 modulo 2048, with roots of
/// order exactly 2048, and the IFMA transforms and products equal the scalar code of the same
/// arithmetic at every degree from 16 to 256, on residues at 0 and p − 1 and random ones, and
/// a transform followed by its inverse returns its input.
#[test]
fn ifma_transforms_equal_the_scalar_ones() {
    use super::ifma::{forward_scalar, inverse_scalar, mac_scalar};
    use crate::math::ntt::{NttPlan, pow_mod};
    for (p, root) in super::IFMA_PRIMES {
        assert!(
            crate::math::int::is_prime(p) && p < 1 << 51 && p % 2048 == 1,
            "prime {p}"
        );
        assert_eq!(pow_mod(root, 2048, p), 1);
        assert_eq!(pow_mod(root, 1024, p), p - 1);
    }
    if !super::ifma() {
        eprintln!("no AVX-512 IFMA here (or JALI_SCALAR set): only the scalar code runs");
        return;
    }
    let mut rng = Rng(52);
    for (p, root) in super::IFMA_PRIMES {
        for d in [16usize, 32, 64, 128, 256] {
            let plan = NttPlan::new(p, d, pow_mod(root, (1024 / d) as u64, p)).unwrap();
            let t = super::IfmaPlan::new(plan);
            for case in 0..4 {
                let x: Vec<u64> = (0..d)
                    .map(|i| match (case, i % 3) {
                        (0, _) => 0,
                        (1, _) => p - 1,
                        (2, 0) => p - 1,
                        _ => rng.next() % p,
                    })
                    .collect();
                let mut got = x.clone();
                let mut expect = x.clone();
                super::ifma_forward(&t, &mut got);
                forward_scalar(&t, &mut expect);
                assert_eq!(got, expect, "forward p {p} d {d} case {case}");
                let mut back = got.clone();
                super::ifma_inverse(&t, &mut back);
                assert_eq!(back, x, "inverse of forward p {p} d {d} case {case}");
                let mut expect_back = got.clone();
                inverse_scalar(&t, &mut expect_back);
                assert_eq!(expect_back, x, "scalar inverse p {p} d {d} case {case}");
                let y: Vec<u64> = (0..d).map(|_| rng.next() % p).collect();
                let mut acc: Vec<u64> = (0..d).map(|_| rng.next() % p).collect();
                let mut acc_expect = acc.clone();
                super::ifma_mac(&t, &mut acc, &got, &y);
                mac_scalar(&t, &mut acc_expect, &got, &y);
                assert_eq!(acc, acc_expect, "mac p {p} d {d} case {case}");
            }
        }
    }
}

/// The residues of centred values modulo the IFMA primes equal the scalar formula on every length,
/// also those that leave fewer than eight values to the scalar tail, at edge and random values.
#[test]
fn ifma_centred_equals_the_scalar_formula() {
    if !super::ifma() {
        eprintln!("no AVX-512 IFMA here (or JALI_SCALAR set): only the scalar code runs");
        return;
    }
    let mut rng = Rng(53);
    for (p, root) in super::IFMA_PRIMES {
        let plan = NttPlan::new(p, 64, pow_mod(root, 1024 / 64, p)).unwrap();
        let t = super::IfmaPlan::new(plan);
        for q in [2 * p + 1, 4 * p + 3, (1 << 62) + 135, (1 << 63) - 25] {
            let (half, q_mod_p) = (q / 2, q % p);
            for len in [0usize, 1, 7, 8, 9, 13, 64, 67] {
                let values: Vec<u64> = (0..len)
                    .map(|i| match i % 5 {
                        0 => 0,
                        1 => q - 1,
                        2 => half,
                        3 => half + 1,
                        _ => rng.next() % q,
                    })
                    .collect();
                let mut out = vec![0; len];
                super::ifma_centred(&t, &values, half, q_mod_p, &mut out);
                let expect: Vec<u64> = values
                    .iter()
                    .map(|&v| {
                        let r = v % p;
                        if v > half {
                            crate::math::ntt::sub_mod(r, q_mod_p, p)
                        } else {
                            r
                        }
                    })
                    .collect();
                assert_eq!(out, expect, "ifma_centred p {p} q {q} len {len}");
            }
        }
    }
}
