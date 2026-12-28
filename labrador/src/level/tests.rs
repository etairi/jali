//! The projection's fast paths against the code they replaced: `project` (8, 16 and 32-bit
//! lanes) against `project_wide` (i128 throughout) for small, path-boundary, flush-boundary
//! and large coefficients, and the
//! interleaved tables of `projection_blocks` against one table per k, each from one reader of
//! the whole stream, also over several blocks and waves of blocks.
use super::*;
use crate::wipe::Secret;
use crate::{
    params::{self, Layout, Shape},
    test_rng::TestRng,
};

fn witness(
    rng: &mut TestRng,
    q: u64,
    vectors: usize,
    len: usize,
    bound: u64,
) -> Vec<Secret<Vec<u64>>> {
    (0..vectors)
        .map(|_| {
            Secret::new(
                (0..len)
                    .map(|i| {
                        // a zero in every fifth position, the bound itself in every seventh
                        let m = if i % 7 == 0 {
                            bound
                        } else {
                            rng.below(bound + 1)
                        };
                        let v = if i % 5 == 0 { 0 } else { m };
                        if rng.below(2) == 0 { v } else { (q - v) % q }
                    })
                    .collect(),
            )
        })
        .collect()
}

#[test]
fn lane_projections_equal_wide_ones() {
    let mut rng = TestRng::new(81);
    // 2^32 - 99: centred values reach 2^31 - 50, so a lane flushes after every step there.
    for q in [65557u64, 4294967197, 281474976710597] {
        let ring = Rq::new(q, 64).unwrap();
        // 8-bit lanes up to 63 (flushed every second step there), 16-bit lanes up to 2047
        // (every 16 steps there), 32-bit lanes from 2048 on.
        for bound in [
            1u64,
            2,
            63,
            64,
            126,
            127,
            128,
            495,
            2047,
            2048,
            1 << 15,
            (q - 1) / 2,
        ] {
            // Within one block, then over several blocks, a partial last one and two waves.
            for len in [64 * 5, 64 * 1400 + 3] {
                let w = witness(&mut rng, q, 3, len, bound);
                // 32 random bytes, not one byte repeated: a seed [b; 32] can be one that a
                // stream-reuse test watches (src/tbox/stream_reuse_tests.rs), which then
                // records this test's streams as its own when the two run at the same time
                let seed: [u8; 32] = core::array::from_fn(|_| rng.below(256) as u8);
                assert_eq!(
                    project(&ring, &seed, 2, &w).unwrap(),
                    project_wide(&ring, &seed, 2, &w).unwrap(),
                    "q {q} bound {bound} len {len}"
                );
            }
        }
    }
}

/// `projection_blocks` with one table per k and one reader of the whole stream, as before the
/// tables were interleaved and the stream read in blocks.
fn projection_polys_reference(
    ring: &Rq,
    seed: &[u8; 32],
    level: u32,
    omega: &[Vec<u64>],
    shape: &Shape,
) -> Vec<Vec<Vec<u64>>> {
    let d = ring.degree();
    // Exact integer sums of canonical entries, reduced once at the end, for every modulus.
    let q = i128::from(ring.modulus());
    let tables: Vec<Vec<i128>> = omega
        .iter()
        .map(|w| {
            let mut table = vec![0i128; 64 * 256];
            for group in 0..64 {
                for byte in 0..256usize {
                    let mut s = 0i128;
                    for e in 0..4 {
                        let v =
                            ((byte >> (2 * e)) & 1) as i128 - ((byte >> (2 * e + 1)) & 1) as i128;
                        s += v * i128::from(w[4 * group + e]);
                    }
                    table[group * 256 + byte] = s;
                }
            }
            table
        })
        .collect();
    let mut projection = Projection::new(seed, level);
    let mut out = Vec::new();
    let mut tmp = vec![0u64; d];
    let mut column = [0u8; 64];
    for _ in 0..shape.r {
        for _ in 0..shape.n {
            let mut polys = vec![vec![0u64; d]; omega.len()];
            for c in 0..d {
                projection.column_bytes(&mut column).unwrap();
                for (poly, table) in polys.iter_mut().zip(&tables) {
                    let s: i128 = column
                        .iter()
                        .enumerate()
                        .map(|(g, b)| table[g * 256 + usize::from(*b)])
                        .sum();
                    poly[c] = s.rem_euclid(q) as u64;
                }
            }
            for poly in &mut polys {
                ring.sigma_minus_one(poly, &mut tmp);
                poly.copy_from_slice(&tmp);
            }
            out.push(polys);
        }
    }
    out
}

/// Moduli on both sides of the switch of the column sums to two words at $`2^{58}`$, and the
/// largest below $`2^{62}`$ (prime, 5 mod 8).
const LARGE: [u64; 4] = [
    93266870910952069,
    288230376151711717,
    288230376151711813,
    4611686018427387733,
];

#[test]
fn interleaved_tables_give_the_same_polynomials() {
    let mut rng = TestRng::new(82);
    for q in [65557u64, 4294967197, 281474976710597]
        .into_iter()
        .chain(LARGE)
    {
        let ring = Rq::new(q, 64).unwrap();
        for lambda in 1..=params::lambda(q) {
            let omega: Vec<Vec<u64>> = (0..lambda)
                .map(|_| (0..256).map(|_| rng.below(q)).collect())
                .collect();
            // One block, a partial last block, and more blocks than a wave.
            let shapes: &[(usize, usize)] = if q == 4294967197 && lambda == 5 {
                &[(2, 3), (2, 97), (3, 1400)]
            } else {
                &[(2, 3)]
            };
            for &(r, n) in shapes {
                let shape = Shape { r, n, norm_sq: 0 };
                // 32 random bytes, not one byte repeated: a seed [b; 32] can be one that a
                // stream-reuse test watches (src/tbox/stream_reuse_tests.rs), which then
                // records this test's streams as its own when the two run at the same time
                let seed: [u8; 32] = core::array::from_fn(|_| rng.below(256) as u8);
                let mut got: Vec<Vec<Vec<u64>>> = Vec::new();
                projection_blocks(&ring, &seed, 1, &omega, &shape, Ok, |block| {
                    for (index, polys) in block.iter() {
                        assert_eq!(index, got.len());
                        got.push(
                            polys
                                .chunks_exact(ring.degree())
                                .map(|p| p.to_vec())
                                .collect(),
                        );
                    }
                    Ok(())
                })
                .unwrap();
                assert_eq!(
                    got,
                    projection_polys_reference(&ring, &seed, 1, &omega, &shape),
                    "q {q} lambda {lambda} r {r} n {n}"
                );
                // The build's code, where the blocks above ran in code compiled for AVX2.
                let first = BlockSums {
                    ring: &ring,
                    table: &ProjectionTable::new(&ring, &omega),
                    projection: Projection::at(&seed, 1, 0).unwrap(),
                    indices: 0..(r * n).min(5),
                };
                for (index, polys) in first.run().unwrap().iter() {
                    assert_eq!(polys, got[index].concat(), "q {q} lambda {lambda}");
                }
            }
        }
    }
}

/// A layout with `nu` parts of `z0` and `z1` of `n_next` polynomials and `m` polynomials of `v`.
fn final_layout(nu: usize, n_next: usize, m: usize) -> Layout {
    Layout {
        r: 1,
        n: nu * n_next,
        pairs: 1,
        m,
        off_g: 0,
        off_h: 0,
        r_next: 2 * nu + m.div_ceil(n_next),
        n_next,
    }
}

/// A final witness: uniform digits in `[-h, h]` for `z0` and `v`, values of magnitude about
/// `spread` for `z1` (none past the length that `final_length` gives).
fn final_witness(
    ring: &Rq,
    rng: &mut TestRng,
    layout: &Layout,
    nu: usize,
    h: u64,
    spread: u64,
) -> Vec<Secret<Vec<u64>>> {
    let d = ring.degree();
    (0..layout.r_next)
        .map(|i| {
            let len = final_length(layout, nu, i) * d;
            let mut v: Vec<u64> = (0..len)
                .map(|_| {
                    let x = if gaussian_part(nu, i) {
                        // a sum of uniforms, roughly Gaussian
                        (0..4).map(|_| rng.below(spread + 1) as i64).sum::<i64>()
                            - 2 * spread as i64
                    } else {
                        rng.below(2 * h + 1) as i64 - h as i64
                    };
                    ring.lift(x)
                })
                .collect();
            v.resize(layout.n_next * d, 0);
            Secret::new(v)
        })
        .collect()
}

fn round_trip(ring: &Rq, layout: &Layout, nu: usize, witness: &[Secret<Vec<u64>>]) -> usize {
    let bytes = encode_final(ring, layout, nu, witness).unwrap();
    let mut input = &bytes[..];
    let back = decode_final(ring, layout, nu, &mut input).unwrap();
    assert!(input.is_empty());
    assert_eq!(
        back.iter().map(|v| v.to_vec()).collect::<Vec<_>>(),
        witness.iter().map(|v| v.to_vec()).collect::<Vec<_>>()
    );
    bytes.len()
}

#[test]
fn final_witnesses_round_trip() {
    let mut rng = TestRng::new(83);
    for q in [65557u64, 4294967197, 281474976710597] {
        let ring = Rq::new(q, 64).unwrap();
        let half = q / 2;
        for (nu, n_next, m) in [(1, 4, 6), (2, 3, 7), (1, 2, 0), (3, 1, 1)] {
            let layout = final_layout(nu, n_next, m);
            for (h, spread) in [(1, 1), (8, 5), (6, 100), (half, half / 4)] {
                let witness = final_witness(&ring, &mut rng, &layout, nu, h, spread);
                round_trip(&ring, &layout, nu, &witness);
            }
            // Zero vectors, and every vector at the extremes +-(q-1)/2.
            let zero = vec![Secret::new(vec![0u64; n_next * 64]); layout.r_next];
            round_trip(&ring, &layout, nu, &zero);
            let mut extreme = final_witness(&ring, &mut rng, &layout, nu, 1, 1);
            for (i, v) in extreme.iter_mut().enumerate() {
                let len = final_length(&layout, nu, i) * 64;
                for (k, x) in v[..len].iter_mut().enumerate() {
                    *x = if k % 2 == 0 { half } else { q - half };
                }
            }
            round_trip(&ring, &layout, nu, &extreme);
        }
    }
}

#[test]
fn final_witnesses_take_about_their_entropy() {
    // Uniform digits in [-8, 8] and z1 of magnitude about 4: the fixed-width code took 5 and at
    // least 5 bits per coefficient, the radix code takes log2(17) = 4.09 bits.
    let mut rng = TestRng::new(84);
    let ring = Rq::new(4294967197, 64).unwrap();
    let layout = final_layout(1, 64, 64);
    let witness = final_witness(&ring, &mut rng, &layout, 1, 8, 4);
    let bytes = round_trip(&ring, &layout, 1, &witness) as f64;
    let coefficients = (3 * 64 * 64) as f64;
    assert!(
        8.0 * bytes / coefficients < 4.3,
        "{} bits",
        8.0 * bytes / coefficients
    );
}

/// [`encode_final`] with one field of vector `at` changed (none for `None`): `Width` writes the
/// radix header one bit wider, `Max` declares a largest magnitude one above the true one,
/// `Parameter` codes the Gaussian part with the next parameter, `Chunk` writes the first radix
/// chunk as R^k. Returns the bytes and the number of bits before the padding.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tweak {
    Width,
    Max,
    Parameter,
    Chunk,
}

fn encode_tweaked(
    ring: &Rq,
    layout: &Layout,
    nu: usize,
    witness: &[Secret<Vec<u64>>],
    at: usize,
    tweak: Option<Tweak>,
) -> (Vec<u8>, usize) {
    let d = ring.degree();
    let half = u128::from(ring.modulus() / 2);
    let mut writer = BitWriter::new();
    for (i, v) in witness.iter().enumerate() {
        let tweak = if i == at { tweak } else { None };
        let len = final_length(layout, nu, i) * d;
        let values: Vec<i128> = v[..len]
            .iter()
            .map(|x| i128::from(ring.center(*x)))
            .collect();
        if gaussian_part(nu, i) {
            let mut p = gaussian_parameter(&values);
            if tweak == Some(Tweak::Parameter) {
                p += 1;
            }
            writer.unsigned(u128::from(p), 8).unwrap();
            for x in &values {
                writer.gaussian(*x, p, unary_limit(half, p)).unwrap();
            }
        } else {
            let mut h = values.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
            if tweak == Some(Tweak::Max) {
                h += 1;
            }
            let mut w = signed_width(h);
            if tweak == Some(Tweak::Width) {
                w += 1;
            }
            writer.unsigned(u128::from(w), 8).unwrap();
            writer.unsigned(h, w - 1).unwrap();
            if tweak == Some(Tweak::Chunk) {
                // R^k itself, in the bits of the code of [0, R^k), then the rest as usual
                let radix = 2 * h + 1;
                let k = radix_chunk(radix);
                let power = (0..k).fold(1u128, |p, _| p * radix);
                writer
                    .unsigned(power, 128 - (power - 1).leading_zeros())
                    .unwrap();
                write_radix(&mut writer, &values[k..], h).unwrap();
            } else if h > 0 {
                write_radix(&mut writer, &values, h).unwrap();
            }
        }
    }
    let payload = writer.bit_len();
    writer.unsigned(0, ((8 - payload % 8) % 8) as u32).unwrap();
    (writer.into_bytes().unwrap(), payload)
}

#[test]
fn final_witnesses_have_one_encoding() {
    let mut rng = TestRng::new(85);
    let ring = Rq::new(4294967197, 64).unwrap();
    let (nu, layout) = (1, final_layout(1, 4, 6));
    let decode = |bytes: &[u8]| {
        let mut input = bytes;
        decode_final(&ring, &layout, nu, &mut input)
    };
    // A witness whose code does not end on a byte, so that the last byte holds padding.
    let (witness, bytes, payload) = loop {
        let witness = final_witness(&ring, &mut rng, &layout, nu, 8, 5);
        let (bytes, payload) = encode_tweaked(&ring, &layout, nu, &witness, 0, None);
        if payload % 8 != 0 {
            break (witness, bytes, payload);
        }
    };
    assert_eq!(bytes, encode_final(&ring, &layout, nu, &witness).unwrap());
    assert!(decode(&bytes).is_ok());
    for (at, tweak) in [
        (0, Tweak::Width),
        (2, Tweak::Width),
        (0, Tweak::Max),
        (3, Tweak::Max),
        (1, Tweak::Parameter),
        (0, Tweak::Chunk),
        (2, Tweak::Chunk),
    ] {
        let (changed, _) = encode_tweaked(&ring, &layout, nu, &witness, at, Some(tweak));
        assert_eq!(
            decode(&changed).err(),
            Some(Error::Encoding),
            "{at} {tweak:?}"
        );
    }
    // The first padding bit set, and a missing byte.
    let mut changed = bytes.clone();
    *changed.last_mut().unwrap() |= 1 << (payload % 8);
    assert_eq!(decode(&changed).err(), Some(Error::Encoding));
    assert_eq!(
        decode(&bytes[..bytes.len() - 1]).err(),
        Some(Error::Encoding)
    );
}
