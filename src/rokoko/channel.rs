//! The prover's messages and the verifier's challenges: each message is encoded into whole bytes,
//! appended to the proof and absorbed into the transcript as those bytes, and each challenge is
//! squeezed from the transcript after the messages before it.
//!
//! Encodings (`docs/rokoko.md`):
//! - *uniform* ring elements: their 128 slot words, 50 bits each, canonical below $`q`$;
//! - *field triples*: six residues of 50 bits;
//! - *short* ring elements: a 6-bit width $`W`$, then every centred coefficient in the
//!   fixed-width signed code of $`W`$ bits ([`BitWriter::signed`]);
//! - *Gaussian* ring vectors: a 7-bit parameter $`s`$, then every centred coefficient in the
//!   Gaussian code with $`s`$ ([`BitWriter::gaussian`]), the parameter the prover found shortest.
//!
//! Zero bits pad each message to a byte, and a reader refuses nonzero padding, values that are
//! not canonical and encodings that run past the proof.
use super::{
    field::F2,
    gadgets::R,
    ring::{D, Q, center, from_slots, lift, to_slots},
};
use crate::{
    Error,
    codec::{BitReader, BitWriter},
    math::U256,
    transcript::Transcript,
};

/// The bits of a residue.
const WORD_BITS: u32 = 50;
/// The widest short code.
const MAX_SHORT: u32 = 51;
/// The longest unary part of a Gaussian code.
const MAX_UNARY: usize = 256;
/// The largest Gaussian parameter.
const MAX_LOG_SIGMA: u32 = 50;

fn pad(w: &mut BitWriter) {
    let r = w.bit_len() % 8;
    if r != 0 {
        w.zeros((8 - r) as u64);
    }
}

fn coeffs(r: &R) -> [i64; D] {
    let mut c = [0u64; D];
    from_slots(r, &mut c);
    let mut out = [0i64; D];
    for (o, &x) in out.iter_mut().zip(&c) {
        *o = center(x);
    }
    out
}

fn from_coeffs(c: &[i64; D]) -> Result<R, Error> {
    let half = (Q / 2) as i64;
    let mut u = [0u64; D];
    for (o, &x) in u.iter_mut().zip(c) {
        if x.abs() > half {
            return Err(Error::Encoding);
        }
        *o = lift(x);
    }
    let mut out = [0u64; D];
    to_slots(&u, &mut out);
    Ok(out)
}

/// The bits of the Gaussian code of `c` with parameter `s`.
fn gaussian_len(c: i64, s: u32) -> u64 {
    let scale = 1i64 << (s + 1);
    let r = c.rem_euclid(scale);
    let low = if r >= scale / 2 { r - scale } else { r };
    let quotient = (c - low) / scale;
    let n = if quotient > 0 {
        2 * quotient.unsigned_abs() - 1
    } else {
        2 * quotient.unsigned_abs()
    };
    n + 1 + u64::from(s) + 1
}

/// The prover's side: the proof bytes and the transcript.
pub(crate) struct Writer {
    pub(crate) t: Transcript,
    pub(crate) out: Vec<u8>,
}

impl Writer {
    pub(crate) fn new(t: Transcript) -> Self {
        Self { t, out: Vec::new() }
    }

    fn emit(&mut self, w: BitWriter) -> Result<(), Error> {
        let mut w = w;
        pad(&mut w);
        let bytes = w.into_bytes()?;
        self.t.absorb(&bytes);
        self.out.extend_from_slice(&bytes);
        Ok(())
    }

    /// Ring elements as their slot words.
    pub(crate) fn uniform(&mut self, rs: &[R]) -> Result<(), Error> {
        let mut w = BitWriter::new();
        for r in rs {
            for &x in r {
                w.unsigned(u128::from(x), WORD_BITS)?;
            }
        }
        self.emit(w)
    }

    /// Three field elements.
    pub(crate) fn field3(&mut self, f: &[F2; 3]) -> Result<(), Error> {
        self.fields(f)
    }

    /// Field elements, two words each.
    pub(crate) fn fields(&mut self, f: &[F2]) -> Result<(), Error> {
        let mut w = BitWriter::new();
        for x in f {
            w.unsigned(u128::from(x.c0), WORD_BITS)?;
            w.unsigned(u128::from(x.c1), WORD_BITS)?;
        }
        self.emit(w)
    }

    /// Ring elements as centred coefficients of one width.
    pub(crate) fn short(&mut self, rs: &[R]) -> Result<(), Error> {
        let cs: Vec<[i64; D]> = rs.iter().map(coeffs).collect();
        let max = cs
            .iter()
            .flatten()
            .map(|c| c.unsigned_abs())
            .max()
            .unwrap_or(0);
        let width = (64 - max.leading_zeros() + 1).max(2);
        if width > MAX_SHORT {
            return Err(Error::Encoding);
        }
        let mut w = BitWriter::new();
        w.unsigned(u128::from(width), 6)?;
        for c in cs.iter().flatten() {
            w.signed(i128::from(*c), width)?;
        }
        self.emit(w)
    }

    /// Ring elements as centred coefficients in the Gaussian code with the shortest parameter.
    pub(crate) fn gaussian(&mut self, rs: &[R]) -> Result<(), Error> {
        let cs: Vec<[i64; D]> = rs.iter().map(coeffs).collect();
        let best = (0..=MAX_LOG_SIGMA)
            .map(|s| {
                (
                    cs.iter()
                        .flatten()
                        .map(|&c| gaussian_len(c, s))
                        .sum::<u64>(),
                    s,
                )
            })
            .min()
            .map(|(_, s)| s)
            .unwrap_or(0);
        let mut w = BitWriter::new();
        w.unsigned(u128::from(best), 7)?;
        for c in cs.iter().flatten() {
            w.gaussian(i128::from(*c), best, MAX_UNARY)?;
        }
        self.emit(w)
    }

    pub(crate) fn seed(&mut self) -> [u8; 32] {
        let mut s = [0u8; 32];
        self.t.squeeze(&mut s);
        s
    }

    pub(crate) fn field(&mut self) -> Result<F2, Error> {
        field(&mut self.t)
    }

    pub(crate) fn zq(&mut self, n: usize) -> Result<Vec<u64>, Error> {
        zq(&mut self.t, n)
    }
}

fn zq(t: &mut Transcript, n: usize) -> Result<Vec<u64>, Error> {
    Ok(t.uints(&U256::from_u64(Q), n)?
        .iter()
        .map(|u| crate::math::int::to_u64(u).expect("below q"))
        .collect())
}

fn field(t: &mut Transcript) -> Result<F2, Error> {
    let v = zq(t, 2)?;
    Ok(F2::new(v[0], v[1]))
}

/// A bit reader with a 64-bit window, least significant bit first, as [`BitWriter`] writes.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    /// The 64 bits from the position on, zeros past the end.
    #[inline]
    fn window(&self) -> u64 {
        let byte = self.pos / 8;
        let le: [u8; 8] = match self.bytes.get(byte..byte + 8) {
            Some(w) => w.try_into().expect("8 bytes"),
            None => {
                let mut le = [0u8; 8];
                let end = (byte + 8).min(self.bytes.len());
                if byte < end {
                    le[..end - byte].copy_from_slice(&self.bytes[byte..end]);
                }
                le
            }
        };
        u64::from_le_bytes(le) >> (self.pos % 8)
    }

    /// The next `bits` bits (at most 56), refusing a field past the input.
    fn take(&mut self, bits: u32) -> Result<u64, Error> {
        debug_assert!(bits <= 56);
        if (self.pos + bits as usize).div_ceil(8) > self.bytes.len() {
            return Err(Error::Encoding);
        }
        let v = self.window() & ((1u64 << bits) - 1);
        self.pos += bits as usize;
        Ok(v)
    }

    /// The number of one bits before the next zero bit, which it consumes, at most
    /// [`MAX_UNARY`].
    fn ones(&mut self) -> Result<usize, Error> {
        let mut n = 0usize;
        loop {
            let w = self.window();
            let run = (!w).trailing_zeros() as usize;
            // The window holds at least 57 valid bits unless the input ends.
            let avail = (self.bytes.len() * 8).saturating_sub(self.pos).min(57);
            if run < avail {
                n += run;
                self.pos += run + 1;
                return if n > MAX_UNARY {
                    Err(Error::Encoding)
                } else {
                    Ok(n)
                };
            }
            if avail == 0 {
                return Err(Error::Encoding);
            }
            n += avail;
            self.pos += avail;
            if n > MAX_UNARY {
                return Err(Error::Encoding);
            }
        }
    }
}

/// The verifier's side: the proof bytes read so far and the transcript.
pub(crate) struct Reader<'a> {
    pub(crate) t: Transcript,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(t: Transcript, bytes: &'a [u8]) -> Self {
        Self { t, bytes, pos: 0 }
    }

    /// Run `f` on a reader at the current byte, check the zero padding, absorb the message's
    /// bytes and move past them.
    fn read<T>(
        &mut self,
        f: impl FnOnce(&mut BitReader<'a>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let rest = &self.bytes[self.pos..];
        let mut r = BitReader::new(rest);
        let v = f(&mut r)?;
        let bits = r.position();
        let used = bits.div_ceil(8);
        let pad_bits = (used * 8 - bits) as u32;
        if pad_bits > 0 && r.unsigned(pad_bits)? != 0 {
            return Err(Error::Encoding);
        }
        self.t.absorb(&rest[..used]);
        self.pos += used;
        Ok(v)
    }

    pub(crate) fn uniform(&mut self, count: usize) -> Result<Vec<R>, Error> {
        self.read(|r| {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let mut e = [0u64; D];
                for x in e.iter_mut() {
                    *x = r.uniform(u128::from(Q))? as u64;
                }
                out.push(e);
            }
            Ok(out)
        })
    }

    pub(crate) fn field3(&mut self) -> Result<[F2; 3], Error> {
        let f = self.fields(3)?;
        Ok([f[0], f[1], f[2]])
    }

    /// `count` field elements.
    pub(crate) fn fields(&mut self, count: usize) -> Result<Vec<F2>, Error> {
        self.read(|r| {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let c0 = r.uniform(u128::from(Q))? as u64;
                let c1 = r.uniform(u128::from(Q))? as u64;
                out.push(F2::new(c0, c1));
            }
            Ok(out)
        })
    }

    pub(crate) fn short(&mut self, count: usize) -> Result<Vec<R>, Error> {
        self.read(|r| {
            let width = r.unsigned(6)? as u32;
            if !(2..=MAX_SHORT).contains(&width) {
                return Err(Error::Encoding);
            }
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let mut c = [0i64; D];
                for x in c.iter_mut() {
                    *x = r.signed(width)? as i64;
                }
                out.push(from_coeffs(&c)?);
            }
            Ok(out)
        })
    }

    /// Ring elements in the Gaussian code, with their centred coefficients: the codes of
    /// [`BitWriter::gaussian`], read a 64-bit window at a time.
    pub(crate) fn gaussian(&mut self, count: usize) -> Result<(Vec<R>, Vec<[i64; D]>), Error> {
        let rest = &self.bytes[self.pos..];
        let mut cur = Cursor {
            bytes: rest,
            pos: 0,
        };
        let s = cur.take(7)? as u32;
        if s > MAX_LOG_SIGMA {
            return Err(Error::Encoding);
        }
        let scale = 1i64 << (s + 1);
        let mut out = Vec::with_capacity(count);
        let mut coeffs = Vec::with_capacity(count);
        let low_mask = (1u64 << (s + 1)) - 1;
        for _ in 0..count {
            let mut c = [0i64; D];
            for x in c.iter_mut() {
                // Where 16 bytes remain, both parts come from two reads of 8 bytes: a window
                // holds at least 57 bits, more than a unary part shorter than 57 or a low part
                // of at most 51 bits needs. Elsewhere, and for longer unary parts, the checked
                // reads.
                let byte = cur.pos / 8;
                let fast = rest.get(byte..byte + 16).and_then(|w16| {
                    let w =
                        u64::from_le_bytes(w16[..8].try_into().expect("8 bytes")) >> (cur.pos % 8);
                    let n = (!w).trailing_zeros() as usize;
                    (n < 57).then(|| {
                        let p = cur.pos + n + 1;
                        let b = p / 8 - byte;
                        let w2 = u64::from_le_bytes(w16[b..b + 8].try_into().expect("8 bytes"))
                            >> (p % 8);
                        cur.pos = p + s as usize + 1;
                        (n, (w2 & low_mask) as i64)
                    })
                });
                let (n, r) = match fast {
                    Some(nr) => nr,
                    None => (cur.ones()?, cur.take(s + 1)? as i64),
                };
                let high = if n % 2 == 0 {
                    -((n / 2) as i64)
                } else {
                    (n / 2) as i64 + 1
                };
                let low = if r >= scale / 2 { r - scale } else { r };
                *x = high
                    .checked_mul(scale)
                    .and_then(|v| v.checked_add(low))
                    .ok_or(Error::Encoding)?;
            }
            out.push(from_coeffs(&c)?);
            coeffs.push(c);
        }
        let bits = cur.pos;
        let used = bits.div_ceil(8);
        let pad = (used * 8 - bits) as u32;
        if pad > 0 && cur.take(pad)? != 0 {
            return Err(Error::Encoding);
        }
        self.t.absorb(&rest[..used]);
        self.pos += used;
        Ok((out, coeffs))
    }

    pub(crate) fn seed(&mut self) -> [u8; 32] {
        let mut s = [0u8; 32];
        self.t.squeeze(&mut s);
        s
    }

    pub(crate) fn field(&mut self) -> Result<F2, Error> {
        field(&mut self.t)
    }

    pub(crate) fn zq(&mut self, n: usize) -> Result<Vec<u64>, Error> {
        zq(&mut self.t, n)
    }

    /// Whether every byte has been read.
    pub(crate) fn done(&self) -> bool {
        self.pos == self.bytes.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::ring::tests::TestRng;
    use super::*;
    use crate::transcript::Protocol;

    #[test]
    fn gaussian_codes_round_trip_at_every_size() {
        let mut rng = TestRng(71);
        // Mostly small coefficients with a few far out, so that some unary parts are longer than
        // the 57 bits of a window, and the largest magnitudes the code takes.
        for &(count, m, wide) in &[
            (1usize, 0u64, 0u32),
            (2, 1, 5),
            (5, 40, 9),
            (9, 3000, 13),
            (4, 1 << 20, 4),
            (3, 1 << 40, 2),
        ] {
            let elems: Vec<R> = (0..count)
                .map(|_| {
                    let c: Vec<u64> = (0..D)
                        .map(|i| {
                            let x = if wide > 0 && i % 31 == 0 {
                                m << wide
                            } else {
                                m
                            };
                            let x = x.min(Q / 2);
                            lift((rng.next() % (2 * x + 1)) as i64 - x as i64)
                        })
                        .collect();
                    let mut s = [0u64; D];
                    to_slots(&c, &mut s);
                    s
                })
                .collect();
            let mut w = Writer::new(Transcript::new(Protocol::Rokoko, b"g").unwrap());
            w.gaussian(&elems).unwrap();
            let mut r = Reader::new(Transcript::new(Protocol::Rokoko, b"g").unwrap(), &w.out);
            let (got, coeffs) = r.gaussian(count).unwrap();
            assert_eq!(got, elems, "count {count} m {m}");
            assert_eq!(coeffs, elems.iter().map(super::coeffs).collect::<Vec<_>>());
            assert!(r.done());
            // Cut short, the same message is refused.
            let mut r = Reader::new(
                Transcript::new(Protocol::Rokoko, b"g").unwrap(),
                &w.out[..w.out.len() - 1],
            );
            assert!(r.gaussian(count).is_err());
        }
    }

    #[test]
    fn messages_round_trip_and_bind_the_transcript() {
        let mut rng = TestRng(70);
        let uniform: Vec<R> = (0..2)
            .map(|_| core::array::from_fn(|_| rng.residue()))
            .collect();
        let small = |rng: &mut TestRng, m: u64| -> R {
            let c: Vec<u64> = (0..D)
                .map(|_| lift((rng.next() % (2 * m + 1)) as i64 - m as i64))
                .collect();
            let mut s = [0u64; D];
            to_slots(&c, &mut s);
            s
        };
        let short: Vec<R> = (0..3).map(|_| small(&mut rng, 1000)).collect();
        let gauss: Vec<R> = (0..3).map(|_| small(&mut rng, 3000)).collect();
        let f3 = [F2::new(1, 2), F2::new(Q - 1, 0), F2::new(5, Q - 7)];
        let mut w = Writer::new(Transcript::new(Protocol::Rokoko, b"ctx").unwrap());
        w.uniform(&uniform).unwrap();
        let a = w.field().unwrap();
        w.short(&short).unwrap();
        w.field3(&f3).unwrap();
        w.gaussian(&gauss).unwrap();
        let s = w.seed();
        let mut r = Reader::new(Transcript::new(Protocol::Rokoko, b"ctx").unwrap(), &w.out);
        assert_eq!(r.uniform(2).unwrap(), uniform);
        assert_eq!(r.field().unwrap(), a);
        assert_eq!(r.short(3).unwrap(), short);
        assert_eq!(r.field3().unwrap(), f3);
        assert_eq!(r.gaussian(3).unwrap().0, gauss);
        assert_eq!(r.seed(), s);
        assert!(r.done());
        // A changed message changes the challenges after it.
        let mut bad = w.out.clone();
        bad[0] ^= 1;
        let mut r = Reader::new(Transcript::new(Protocol::Rokoko, b"ctx").unwrap(), &bad);
        r.uniform(2).unwrap();
        assert_ne!(r.field().unwrap(), a);
    }
}
