//! Arithmetic in $`\mathcal R_q=\mathbb Z_q[X]/(X^{128}+1)`$ for the prime
//! $`q=2^{50}-2687`$ of RoKoko, and in the field $`\mathbb F=\mathbb Z_q[Y]/(Y^2-3)`$ of
//! $`q^2`$ elements.
//!
//! As $`q-1`$ has 2-adic valuation 7, $`\mathbb Z_q`$ holds primitive 128-th roots of unity but
//! no 256-th ones, and $`X^{128}+1`$ splits into the 64 irreducible quadratics $`X^2-\psi_j`$
//! with $`\psi_j=\zeta^{2\,\mathrm{brv}_6(j)+1}`$, for the primitive 128-th root
//! $`\zeta=3^{(q-1)/128}`$ and the 6-bit reversal $`\mathrm{brv}_6`$. Each $`\psi_j`$ is a
//! non-residue, as is 3, so $`\psi_j/3`$ has square roots $`\pm\mu_j`$, and
//! $`X\mapsto\mu_jY`$ is an isomorphism from $`\mathbb Z_q[X]/(X^2-\psi_j)`$ onto
//! $`\mathbb F`$. Together they give the ring isomorphism
//! $`\mathcal R_q\to\mathbb F^{64}`$ in which every product is slot by slot.
//!
//! A ring element is 128 words in $`[0,q)`$: either its coefficients in natural order, or its
//! *slots* $`[h_{0,0},\dots,h_{0,63},h_{1,0},\dots,h_{1,63}]`$, slot $`j`$ being
//! $`h_{0,j}+h_{1,j}Y`$. Writing $`f=f_e(X^2)+Xf_o(X^2)`$, the residue modulo $`X^2-\psi_j`$ is
//! $`f_e(\psi_j)+f_o(\psi_j)X`$, so the slots are two negacyclic transforms of length 64, of the
//! even and of the odd coefficients, the odd one scaled by $`\mu_j`$.
//!
//! The roots are chosen in pairs: $`\mu_j`$ is the smaller square root of $`\psi_j/3`$ for
//! $`j<32`$ and $`\mu_{63-j}=\mu_j\psi_j^{-1}`$. As $`\psi_{63-j}=\psi_j^{-1}`$ and
//! $`X^{-1}=\psi_jX`$ modulo $`X^2-\psi_{63-j}`$, the conjugation $`\sigma:X\mapsto X^{-1}`$
//! then maps slot $`j`$ to slot $`63-j`$ unchanged: it reverses the slots, and it fixes the
//! diagonal copy of $`\mathbb F`$ (every slot equal), where the sumcheck draws its challenges.
//!
//! Every table is computed at compile time, and the tests check them against their
//! definitions.

/// The modulus $`q=2^{50}-2687`$, a prime.
pub(crate) const Q: u64 = (1 << 50) - 2687;
/// The degree of $`X^{128}+1`$.
pub(crate) const D: usize = 128;
/// The number of slots.
pub(crate) const SLOTS: usize = 64;

const MASK50: u64 = (1 << 50) - 1;
/// $`2^{50}\bmod q`$.
const FOLD: u64 = 2687;

/// $`ab\bmod q`$ by a remainder, for the tables only.
const fn mul_const(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % Q as u128) as u64
}

const fn pow_const(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1;
    while e != 0 {
        if e & 1 != 0 {
            r = mul_const(r, a);
        }
        a = mul_const(a, a);
        e >>= 1;
    }
    r
}

/// A square root of a residue $`a`$ by Tonelli and Shanks with the non-residue 3, the smaller
/// of the two.
const fn sqrt_const(a: u64) -> u64 {
    let s = (Q - 1).trailing_zeros();
    let m = (Q - 1) >> s;
    let mut c = pow_const(3, m);
    let mut x = pow_const(a, m.div_ceil(2));
    let mut t = pow_const(a, m);
    let mut r = s;
    while t != 1 {
        let mut i = 0;
        let mut tt = t;
        while tt != 1 {
            tt = mul_const(tt, tt);
            i += 1;
        }
        let b = pow_const(c, 1 << (r - i - 1));
        x = mul_const(x, b);
        c = mul_const(b, b);
        t = mul_const(t, c);
        r = i;
    }
    if x > Q - x { Q - x } else { x }
}

const fn brv6(x: usize) -> usize {
    let mut r = 0;
    let mut i = 0;
    while i < 6 {
        r |= ((x >> i) & 1) << (5 - i);
        i += 1;
    }
    r
}

/// The Shoup constant $`\lfloor w2^{64}/q\rfloor`$ of a multiplier $`w<q`$.
pub(crate) const fn shoup(w: u64) -> u64 {
    (((w as u128) << 64) / Q as u128) as u64
}

/// The primitive 128-th root of unity $`\zeta=3^{(q-1)/128}`$.
pub(crate) const ZETA: u64 = pow_const(3, (Q - 1) / 128);
const _: () = assert!(pow_const(ZETA, 64) == Q - 1);
const _: () = assert!(pow_const(3, (Q - 1) / 2) == Q - 1);

/// The transform's tables.
pub(crate) struct Tables {
    /// $`\zeta^{\mathrm{brv}_6(k)}`$, the twiddle of block $`k`$ (entry 0 unused).
    pub(crate) zetas: [u64; 64],
    pub(crate) zetas_shoup: [u64; 64],
    /// The inverses of `zetas`.
    pub(crate) zetas_inv: [u64; 64],
    pub(crate) zetas_inv_shoup: [u64; 64],
    /// $`\psi_j`$, the root of slot $`j`$.
    pub(crate) psi: [u64; 64],
    /// $`\mu_j`$, the scale of the odd part of slot $`j`$, with $`3\mu_j^2=\psi_j`$.
    pub(crate) mu: [u64; 64],
    pub(crate) mu_shoup: [u64; 64],
    /// $`\mu_j^{-1}64^{-1}`$: the inverse scale with the factor of the inverse transform.
    pub(crate) mu_inv64: [u64; 64],
    pub(crate) mu_inv64_shoup: [u64; 64],
    /// $`64^{-1}\bmod q`$ and its Shoup constant.
    pub(crate) inv64: u64,
    pub(crate) inv64_shoup: u64,
}

const fn tables() -> Tables {
    let mut t = Tables {
        zetas: [0; 64],
        zetas_shoup: [0; 64],
        zetas_inv: [0; 64],
        zetas_inv_shoup: [0; 64],
        psi: [0; 64],
        mu: [0; 64],
        mu_shoup: [0; 64],
        mu_inv64: [0; 64],
        mu_inv64_shoup: [0; 64],
        inv64: 0,
        inv64_shoup: 0,
    };
    t.inv64 = pow_const(64, Q - 2);
    t.inv64_shoup = shoup(t.inv64);
    let inv3 = pow_const(3, Q - 2);
    let mut k = 0;
    while k < 64 {
        let z = pow_const(ZETA, brv6(k) as u64);
        t.zetas[k] = z;
        t.zetas_shoup[k] = shoup(z);
        let zi = pow_const(z, Q - 2);
        t.zetas_inv[k] = zi;
        t.zetas_inv_shoup[k] = shoup(zi);
        t.psi[k] = pow_const(ZETA, 2 * brv6(k) as u64 + 1);
        k += 1;
    }
    let mut j = 0;
    while j < 32 {
        let m = sqrt_const(mul_const(t.psi[j], inv3));
        t.mu[j] = m;
        t.mu[63 - j] = mul_const(m, pow_const(t.psi[j], Q - 2));
        j += 1;
    }
    let mut j = 0;
    while j < 64 {
        t.mu_shoup[j] = shoup(t.mu[j]);
        let mi = mul_const(pow_const(t.mu[j], Q - 2), t.inv64);
        t.mu_inv64[j] = mi;
        t.mu_inv64_shoup[j] = shoup(mi);
        j += 1;
    }
    t
}

/// The tables, computed at compile time.
pub(crate) static TABLES: Tables = tables();

/// $`(a+b)\bmod q`$ for $`a,b<q`$.
#[inline(always)]
pub(crate) fn add(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= Q { s - Q } else { s }
}

/// $`(a-b)\bmod q`$ for $`a,b<q`$.
#[inline(always)]
pub(crate) fn sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + Q - b }
}

/// $`-a\bmod q`$ for $`a<q`$.
#[inline(always)]
pub(crate) fn neg(a: u64) -> u64 {
    if a == 0 { 0 } else { Q - a }
}

/// $`x\bmod q`$ for any $`x<2^{64}`$.
#[inline(always)]
pub(crate) fn reduce64(x: u64) -> u64 {
    // x = h 2^50 + l with h < 2^14, and 2^50 = 2687 (mod q): h 2687 + l < 2^50 + 2^26 < 2q.
    let r = (x & MASK50) + (x >> 50) * FOLD;
    if r >= Q { r - Q } else { r }
}

/// $`x\bmod q`$ for any $`x<2^{114}`$, such as a product of two words below $`2^{57}`$ or a sum
/// of up to $`2^{14}`$ products of words below $`q`$.
#[inline(always)]
pub(crate) fn reduce_wide(x: u128) -> u64 {
    // x = h 2^50 + l with h < 2^64: t = h 2687 + l < 2^76.
    let h = (x >> 50) as u64;
    let t = (x as u64 & MASK50) as u128 + h as u128 * FOLD as u128;
    // t = h' 2^50 + l' with h' < 2^26: r = h' 2687 + l' < 2^50 + 2^38 fits u64.
    let r = (t as u64 & MASK50) + ((t >> 50) as u64) * FOLD;
    reduce64(r)
}

/// $`x\bmod q`$ for any $`x<2^{128}`$.
#[inline(always)]
pub(crate) fn reduce128(x: u128) -> u64 {
    let h = x >> 50; // < 2^78
    let t = (x & MASK50 as u128) + h * FOLD as u128; // < 2^50 + 2^89.4
    reduce_wide(t)
}

/// $`x\bmod q`$ for $`x<2^{113}`$ with $`\lfloor x/2^{50}\rfloor\cdot2687<2^{64}-2^{50}`$, in
/// particular any $`x<2^{102}`$ such as $`a_0b_0+3a_1b_1`$ for residues: two folds in words.
#[inline(always)]
pub(crate) fn reduce_product(x: u128) -> u64 {
    let h = (x >> 50) as u64;
    let t = (x as u64 & MASK50) + h * FOLD;
    let r = (t & MASK50) + (t >> 50) * FOLD;
    if r >= Q { r - Q } else { r }
}

/// $`ab\bmod q`$ for residues $`a,b<q`$.
#[inline(always)]
pub(crate) fn mul(a: u64, b: u64) -> u64 {
    reduce_product(a as u128 * b as u128)
}

/// $`xw\bmod q`$ in $`[0,q)`$ for any $`x<2^{64}`$, given $`w<q`$ and `ws` $`=`$
/// [`shoup`]`(w)`. The estimate $`k=\lfloor x\,ws/2^{64}\rfloor`$ leaves $`xw-kq\in[0,2q)`$.
#[inline(always)]
pub(crate) fn mul_shoup(x: u64, w: u64, ws: u64) -> u64 {
    let k = ((x as u128 * ws as u128) >> 64) as u64;
    let r = x.wrapping_mul(w).wrapping_sub(k.wrapping_mul(Q));
    if r >= Q { r - Q } else { r }
}

/// $`a^e\bmod q`$.
pub(crate) fn pow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1;
    while e != 0 {
        if e & 1 != 0 {
            r = mul(r, a);
        }
        a = mul(a, a);
        e >>= 1;
    }
    r
}

/// $`a^{-1}\bmod q`$ for $`a\ne0`$ (zero maps to zero).
pub(crate) fn inv(a: u64) -> u64 {
    pow(a, Q - 2)
}

/// The centred representative of $`a\in[0,q)`$ in $`(-q/2,q/2)`$.
#[inline(always)]
pub(crate) fn center(a: u64) -> i64 {
    if a > Q / 2 {
        a as i64 - Q as i64
    } else {
        a as i64
    }
}

/// The residue of $`x\in(-q,q)`$.
#[inline(always)]
pub(crate) fn lift(x: i64) -> u64 {
    if x < 0 {
        (x + Q as i64) as u64
    } else {
        x as u64
    }
}

/// The residue of any `i64`.
#[inline(always)]
pub(crate) fn lift_any(x: i64) -> u64 {
    x.rem_euclid(Q as i64) as u64
}

/// [`mul_shoup`] without its final subtraction: a value in $`[0,2q)`$.
#[inline(always)]
fn mul_shoup_lazy(x: u64, w: u64, ws: u64) -> u64 {
    let k = ((x as u128 * ws as u128) >> 64) as u64;
    x.wrapping_mul(w).wrapping_sub(k.wrapping_mul(Q))
}

/// The negacyclic transform of length 64 in place: `a[j]` becomes $`a(\psi_j)`$. Harvey's
/// butterflies keep every value below $`4q`$ (the inputs below $`q`$, the products of
/// [`mul_shoup_lazy`] below $`2q`$, the value it is added to reduced below $`2q`$ first), and the
/// outputs are reduced at the end.
pub(crate) fn ntt64(a: &mut [u64]) {
    debug_assert_eq!(a.len(), 64);
    let t = &TABLES;
    let (q2, q4) = (2 * Q, 4 * Q);
    let mut len = 32;
    while len >= 1 {
        let blocks = 32 / len;
        for b in 0..blocks {
            let k = blocks + b;
            let (w, ws) = (t.zetas[k], t.zetas_shoup[k]);
            let start = 2 * len * b;
            for j in start..start + len {
                let mut u = a[j];
                if u >= q2 {
                    u -= q2;
                }
                let v = mul_shoup_lazy(a[j + len], w, ws);
                a[j + len] = u + q2 - v;
                a[j] = u + v;
            }
        }
        len >>= 1;
    }
    for x in a.iter_mut() {
        let mut v = *x;
        if v >= q2 {
            v -= q2;
        }
        if v >= Q {
            v -= Q;
        }
        debug_assert!(*x < q4);
        *x = v;
    }
}

/// The inverse of [`ntt64`] in place, without the factor $`64^{-1}`$.
pub(crate) fn intt64_unscaled(a: &mut [u64]) {
    debug_assert_eq!(a.len(), 64);
    let t = &TABLES;
    let q2 = 2 * Q;
    // Values stay below 2q: sums are reduced below 2q, differences are lifted by 2q and
    // multiplied lazily (any input below 2^64 gives a product below 2q).
    let mut len = 1;
    while len <= 32 {
        let blocks = 32 / len;
        for b in 0..blocks {
            let k = blocks + b;
            let (w, ws) = (t.zetas_inv[k], t.zetas_inv_shoup[k]);
            let start = 2 * len * b;
            for j in start..start + len {
                let (x, y) = (a[j], a[j + len]);
                let mut s = x + y;
                if s >= q2 {
                    s -= q2;
                }
                a[j] = s;
                a[j + len] = mul_shoup_lazy(x + q2 - y, w, ws);
            }
        }
        len <<= 1;
    }
    for x in a.iter_mut() {
        if *x >= Q {
            *x -= Q;
        }
    }
}

/// The transforms by the IFMA kernels of the SIMD module, with the twiddles and scales of
/// [`TABLES`] and their Shoup constants in base $`2^{52}`$.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod fast {
    use super::{Q, TABLES};
    use crate::simd::RokokoSlotTables;
    use std::sync::OnceLock;

    /// The tables where the IFMA kernels run.
    pub(super) fn get() -> Option<&'static RokokoSlotTables> {
        if !crate::simd::ifma() {
            return None;
        }
        static F: OnceLock<RokokoSlotTables> = OnceLock::new();
        Some(F.get_or_init(|| {
            let s52 = |w: u64| ((u128::from(w) << 52) / u128::from(Q)) as u64;
            let t = &TABLES;
            RokokoSlotTables {
                zetas: t.zetas,
                zetas_s: t.zetas.map(s52),
                zinv: t.zetas_inv,
                zinv_s: t.zetas_inv.map(s52),
                mu: t.mu,
                mu_s: t.mu.map(s52),
                mu_back: t.mu_inv64,
                mu_back_s: t.mu_inv64.map(s52),
                inv64: t.inv64,
                inv64_s: s52(t.inv64),
            }
        }))
    }
}

/// The tables of the IFMA slot kernels where they run.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) fn slot_tables() -> Option<&'static crate::simd::RokokoSlotTables> {
    fast::get()
}

/// The slots of the coefficients `f` (natural order) into `out`.
pub(crate) fn to_slots(f: &[u64], out: &mut [u64]) {
    debug_assert!(f.len() == D && out.len() == D);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if let Some(t) = fast::get()
        && crate::simd::rokoko_to_slots(t, f, out)
    {
        return;
    }
    for i in 0..SLOTS {
        out[i] = f[2 * i];
        out[SLOTS + i] = f[2 * i + 1];
    }
    let (e, o) = out.split_at_mut(SLOTS);
    ntt64(e);
    ntt64(o);
    let t = &TABLES;
    for (j, x) in o.iter_mut().enumerate() {
        *x = mul_shoup(*x, t.mu[j], t.mu_shoup[j]);
    }
}

/// The coefficients (natural order) of the slots `a` into `out`.
pub(crate) fn from_slots(a: &[u64], out: &mut [u64]) {
    debug_assert!(a.len() == D && out.len() == D);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if let Some(t) = fast::get()
        && crate::simd::rokoko_from_slots(t, a, out)
    {
        return;
    }
    let t = &TABLES;
    let mut e = [0u64; SLOTS];
    let mut o = [0u64; SLOTS];
    for j in 0..SLOTS {
        e[j] = mul_shoup(a[j], t.inv64, t.inv64_shoup);
        o[j] = mul_shoup(a[SLOTS + j], t.mu_inv64[j], t.mu_inv64_shoup[j]);
    }
    intt64_unscaled(&mut e);
    intt64_unscaled(&mut o);
    for i in 0..SLOTS {
        out[2 * i] = e[i];
        out[2 * i + 1] = o[i];
    }
}

/// The product of two slot vectors into `out`: slot $`j`$ is
/// $`(a_0b_0+3a_1b_1)+(a_0b_1+a_1b_0)Y`$.
pub(crate) fn mul_slots(a: &[u64], b: &[u64], out: &mut [u64]) {
    debug_assert!(a.len() == D && b.len() == D && out.len() == D);
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if crate::simd::rokoko_mul(a, b, out) {
        return;
    }
    for j in 0..SLOTS {
        let (a0, a1, b0, b1) = (a[j], a[SLOTS + j], b[j], b[SLOTS + j]);
        let p11 = a1 as u128 * b1 as u128;
        out[j] = reduce_product(a0 as u128 * b0 as u128 + 3 * p11);
        out[SLOTS + j] = reduce_product(a0 as u128 * b1 as u128 + a1 as u128 * b0 as u128);
    }
}

#[cfg(test)]
/// `acc += a b` for slot vectors.
pub(crate) fn mul_acc_slots(a: &[u64], b: &[u64], acc: &mut [u64]) {
    debug_assert!(a.len() == D && b.len() == D && acc.len() == D);
    for j in 0..SLOTS {
        let (a0, a1, b0, b1) = (a[j], a[SLOTS + j], b[j], b[SLOTS + j]);
        let p11 = a1 as u128 * b1 as u128;
        acc[j] = reduce128(a0 as u128 * b0 as u128 + 3 * p11 + acc[j] as u128);
        acc[SLOTS + j] =
            reduce128(a0 as u128 * b1 as u128 + a1 as u128 * b0 as u128 + acc[SLOTS + j] as u128);
    }
}

/// `acc += a` (either form).
pub(crate) fn add_assign(acc: &mut [u64], a: &[u64]) {
    for (o, x) in acc.iter_mut().zip(a) {
        *o = add(*o, *x);
    }
}

/// `acc -= a` (either form).
pub(crate) fn sub_assign(acc: &mut [u64], a: &[u64]) {
    for (o, x) in acc.iter_mut().zip(a) {
        *o = sub(*o, *x);
    }
}

/// `acc *= s` for a scalar $`s<q`$ (either form).
pub(crate) fn scale_assign(acc: &mut [u64], s: u64) {
    let ss = shoup(s);
    for o in acc.iter_mut() {
        *o = mul_shoup(*o, s, ss);
    }
}

/// The conjugate $`\sigma(f)=f(X^{-1})`$ of a slot vector: the slots reversed.
pub(crate) fn conj_slots(a: &[u64], out: &mut [u64]) {
    debug_assert!(a.len() == D && out.len() == D);
    for j in 0..SLOTS {
        out[j] = a[SLOTS - 1 - j];
        out[SLOTS + j] = a[D - 1 - j];
    }
}

/// The conjugate $`f(X^{-1})=f_0-\sum_{j\ge1}f_jX^{128-j}`$ of coefficients.
pub(crate) fn conj_coeffs(f: &[u64], out: &mut [u64]) {
    debug_assert!(f.len() == D && out.len() == D);
    out[0] = f[0];
    for j in 1..D {
        out[D - j] = neg(f[j]);
    }
}

/// The constant coefficient of a slot vector: $`f_0=\frac1{64}\sum_jh_{0,j}`$, since
/// $`\sum_j\psi_j^k=0`$ for $`0<k<64`$.
pub(crate) fn ct_slots(a: &[u64]) -> u64 {
    let s: u128 = a[..SLOTS].iter().map(|&x| x as u128).sum();
    mul_shoup(reduce_wide(s), TABLES.inv64, TABLES.inv64_shoup)
}

#[cfg(test)]
/// The product of two coefficient vectors, through the slots.
pub(crate) fn mul_coeffs(f: &[u64], g: &[u64], out: &mut [u64]) {
    let mut a = [0u64; D];
    let mut b = [0u64; D];
    to_slots(f, &mut a);
    to_slots(g, &mut b);
    let mut c = [0u64; D];
    mul_slots(&a, &b, &mut c);
    from_slots(&c, out);
}

#[cfg(test)]
pub(crate) mod tests;
