//! Specialized 5x52-bit AVX-512IFMA (`X86V4C`) Pasta field arithmetic.
//!
//! Elements are held in five 52-bit limbs (`R_52 = 2^260`), eight elements per
//! 512-bit vector (`S::U64_LANES == 8`). Every Pasta modulus satisfies
//! `p = 2^254 + c` with `c < 2^126`, so in radix `2^52`:
//!
//! - `p[0]` is odd (`p[0] & 0xFFFF_FFFF == 1`),
//! - `p[2] < 2^24`,
//! - `p[3] == 0` (saving 10 IFMA instructions per multiplication/squaring),
//! - `p[4] == 2^46`.
//!
//! All inputs to `u64_madd52lo`/`u64_madd52hi` must have every limb strictly
//! below `2^52` (i.e. values below `2^260`, which covers all values below `63p`).

use zakura_simd::X86V4C;

use crate::field::pasta::PrimeModulus;

use super::{Limbs, double_mod};

/// Radix-2^52 limbs per field element.
pub(super) const LIMBS: usize = 5;
/// Bits per limb.
pub(super) const BITS: u32 = 52;
/// Mask for one 52-bit limb.
pub(super) const MASK: u64 = (1u64 << BITS) - 1;
/// Both Pasta moduli have top limb `2^46`.
pub(super) const TOP_LIMB_SHIFT: u32 = 46;
/// `log2(R_52) = 5 * 52 = 260`.
pub(super) const RADIX_BITS: usize = LIMBS * BITS as usize;
/// Difference between radix-2^52 Montgomery scale `2^260` and scalar `2^256`.
pub(super) const SCALE_SHIFT: u32 = (RADIX_BITS - 256) as u32;
/// Product columns for deferred multiply-accumulate.
pub(super) const COLS: usize = 2 * LIMBS;

/// Converts a little-endian 256-bit integer to radix 2^52.
pub(super) const fn to_radix52(x: &Limbs) -> [u64; LIMBS] {
    [
        x[0] & MASK,
        ((x[0] >> 52) | (x[1] << 12)) & MASK,
        ((x[1] >> 40) | (x[2] << 24)) & MASK,
        ((x[2] >> 28) | (x[3] << 36)) & MASK,
        x[3] >> 16,
    ]
}

/// A Pasta modulus in radix 2^52, verified for the sparse shape assumed by the
/// IFMA kernels.
pub(super) const fn modulus_limbs<M: PrimeModulus>() -> [u64; LIMBS] {
    let l = to_radix52(&M::MODULUS);
    assert!(
        (l[0] & 0xFFFF_FFFF) == 1
            && l[2] < (1u64 << 24)
            && l[3] == 0
            && l[4] == (1u64 << TOP_LIMB_SHIFT)
    );
    l
}

/// `-p^-1 mod 2^52`, used to compute the 52-bit Montgomery quotient in one
/// `u64_madd52lo`.
pub(super) const fn montgomery_inv<M: PrimeModulus>() -> u64 {
    let p0 = modulus_limbs::<M>()[0];
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
        i += 1;
    }
    let mu = inv.wrapping_neg() & MASK;
    assert!(((p0.wrapping_mul(mu).wrapping_add(1)) & MASK) == 0);
    mu
}

/// `R_52^2 / R mod p = 2^264 mod p`, moving scalar Montgomery values `a * 2^256`
/// into the `R_52 = 2^260` domain via one `mul`.
pub(super) const fn entry_factor<M: PrimeModulus>() -> Limbs {
    let mut factor = M::R;
    let mut doublings = 2 * RADIX_BITS - 2 * 256;
    while doublings > 0 {
        factor = double_mod(&factor, &M::MODULUS);
        doublings -= 1;
    }
    factor
}

/// Scalar Montgomery limbs of `16 = 2^SCALE_SHIFT`.
pub(super) const fn montgomery_scale16<M: PrimeModulus>() -> Limbs {
    let mut value = M::R;
    let mut doublings = SCALE_SHIFT;
    while doublings > 0 {
        value = double_mod(&value, &M::MODULUS);
        doublings -= 1;
    }
    value
}

/// `c * p` in radix 2^52 with limbs 0..4 raised to at least `2^53 - 2` by
/// borrowing from the next limb, so it dominates any normalized subtrahend
/// whose limb 4 is at most `c * 2^46 - 2`.
pub(super) const fn dominating_multiple<M: PrimeModulus>(c: u64) -> [u64; LIMBS] {
    let p = modulus_limbs::<M>();
    let mut k = [0u64; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        let received = if i < LIMBS - 1 { 1u64 << (BITS + 1) } else { 0 };
        let lent = if i > 0 { 2 } else { 0 };
        k[i] = c * p[i] + received - lent;
        i += 1;
    }
    k
}

/// Multi-lane field elements in radix 2^52, limb-major across `S::U64_LANES`.
#[derive(Clone, Copy)]
pub(super) struct Field52<S: X86V4C>(pub(super) [S::U64; LIMBS]);

impl<S: X86V4C> Field52<S> {
    /// Broadcasts a single radix-2^52 element to all lanes.
    #[inline(always)]
    pub(super) fn splat(simd: S, limbs: [u64; LIMBS]) -> Self {
        Self([
            simd.u64_splat(limbs[0]),
            simd.u64_splat(limbs[1]),
            simd.u64_splat(limbs[2]),
            simd.u64_splat(limbs[3]),
            simd.u64_splat(limbs[4]),
        ])
    }

    /// Broadcasts a 256-bit integer to all lanes.
    #[inline(always)]
    pub(super) fn splat_limbs(simd: S, x: &Limbs) -> Self {
        Self::splat(simd, to_radix52(x))
    }

    /// Converts word-major 4x64-bit vectors (each lane `< 2^256`) to radix 2^52.
    #[inline(always)]
    pub(super) fn from_words(simd: S, w: [S::U64; 4]) -> Self {
        let m = simd.u64_splat(MASK);
        Self([
            simd.u64_and(w[0], m),
            simd.u64_and(
                simd.u64_or(simd.u64_shr::<52>(w[0]), simd.u64_shl::<12>(w[1])),
                m,
            ),
            simd.u64_and(
                simd.u64_or(simd.u64_shr::<40>(w[1]), simd.u64_shl::<24>(w[2])),
                m,
            ),
            simd.u64_and(
                simd.u64_or(simd.u64_shr::<28>(w[2]), simd.u64_shl::<36>(w[3])),
                m,
            ),
            simd.u64_shr::<16>(w[3]),
        ])
    }

    /// Converts canonical or `< 2^256` normalized radix-2^52 lanes back to
    /// word-major 4x64-bit vectors.
    #[inline(always)]
    pub(super) fn to_words(self, simd: S) -> [S::U64; 4] {
        let l = self.0;
        [
            simd.u64_or(l[0], simd.u64_shl::<52>(l[1])),
            simd.u64_or(simd.u64_shr::<12>(l[1]), simd.u64_shl::<40>(l[2])),
            simd.u64_or(simd.u64_shr::<24>(l[2]), simd.u64_shl::<28>(l[3])),
            simd.u64_or(simd.u64_shr::<36>(l[3]), simd.u64_shl::<16>(l[4])),
        ]
    }

    /// Loads up to `S::U64_LANES` elements (zero-padding any unused lanes).
    #[inline(always)]
    pub(super) fn load_lanes(simd: S, lanes: &[Limbs]) -> Self {
        Self::from_words(simd, super::load_words(simd, lanes))
    }

    /// Stores the first `out.len().min(S::U64_LANES)` lanes as 4x64-bit limbs.
    #[inline(always)]
    pub(super) fn store_lanes(self, simd: S, out: &mut [Limbs]) {
        super::store_words(simd, self.to_words(simd), out);
    }

    /// Propagates carries so limbs 0..4 are strictly below `2^52`.
    #[inline(always)]
    pub(super) fn normalize(simd: S, mut v: [S::U64; LIMBS]) -> Self {
        let mask = simd.u64_splat(MASK);
        let mut i = 0;
        while i < LIMBS - 1 {
            let carry = simd.u64_shr::<BITS>(v[i]);
            v[i] = simd.u64_and(v[i], mask);
            v[i + 1] = simd.u64_add(v[i + 1], carry);
            i += 1;
        }
        Self(v)
    }

    /// `16 * self`, normalized.
    #[inline(always)]
    pub(super) fn shl4(self, simd: S) -> Self {
        let v = self.0;
        Self::normalize(
            simd,
            [
                simd.u64_shl::<SCALE_SHIFT>(v[0]),
                simd.u64_shl::<SCALE_SHIFT>(v[1]),
                simd.u64_shl::<SCALE_SHIFT>(v[2]),
                simd.u64_shl::<SCALE_SHIFT>(v[3]),
                simd.u64_shl::<SCALE_SHIFT>(v[4]),
            ],
        )
    }

    /// Normalized `self + rhs`.
    #[inline(always)]
    pub(super) fn add(self, simd: S, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        Self::normalize(
            simd,
            [
                simd.u64_add(a[0], b[0]),
                simd.u64_add(a[1], b[1]),
                simd.u64_add(a[2], b[2]),
                simd.u64_add(a[3], b[3]),
                simd.u64_add(a[4], b[4]),
            ],
        )
    }

    /// Normalized `self + k - rhs`, where `k` from [`dominating_multiple`]
    /// dominates `rhs`.
    #[inline(always)]
    pub(super) fn sub(self, simd: S, rhs: Self, k: &[u64; LIMBS]) -> Self {
        let a = self.0;
        let b = rhs.0;
        Self::normalize(
            simd,
            [
                simd.u64_sub(simd.u64_add(a[0], simd.u64_splat(k[0])), b[0]),
                simd.u64_sub(simd.u64_add(a[1], simd.u64_splat(k[1])), b[1]),
                simd.u64_sub(simd.u64_add(a[2], simd.u64_splat(k[2])), b[2]),
                simd.u64_sub(simd.u64_add(a[3], simd.u64_splat(k[3])), b[3]),
                simd.u64_sub(simd.u64_add(a[4], simd.u64_splat(k[4])), b[4]),
            ],
        )
    }

    /// Reduces a normalized value below `128p` to canonical `[0, p)`.
    ///
    /// `q = floor(v / 2^254) = v[4] >> 46` satisfies `v - q * p in (-p, p)`,
    /// so at most one `p` is added back. Limbs 0..4 receive `+2^54` (borrowed
    /// as 4 from the next limb) so they stay non-negative for carry shifts.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn canonical<M: PrimeModulus>(self, simd: S) -> Self {
        let p = const { modulus_limbs::<M>() };
        let v = self.0;
        let zero = simd.u64_splat(0);
        let p0 = simd.u64_splat(p[0]);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p4 = simd.u64_splat(p[4]);
        let q = simd.u64_shr::<TOP_LIMB_SHIFT>(v[4]);

        let d0 = simd.u64_madd52lo(zero, q, p0);
        let d1 = simd.u64_madd52lo(simd.u64_madd52hi(zero, q, p0), q, p1);
        let d2 = simd.u64_madd52lo(simd.u64_madd52hi(zero, q, p1), q, p2);
        let d4 = simd.u64_shl::<TOP_LIMB_SHIFT>(q);

        let off0 = simd.u64_splat(1u64 << 54);
        let off_mid = simd.u64_splat((1u64 << 54) - 4);
        let off4 = simd.u64_splat(4);

        let t = [
            simd.u64_sub(simd.u64_add(v[0], off0), d0),
            simd.u64_sub(simd.u64_add(v[1], off_mid), d1),
            simd.u64_sub(simd.u64_add(v[2], off_mid), d2),
            simd.u64_add(v[3], off_mid),
            simd.u64_sub(simd.u64_sub(v[4], off4), d4),
        ];
        let mut t = Self::normalize(simd, t).0;
        let negative = simd.u64_gt_signed(zero, t[4]);
        t[0] = simd.u64_add(t[0], simd.u64_and(negative, p0));
        t[1] = simd.u64_add(t[1], simd.u64_and(negative, p1));
        t[2] = simd.u64_add(t[2], simd.u64_and(negative, p2));
        t[4] = simd.u64_add(t[4], simd.u64_and(negative, p4));
        Self::normalize(simd, t)
    }

    /// Lane-wise CIOS Montgomery product `a * b * 2^-260 mod p` using
    /// AVX-512IFMA `u64_madd52lo`/`u64_madd52hi`.
    ///
    /// Inputs must have every limb strictly below `2^52` (value `< 2^260`).
    /// Output is normalized and strictly below `a * b / 2^260 + p`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn mul<M: PrimeModulus>(self, simd: S, rhs: Self) -> Self {
        let p = const { modulus_limbs::<M>() };
        let mu = simd.u64_splat(const { montgomery_inv::<M>() });
        let zero = simd.u64_splat(0);
        let p0 = simd.u64_splat(p[0]);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p4 = simd.u64_splat(p[4]);
        let a = self.0;
        let b = rhs.0;

        let mut t0 = zero;
        let mut t1 = zero;
        let mut t2 = zero;
        let mut t3 = zero;
        let mut t4 = zero;

        let mut i = 0;
        while i < LIMBS {
            let bi = b[i];
            t0 = simd.u64_madd52lo(t0, a[0], bi);
            t1 = simd.u64_madd52lo(t1, a[1], bi);
            t2 = simd.u64_madd52lo(t2, a[2], bi);
            t3 = simd.u64_madd52lo(t3, a[3], bi);
            t4 = simd.u64_madd52lo(t4, a[4], bi);

            t1 = simd.u64_madd52hi(t1, a[0], bi);
            t2 = simd.u64_madd52hi(t2, a[1], bi);
            t3 = simd.u64_madd52hi(t3, a[2], bi);
            t4 = simd.u64_madd52hi(t4, a[3], bi);
            let mut t5 = simd.u64_madd52hi(zero, a[4], bi);

            let q = simd.u64_madd52lo(zero, t0, mu);
            t0 = simd.u64_madd52lo(t0, q, p0);
            let carry = simd.u64_shr::<BITS>(t0);
            t1 = simd.u64_add(t1, carry);

            t1 = simd.u64_madd52hi(t1, q, p0);
            t1 = simd.u64_madd52lo(t1, q, p1);
            t2 = simd.u64_madd52hi(t2, q, p1);
            t2 = simd.u64_madd52lo(t2, q, p2);
            t3 = simd.u64_madd52hi(t3, q, p2);
            // p[3] == 0: skipped.
            t4 = simd.u64_madd52lo(t4, q, p4);
            t5 = simd.u64_madd52hi(t5, q, p4);

            t0 = t1;
            t1 = t2;
            t2 = t3;
            t3 = t4;
            t4 = t5;
            i += 1;
        }

        Self::normalize(simd, [t0, t1, t2, t3, t4])
    }

    /// Lane-wise Montgomery square `a^2 * 2^-260 mod p` using symmetric
    /// 30-IFMA squaring followed by 45-IFMA 5-round reduction.
    ///
    /// Input must have every limb strictly below `2^52`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn sqr<M: PrimeModulus>(self, simd: S) -> Self {
        let a = self.0;
        let zero = simd.u64_splat(0);
        let mut c = [zero; COLS];

        // Off-diagonal products (i < j), doubled once before adding diagonals.
        c[1] = simd.u64_madd52lo(c[1], a[0], a[1]);
        c[2] = simd.u64_madd52hi(c[2], a[0], a[1]);
        c[2] = simd.u64_madd52lo(c[2], a[0], a[2]);
        c[3] = simd.u64_madd52hi(c[3], a[0], a[2]);
        c[3] = simd.u64_madd52lo(c[3], a[0], a[3]);
        c[4] = simd.u64_madd52hi(c[4], a[0], a[3]);
        c[4] = simd.u64_madd52lo(c[4], a[0], a[4]);
        c[5] = simd.u64_madd52hi(c[5], a[0], a[4]);

        c[3] = simd.u64_madd52lo(c[3], a[1], a[2]);
        c[4] = simd.u64_madd52hi(c[4], a[1], a[2]);
        c[4] = simd.u64_madd52lo(c[4], a[1], a[3]);
        c[5] = simd.u64_madd52hi(c[5], a[1], a[3]);
        c[5] = simd.u64_madd52lo(c[5], a[1], a[4]);
        c[6] = simd.u64_madd52hi(c[6], a[1], a[4]);

        c[5] = simd.u64_madd52lo(c[5], a[2], a[3]);
        c[6] = simd.u64_madd52hi(c[6], a[2], a[3]);
        c[6] = simd.u64_madd52lo(c[6], a[2], a[4]);
        c[7] = simd.u64_madd52hi(c[7], a[2], a[4]);

        c[7] = simd.u64_madd52lo(c[7], a[3], a[4]);
        c[8] = simd.u64_madd52hi(c[8], a[3], a[4]);

        let mut k = 1;
        while k <= 8 {
            c[k] = simd.u64_add(c[k], c[k]);
            k += 1;
        }

        // Diagonal products.
        c[0] = simd.u64_madd52lo(c[0], a[0], a[0]);
        c[1] = simd.u64_madd52hi(c[1], a[0], a[0]);
        c[2] = simd.u64_madd52lo(c[2], a[1], a[1]);
        c[3] = simd.u64_madd52hi(c[3], a[1], a[1]);
        c[4] = simd.u64_madd52lo(c[4], a[2], a[2]);
        c[5] = simd.u64_madd52hi(c[5], a[2], a[2]);
        c[6] = simd.u64_madd52lo(c[6], a[3], a[3]);
        c[7] = simd.u64_madd52hi(c[7], a[3], a[3]);
        c[8] = simd.u64_madd52lo(c[8], a[4], a[4]);
        c[9] = simd.u64_madd52hi(c[9], a[4], a[4]);

        Self::reduce_cols::<M>(simd, c)
    }

    /// Accumulates `self * rhs` into 10 radix-2^52 product columns.
    #[inline(always)]
    pub(super) fn mac_cols(self, simd: S, rhs: Self, cols: &mut [S::U64; COLS]) {
        let a = self.0;
        let b = rhs.0;
        let mut i = 0;
        while i < LIMBS {
            let bi = b[i];
            let mut j = 0;
            while j < LIMBS {
                cols[i + j] = simd.u64_madd52lo(cols[i + j], a[j], bi);
                cols[i + j + 1] = simd.u64_madd52hi(cols[i + j + 1], a[j], bi);
                j += 1;
            }
            i += 1;
        }
    }

    /// Montgomery-reduces 10 radix-2^52 product columns (`X * 2^-260 mod p`)
    /// into a normalized 5-limb value below `X / 2^260 + p`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn reduce_cols<M: PrimeModulus>(simd: S, mut c: [S::U64; COLS]) -> Self {
        let p = const { modulus_limbs::<M>() };
        let mu = simd.u64_splat(const { montgomery_inv::<M>() });
        let zero = simd.u64_splat(0);
        let p0 = simd.u64_splat(p[0]);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p4 = simd.u64_splat(p[4]);

        let mut i = 0;
        while i < LIMBS {
            let q = simd.u64_madd52lo(zero, c[i], mu);
            c[i] = simd.u64_madd52lo(c[i], q, p0);
            c[i + 1] = simd.u64_add(c[i + 1], simd.u64_shr::<BITS>(c[i]));
            c[i + 1] = simd.u64_madd52hi(c[i + 1], q, p0);
            c[i + 1] = simd.u64_madd52lo(c[i + 1], q, p1);
            c[i + 2] = simd.u64_madd52hi(c[i + 2], q, p1);
            c[i + 2] = simd.u64_madd52lo(c[i + 2], q, p2);
            c[i + 3] = simd.u64_madd52hi(c[i + 3], q, p2);
            // p[3] == 0: skipped.
            c[i + 4] = simd.u64_madd52lo(c[i + 4], q, p4);
            c[i + 5] = simd.u64_madd52hi(c[i + 5], q, p4);
            i += 1;
        }

        Self::normalize(simd, [c[5], c[6], c[7], c[8], c[9]])
    }
}
