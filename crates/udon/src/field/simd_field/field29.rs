//! Portable radix-2^29 multi-lane Pasta field arithmetic over [`zakura_simd::Simd`].
//!
//! Elements are held in nine 29-bit limbs (`R' = 2^261`), one field element per
//! `u64` lane. Both Pasta moduli have `p = 1 mod 2^32`, limb 0 equal to 1,
//! limbs 5..8 equal to 0, and limb 8 equal to `2^22`.

use zakura_simd::Simd;

use crate::field::pasta::PrimeModulus;

use super::{Limbs, double_mod};

/// Radix-2^29 limbs per field element.
pub(super) const LIMBS: usize = 9;
/// Bits per radix-2^29 limb.
pub(super) const BITS: u32 = 29;
/// Mask for one 29-bit limb.
pub(super) const MASK: u64 = (1 << BITS) - 1;
/// Both Pasta moduli have top limb `2^22`.
pub(super) const TOP_LIMB_SHIFT: u32 = 22;
/// `log2(R') = 9 * 29 = 261`.
pub(super) const RADIX_BITS: usize = LIMBS * BITS as usize;
/// Difference between radix-2^29 Montgomery scale `2^261` and scalar `2^256`.
pub(super) const SCALE_SHIFT: u32 = (RADIX_BITS - 256) as u32;
/// Product columns for deferred multiply-accumulate.
pub(super) const COLS: usize = 2 * LIMBS - 1;

/// Converts a little-endian 256-bit integer to radix 2^29.
pub(super) const fn to_radix29(x: &Limbs) -> [u64; LIMBS] {
    let mut out = [0u64; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        let bit = i * BITS as usize;
        let (w, s) = (bit / 64, bit % 64);
        let mut v = x[w] >> s;
        if s + BITS as usize > 64 && w + 1 < 4 {
            v |= x[w + 1] << (64 - s);
        }
        out[i] = v & MASK;
        i += 1;
    }
    out
}

/// A Pasta modulus in radix 2^29, checking the sparse shape assumed by `mul`
/// and `sqr`.
pub(super) const fn modulus_limbs<M: PrimeModulus>() -> [u64; LIMBS] {
    let l = to_radix29(&M::MODULUS);
    assert!(l[0] == 1 && l[5] == 0 && l[6] == 0 && l[7] == 0 && l[8] == 1 << TOP_LIMB_SHIFT);
    l
}

/// `R'^2 / R mod p = 2^266 mod p`, moving scalar Montgomery values `a * 2^256`
/// into the `R' = 2^261` domain via one `mul`.
pub(super) const fn entry_factor<M: PrimeModulus>() -> Limbs {
    let mut factor = M::R;
    let mut doublings = 2 * RADIX_BITS - 2 * 256;
    while doublings > 0 {
        factor = double_mod(&factor, &M::MODULUS);
        doublings -= 1;
    }
    factor
}

/// Scalar Montgomery limbs of `32 = 2^SCALE_SHIFT`.
pub(super) const fn montgomery_scale32<M: PrimeModulus>() -> Limbs {
    let mut value = M::R;
    let mut doublings = SCALE_SHIFT;
    while doublings > 0 {
        value = double_mod(&value, &M::MODULUS);
        doublings -= 1;
    }
    value
}

/// `c * p` in radix 2^29 with limbs 0..8 raised to at least `2^30 - 2` by
/// borrowing from the next limb, so it dominates any normalized subtrahend
/// whose limb 8 is at most `c * 2^22 - 2`.
pub(super) const fn dominating_multiple<M: PrimeModulus>(c: u64) -> [u64; LIMBS] {
    let p = modulus_limbs::<M>();
    let mut k = [0u64; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        let received = if i < LIMBS - 1 { 1 << (BITS + 1) } else { 0 };
        let lent = if i > 0 { 2 } else { 0 };
        k[i] = c * p[i] + received - lent;
        i += 1;
    }
    k
}

/// Multi-lane field elements in radix 2^29, limb-major across `S::U64_LANES`.
#[derive(Clone, Copy)]
pub(super) struct Field29<S: Simd>(pub(super) [S::U64; LIMBS]);

impl<S: Simd> Field29<S> {
    /// Broadcasts a single radix-2^29 element to all lanes.
    #[inline(always)]
    pub(super) fn splat(simd: S, limbs: [u64; LIMBS]) -> Self {
        Self([
            simd.u64_splat(limbs[0]),
            simd.u64_splat(limbs[1]),
            simd.u64_splat(limbs[2]),
            simd.u64_splat(limbs[3]),
            simd.u64_splat(limbs[4]),
            simd.u64_splat(limbs[5]),
            simd.u64_splat(limbs[6]),
            simd.u64_splat(limbs[7]),
            simd.u64_splat(limbs[8]),
        ])
    }

    /// Broadcasts a 256-bit integer to all lanes.
    #[inline(always)]
    pub(super) fn splat_limbs(simd: S, x: &Limbs) -> Self {
        Self::splat(simd, to_radix29(x))
    }

    /// Converts word-major 4x64-bit vectors (each lane `< 2^256`) to radix 2^29.
    #[inline(always)]
    pub(super) fn from_words(simd: S, w: [S::U64; 4]) -> Self {
        let m = simd.u64_splat(MASK);
        Self([
            simd.u64_and(w[0], m),
            simd.u64_and(simd.u64_shr::<29>(w[0]), m),
            simd.u64_and(
                simd.u64_or(simd.u64_shr::<58>(w[0]), simd.u64_shl::<6>(w[1])),
                m,
            ),
            simd.u64_and(simd.u64_shr::<23>(w[1]), m),
            simd.u64_and(
                simd.u64_or(simd.u64_shr::<52>(w[1]), simd.u64_shl::<12>(w[2])),
                m,
            ),
            simd.u64_and(simd.u64_shr::<17>(w[2]), m),
            simd.u64_and(
                simd.u64_or(simd.u64_shr::<46>(w[2]), simd.u64_shl::<18>(w[3])),
                m,
            ),
            simd.u64_and(simd.u64_shr::<11>(w[3]), m),
            simd.u64_shr::<40>(w[3]),
        ])
    }

    /// Converts canonical or `< 2^256` normalized radix-2^29 lanes back to
    /// word-major 4x64-bit vectors.
    #[inline(always)]
    pub(super) fn to_words(self, simd: S) -> [S::U64; 4] {
        let l = self.0;
        [
            simd.u64_or(
                simd.u64_or(l[0], simd.u64_shl::<29>(l[1])),
                simd.u64_shl::<58>(l[2]),
            ),
            simd.u64_or(
                simd.u64_or(simd.u64_shr::<6>(l[2]), simd.u64_shl::<23>(l[3])),
                simd.u64_shl::<52>(l[4]),
            ),
            simd.u64_or(
                simd.u64_or(simd.u64_shr::<12>(l[4]), simd.u64_shl::<17>(l[5])),
                simd.u64_shl::<46>(l[6]),
            ),
            simd.u64_or(
                simd.u64_or(simd.u64_shr::<18>(l[6]), simd.u64_shl::<11>(l[7])),
                simd.u64_shl::<40>(l[8]),
            ),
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

    /// Propagates carries so limbs 0..8 are strictly below `2^29`.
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

    /// `32 * self`, normalized.
    #[inline(always)]
    pub(super) fn shl5(self, simd: S) -> Self {
        let v = self.0;
        Self::normalize(
            simd,
            [
                simd.u64_shl::<SCALE_SHIFT>(v[0]),
                simd.u64_shl::<SCALE_SHIFT>(v[1]),
                simd.u64_shl::<SCALE_SHIFT>(v[2]),
                simd.u64_shl::<SCALE_SHIFT>(v[3]),
                simd.u64_shl::<SCALE_SHIFT>(v[4]),
                simd.u64_shl::<SCALE_SHIFT>(v[5]),
                simd.u64_shl::<SCALE_SHIFT>(v[6]),
                simd.u64_shl::<SCALE_SHIFT>(v[7]),
                simd.u64_shl::<SCALE_SHIFT>(v[8]),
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
                simd.u64_add(a[5], b[5]),
                simd.u64_add(a[6], b[6]),
                simd.u64_add(a[7], b[7]),
                simd.u64_add(a[8], b[8]),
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
                simd.u64_sub(simd.u64_add(a[5], simd.u64_splat(k[5])), b[5]),
                simd.u64_sub(simd.u64_add(a[6], simd.u64_splat(k[6])), b[6]),
                simd.u64_sub(simd.u64_add(a[7], simd.u64_splat(k[7])), b[7]),
                simd.u64_sub(simd.u64_add(a[8], simd.u64_splat(k[8])), b[8]),
            ],
        )
    }

    /// Reduces a normalized value below `64p` to canonical `[0, p)`.
    ///
    /// `q = floor(v / 2^254) = v[8] >> 22` is `floor(v / p)` or one more, so
    /// `v - q * p` lies in `(-p, p)` and at most one `p` is added back.
    /// Limbs 0..8 receive `+2^36` (borrowed as `128` from the next limb) so
    /// they stay non-negative; only limb 8 carries the sign.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn canonical<M: PrimeModulus>(self, simd: S) -> Self {
        let p = const { modulus_limbs::<M>() };
        let v = self.0;
        let zero = simd.u64_splat(0);
        let q = simd.u64_shr::<TOP_LIMB_SHIFT>(v[8]);
        let off0 = simd.u64_splat(1u64 << 36);
        let off_mid = simd.u64_splat((1u64 << 36) - (1u64 << 7));
        let off8 = simd.u64_splat(1u64 << 7);

        let t = [
            simd.u64_sub(simd.u64_add(v[0], off0), q),
            simd.u64_sub(
                simd.u64_add(v[1], off_mid),
                simd.u64_mul_lo32(q, simd.u64_splat(p[1])),
            ),
            simd.u64_sub(
                simd.u64_add(v[2], off_mid),
                simd.u64_mul_lo32(q, simd.u64_splat(p[2])),
            ),
            simd.u64_sub(
                simd.u64_add(v[3], off_mid),
                simd.u64_mul_lo32(q, simd.u64_splat(p[3])),
            ),
            simd.u64_sub(
                simd.u64_add(v[4], off_mid),
                simd.u64_mul_lo32(q, simd.u64_splat(p[4])),
            ),
            simd.u64_add(v[5], off_mid),
            simd.u64_add(v[6], off_mid),
            simd.u64_add(v[7], off_mid),
            simd.u64_sub(simd.u64_sub(v[8], off8), simd.u64_shl::<TOP_LIMB_SHIFT>(q)),
        ];
        let mut t = Self::normalize(simd, t).0;
        let negative = simd.u64_gt_signed(zero, t[8]);
        t[0] = simd.u64_add(t[0], simd.u64_and(negative, simd.u64_splat(p[0])));
        t[1] = simd.u64_add(t[1], simd.u64_and(negative, simd.u64_splat(p[1])));
        t[2] = simd.u64_add(t[2], simd.u64_and(negative, simd.u64_splat(p[2])));
        t[3] = simd.u64_add(t[3], simd.u64_and(negative, simd.u64_splat(p[3])));
        t[4] = simd.u64_add(t[4], simd.u64_and(negative, simd.u64_splat(p[4])));
        t[8] = simd.u64_add(t[8], simd.u64_and(negative, simd.u64_splat(p[8])));
        Self::normalize(simd, t)
    }

    /// Lane-wise Montgomery product `a * b * 2^-261 mod p`.
    ///
    /// Exact for normalized inputs below `2^261`; output is normalized and
    /// strictly below `a * b / 2^261 + p`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn mul<M: PrimeModulus>(self, simd: S, rhs: Self) -> Self {
        let p = const { modulus_limbs::<M>() };
        let mask = simd.u64_splat(MASK);
        let zero = simd.u64_splat(0);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p3 = simd.u64_splat(p[3]);
        let p4 = simd.u64_splat(p[4]);
        let a = self.0;
        let b = rhs.0;

        macro_rules! add {
            ($x:expr, $y:expr) => {
                simd.u64_add($x, $y)
            };
        }
        macro_rules! m {
            ($x:expr, $y:expr) => {
                simd.u64_mul_lo32($x, $y)
            };
        }

        let mut q = [zero; LIMBS];
        let mut out = [zero; LIMBS];

        // Column 0
        let col = m!(a[0], b[0]);
        q[0] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[0]));

        // Column 1
        let col = add!(
            add!(m!(a[0], b[1]), m!(a[1], b[0])),
            add!(m!(q[0], p1), carry)
        );
        q[1] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[1]));

        // Column 2
        let col = add!(
            add!(
                add!(m!(a[0], b[2]), m!(a[1], b[1])),
                add!(m!(a[2], b[0]), m!(q[0], p2))
            ),
            add!(m!(q[1], p1), carry)
        );
        q[2] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[2]));

        // Column 3
        let col = add!(
            add!(
                add!(m!(a[0], b[3]), m!(a[1], b[2])),
                add!(m!(a[2], b[1]), m!(a[3], b[0]))
            ),
            add!(add!(m!(q[0], p3), m!(q[1], p2)), add!(m!(q[2], p1), carry))
        );
        q[3] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[3]));

        // Column 4
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], b[4]), m!(a[1], b[3])),
                    add!(m!(a[2], b[2]), m!(a[3], b[1]))
                ),
                add!(
                    add!(m!(a[4], b[0]), m!(q[0], p4)),
                    add!(m!(q[1], p3), m!(q[2], p2))
                )
            ),
            add!(m!(q[3], p1), carry)
        );
        q[4] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[4]));

        // Column 5
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], b[5]), m!(a[1], b[4])),
                    add!(m!(a[2], b[3]), m!(a[3], b[2]))
                ),
                add!(
                    add!(m!(a[4], b[1]), m!(a[5], b[0])),
                    add!(m!(q[1], p4), m!(q[2], p3))
                )
            ),
            add!(add!(m!(q[3], p2), m!(q[4], p1)), carry)
        );
        q[5] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[5]));

        // Column 6
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], b[6]), m!(a[1], b[5])),
                    add!(m!(a[2], b[4]), m!(a[3], b[3]))
                ),
                add!(
                    add!(m!(a[4], b[2]), m!(a[5], b[1])),
                    add!(m!(a[6], b[0]), m!(q[2], p4))
                )
            ),
            add!(add!(m!(q[3], p3), m!(q[4], p2)), add!(m!(q[5], p1), carry))
        );
        q[6] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[6]));

        // Column 7
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], b[7]), m!(a[1], b[6])),
                    add!(m!(a[2], b[5]), m!(a[3], b[4]))
                ),
                add!(
                    add!(m!(a[4], b[3]), m!(a[5], b[2])),
                    add!(m!(a[6], b[1]), m!(a[7], b[0]))
                )
            ),
            add!(
                add!(
                    add!(m!(q[3], p4), m!(q[4], p3)),
                    add!(m!(q[5], p2), m!(q[6], p1))
                ),
                carry
            )
        );
        q[7] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[7]));

        // Column 8
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], b[8]), m!(a[1], b[7])),
                    add!(m!(a[2], b[6]), m!(a[3], b[5]))
                ),
                add!(
                    add!(m!(a[4], b[4]), m!(a[5], b[3])),
                    add!(m!(a[6], b[2]), m!(a[7], b[1]))
                )
            ),
            add!(
                add!(
                    add!(m!(a[8], b[0]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[0])),
                    add!(m!(q[4], p4), m!(q[5], p3))
                ),
                add!(add!(m!(q[6], p2), m!(q[7], p1)), carry)
            )
        );
        q[8] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[8]));

        // Column 9 -> out[0]
        let col = add!(
            add!(
                add!(
                    add!(m!(a[1], b[8]), m!(a[2], b[7])),
                    add!(m!(a[3], b[6]), m!(a[4], b[5]))
                ),
                add!(
                    add!(m!(a[5], b[4]), m!(a[6], b[3])),
                    add!(m!(a[7], b[2]), m!(a[8], b[1]))
                )
            ),
            add!(
                add!(
                    add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[1]), m!(q[5], p4)),
                    add!(m!(q[6], p3), m!(q[7], p2))
                ),
                add!(m!(q[8], p1), carry)
            )
        );
        out[0] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 10 -> out[1]
        let col = add!(
            add!(
                add!(
                    add!(m!(a[2], b[8]), m!(a[3], b[7])),
                    add!(m!(a[4], b[6]), m!(a[5], b[5]))
                ),
                add!(
                    add!(m!(a[6], b[4]), m!(a[7], b[3])),
                    add!(m!(a[8], b[2]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[2]))
                )
            ),
            add!(add!(m!(q[6], p4), m!(q[7], p3)), add!(m!(q[8], p2), carry))
        );
        out[1] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 11 -> out[2]
        let col = add!(
            add!(
                add!(
                    add!(m!(a[3], b[8]), m!(a[4], b[7])),
                    add!(m!(a[5], b[6]), m!(a[6], b[5]))
                ),
                add!(
                    add!(m!(a[7], b[4]), m!(a[8], b[3])),
                    add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[3]), m!(q[7], p4))
                )
            ),
            add!(m!(q[8], p3), carry)
        );
        out[2] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 12 -> out[3]
        let col = add!(
            add!(
                add!(m!(a[4], b[8]), m!(a[5], b[7])),
                add!(m!(a[6], b[6]), m!(a[7], b[5]))
            ),
            add!(
                add!(m!(a[8], b[4]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[4])),
                add!(m!(q[8], p4), carry)
            )
        );
        out[3] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 13 -> out[4]
        let col = add!(
            add!(
                add!(m!(a[5], b[8]), m!(a[6], b[7])),
                add!(m!(a[7], b[6]), m!(a[8], b[5]))
            ),
            add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[5]), carry)
        );
        out[4] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 14 -> out[5]
        let col = add!(
            add!(
                add!(m!(a[6], b[8]), m!(a[7], b[7])),
                add!(m!(a[8], b[6]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[6]))
            ),
            carry
        );
        out[5] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 15 -> out[6]
        let col = add!(
            add!(m!(a[7], b[8]), m!(a[8], b[7])),
            add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[7]), carry)
        );
        out[6] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 16 -> out[7], out[8]
        let col = add!(
            add!(m!(a[8], b[8]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[8])),
            carry
        );
        out[7] = simd.u64_and(col, mask);
        out[8] = simd.u64_shr::<BITS>(col);
        Self(out)
    }

    /// Lane-wise Montgomery square `a^2 * 2^-261 mod p`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn sqr<M: PrimeModulus>(self, simd: S) -> Self {
        let p = const { modulus_limbs::<M>() };
        let mask = simd.u64_splat(MASK);
        let zero = simd.u64_splat(0);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p3 = simd.u64_splat(p[3]);
        let p4 = simd.u64_splat(p[4]);
        let a = self.0;
        let d = [
            simd.u64_add(a[0], a[0]),
            simd.u64_add(a[1], a[1]),
            simd.u64_add(a[2], a[2]),
            simd.u64_add(a[3], a[3]),
            simd.u64_add(a[4], a[4]),
            simd.u64_add(a[5], a[5]),
            simd.u64_add(a[6], a[6]),
            simd.u64_add(a[7], a[7]),
            simd.u64_add(a[8], a[8]),
        ];

        macro_rules! add {
            ($x:expr, $y:expr) => {
                simd.u64_add($x, $y)
            };
        }
        macro_rules! m {
            ($x:expr, $y:expr) => {
                simd.u64_mul_lo32($x, $y)
            };
        }

        let mut q = [zero; LIMBS];
        let mut out = [zero; LIMBS];

        // Column 0
        let col = m!(a[0], a[0]);
        q[0] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[0]));

        // Column 1
        let col = add!(add!(m!(a[0], d[1]), m!(q[0], p1)), carry);
        q[1] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[1]));

        // Column 2
        let col = add!(
            add!(
                add!(m!(a[0], d[2]), m!(a[1], a[1])),
                add!(m!(q[0], p2), m!(q[1], p1))
            ),
            carry
        );
        q[2] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[2]));

        // Column 3
        let col = add!(
            add!(
                add!(m!(a[0], d[3]), m!(a[1], d[2])),
                add!(m!(q[0], p3), m!(q[1], p2))
            ),
            add!(m!(q[2], p1), carry)
        );
        q[3] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[3]));

        // Column 4
        let col = add!(
            add!(
                add!(m!(a[0], d[4]), m!(a[1], d[3])),
                add!(m!(a[2], a[2]), m!(q[0], p4))
            ),
            add!(add!(m!(q[1], p3), m!(q[2], p2)), add!(m!(q[3], p1), carry))
        );
        q[4] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[4]));

        // Column 5
        let col = add!(
            add!(
                add!(m!(a[0], d[5]), m!(a[1], d[4])),
                add!(m!(a[2], d[3]), m!(q[1], p4))
            ),
            add!(add!(m!(q[2], p3), m!(q[3], p2)), add!(m!(q[4], p1), carry))
        );
        q[5] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[5]));

        // Column 6
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], d[6]), m!(a[1], d[5])),
                    add!(m!(a[2], d[4]), m!(a[3], a[3]))
                ),
                add!(
                    add!(m!(q[2], p4), m!(q[3], p3)),
                    add!(m!(q[4], p2), m!(q[5], p1))
                )
            ),
            carry
        );
        q[6] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[6]));

        // Column 7
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], d[7]), m!(a[1], d[6])),
                    add!(m!(a[2], d[5]), m!(a[3], d[4]))
                ),
                add!(
                    add!(m!(q[3], p4), m!(q[4], p3)),
                    add!(m!(q[5], p2), m!(q[6], p1))
                )
            ),
            carry
        );
        q[7] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[7]));

        // Column 8
        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], d[8]), m!(a[1], d[7])),
                    add!(m!(a[2], d[6]), m!(a[3], d[5]))
                ),
                add!(
                    add!(m!(a[4], a[4]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[0])),
                    add!(m!(q[4], p4), m!(q[5], p3))
                )
            ),
            add!(add!(m!(q[6], p2), m!(q[7], p1)), carry)
        );
        q[8] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS>(add!(col, q[8]));

        // Column 9 -> out[0]
        let col = add!(
            add!(
                add!(
                    add!(m!(a[1], d[8]), m!(a[2], d[7])),
                    add!(m!(a[3], d[6]), m!(a[4], d[5]))
                ),
                add!(
                    add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[1]), m!(q[5], p4)),
                    add!(m!(q[6], p3), m!(q[7], p2))
                )
            ),
            add!(m!(q[8], p1), carry)
        );
        out[0] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 10 -> out[1]
        let col = add!(
            add!(
                add!(
                    add!(m!(a[2], d[8]), m!(a[3], d[7])),
                    add!(m!(a[4], d[6]), m!(a[5], a[5]))
                ),
                add!(
                    add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[2]), m!(q[6], p4)),
                    add!(m!(q[7], p3), m!(q[8], p2))
                )
            ),
            carry
        );
        out[1] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 11 -> out[2]
        let col = add!(
            add!(
                add!(m!(a[3], d[8]), m!(a[4], d[7])),
                add!(m!(a[5], d[6]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[3]))
            ),
            add!(add!(m!(q[7], p4), m!(q[8], p3)), carry)
        );
        out[2] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 12 -> out[3]
        let col = add!(
            add!(
                add!(m!(a[4], d[8]), m!(a[5], d[7])),
                add!(m!(a[6], a[6]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[4]))
            ),
            add!(m!(q[8], p4), carry)
        );
        out[3] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 13 -> out[4]
        let col = add!(
            add!(m!(a[5], d[8]), m!(a[6], d[7])),
            add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[5]), carry)
        );
        out[4] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 14 -> out[5]
        let col = add!(
            add!(m!(a[6], d[8]), m!(a[7], a[7])),
            add!(simd.u64_shl::<TOP_LIMB_SHIFT>(q[6]), carry)
        );
        out[5] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 15 -> out[6]
        let col = add!(
            add!(m!(a[7], d[8]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[7])),
            carry
        );
        out[6] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS>(col);

        // Column 16 -> out[7], out[8]
        let col = add!(
            add!(m!(a[8], a[8]), simd.u64_shl::<TOP_LIMB_SHIFT>(q[8])),
            carry
        );
        out[7] = simd.u64_and(col, mask);
        out[8] = simd.u64_shr::<BITS>(col);
        Self(out)
    }

    /// Accumulates schoolbook product columns of `self * rhs` into `cols`.
    #[inline(always)]
    pub(super) fn mac_cols(self, simd: S, rhs: Self, cols: &mut [S::U64; COLS]) {
        let a = self.0;
        let b = rhs.0;
        let mut i = 0;
        while i < LIMBS {
            let mut j = 0;
            while j < LIMBS {
                cols[i + j] = simd.u64_add(cols[i + j], simd.u64_mul_lo32(a[i], b[j]));
                j += 1;
            }
            i += 1;
        }
    }

    /// Propagates carries across 17 product columns so columns 0..16 are `< 2^29`.
    #[inline(always)]
    pub(super) fn carry_cols(simd: S, cols: &mut [S::U64; COLS]) {
        let mask = simd.u64_splat(MASK);
        let mut carry = simd.u64_shr::<BITS>(cols[0]);
        cols[0] = simd.u64_and(cols[0], mask);
        let mut i = 1;
        while i < COLS - 1 {
            let v = simd.u64_add(cols[i], carry);
            cols[i] = simd.u64_and(v, mask);
            carry = simd.u64_shr::<BITS>(v);
            i += 1;
        }
        cols[COLS - 1] = simd.u64_add(cols[COLS - 1], carry);
    }

    /// Montgomery-reduces 17 product columns (`X * 2^-261 mod p`) to a
    /// normalized value below `X / 2^261 + p`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn reduce_cols<M: PrimeModulus>(simd: S, mut cols: [S::U64; COLS]) -> Self {
        let p = const { modulus_limbs::<M>() };
        let mask = simd.u64_splat(MASK);
        let zero = simd.u64_splat(0);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p3 = simd.u64_splat(p[3]);
        let p4 = simd.u64_splat(p[4]);

        Self::carry_cols(simd, &mut cols);

        let mut i = 0;
        while i < LIMBS {
            let q = simd.u64_and(simd.u64_sub(zero, cols[i]), mask);
            let carry = simd.u64_shr::<BITS>(simd.u64_add(cols[i], q));
            cols[i + 1] = simd.u64_add(simd.u64_add(cols[i + 1], carry), simd.u64_mul_lo32(q, p1));
            cols[i + 2] = simd.u64_add(cols[i + 2], simd.u64_mul_lo32(q, p2));
            cols[i + 3] = simd.u64_add(cols[i + 3], simd.u64_mul_lo32(q, p3));
            cols[i + 4] = simd.u64_add(cols[i + 4], simd.u64_mul_lo32(q, p4));
            cols[i + 8] = simd.u64_add(cols[i + 8], simd.u64_shl::<TOP_LIMB_SHIFT>(q));
            i += 1;
        }

        let mut out = [zero; LIMBS];
        let mut carry = zero;
        let mut j = 0;
        while j < LIMBS - 1 {
            let v = simd.u64_add(cols[LIMBS + j], carry);
            out[j] = simd.u64_and(v, mask);
            carry = simd.u64_shr::<BITS>(v);
            j += 1;
        }
        out[LIMBS - 1] = carry;
        Self(out)
    }
}
