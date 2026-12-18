//! Zero-`unsafe`, cross-platform multi-lane Pasta field arithmetic via
//! [`zakura_simd`].
//!
//! - Portable path ([`Field29`]): radix-2^29 Montgomery arithmetic (`R' = 2^261`)
//!   running across `S::U64_LANES` (1 lane on `EmulatedScalar`, 2 on
//!   `Neon`/`ArmV9`, 4 on `X86V3`/AVX2, 8 on `X86V4C`).
//! - Specialized `X86V4C` path ([`Field52`]): 5x52-bit AVX-512IFMA
//!   (`u64_madd52lo`/`u64_madd52hi`, `R_52 = 2^260`) running 8 Pasta field
//!   lanes per 512-bit vector.

use zakura_simd::{Operation, Simd, X86V4C};

/// Pallas base field (`Fp`) modulus.
#[cfg_attr(
    not(any(test, feature = "alloc", feature = "sqrt-table")),
    allow(dead_code)
)]
pub(crate) const PALLAS_MODULUS: [u64; 4] =
    [0x992d_30ed_0000_0001, 0x2246_98fc_094c_f91b, 0, 1 << 62];
/// Vesta base field (`Fq`) modulus.
#[cfg_attr(
    not(any(test, feature = "alloc", feature = "sqrt-table")),
    allow(dead_code)
)]
pub(crate) const VESTA_MODULUS: [u64; 4] =
    [0x8c46_eb21_0000_0001, 0x2246_98fc_0994_a8dd, 0, 1 << 62];

/// Maximum `S::U64_LANES` across all `zakura_simd` backends (`X86V4C` = 8).
pub(super) const MAX_LANES: usize = 8;

/// Returns `true` when the running CPU supports a wide (`>= 4` `u64` lanes)
/// native SIMD backend (`NativeX86V4C` or `NativeX86V3`).
///
/// 9x29-bit radix-2^29 Montgomery arithmetic (`Field29`) performs 162
/// 32x32->64 multiplies per vector and is slower than 4x64-bit scalar
/// `MUL`/`UMULH` when `U64_LANES < 4` (e.g., 128-bit 2-lane NEON or scalar).
#[cfg_attr(not(any(feature = "alloc", feature = "sqrt-table")), allow(dead_code))]
#[inline]
pub(crate) fn has_wide_simd() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        zakura_simd::native::NativeX86V4C::new().is_some()
            || zakura_simd::native::NativeX86V3::new().is_some()
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        false
    }
}

/// Radix-2^29 limb count.
pub(super) const L29: usize = 9;
/// Bits per radix-2^29 limb.
pub(super) const BITS29: u32 = 29;
/// Mask for one radix-2^29 limb.
pub(super) const MASK29: u64 = (1u64 << BITS29) - 1;
/// Top limb shift of both Pasta moduli in radix 2^29 (`2^22`).
pub(super) const TOP_SHIFT29: u32 = 22;
/// Product columns in radix 2^29.
#[cfg_attr(not(any(test, feature = "alloc")), allow(dead_code))]
pub(super) const COLS29: usize = 2 * L29 - 1;

/// Radix-2^52 limb count.
pub(super) const L52: usize = 5;
/// Bits per radix-2^52 limb.
pub(super) const BITS52: u32 = 52;
/// Mask for one radix-2^52 limb.
pub(super) const MASK52: u64 = (1u64 << BITS52) - 1;
/// Top limb shift of both Pasta moduli in radix 2^52 (`2^46`).
pub(super) const TOP_SHIFT52: u32 = 46;
/// Product columns in radix 2^52.
pub(super) const COLS52: usize = 2 * L52;

/// Addition-chain steps for `Fp::pow_by_t_minus1_over2`.
#[cfg(feature = "sqrt-table")]
pub(crate) const FP_SQRT_STEPS: &[(u32, u32)] = &[
    (129, 1),
    (7, 9),
    (7, 13),
    (4, 3),
    (6, 7),
    (3, 7),
    (10, 9),
    (5, 9),
    (4, 9),
    (3, 7),
    (4, 9),
    (5, 3),
    (4, 7),
    (4, 3),
    (6, 9),
    (5, 13),
    (4, 3),
    (7, 7),
    (3, 3),
];

/// Addition-chain steps for `Fq::pow_by_t_minus1_over2`.
#[cfg(feature = "sqrt-table")]
pub(crate) const FQ_SQRT_STEPS: &[(u32, u32)] = &[
    (129, 1),
    (7, 9),
    (7, 13),
    (4, 3),
    (6, 7),
    (3, 7),
    (10, 9),
    (4, 9),
    (5, 9),
    (5, 9),
    (3, 9),
    (4, 11),
    (4, 11),
    (5, 3),
    (4, 1),
    (5, 3),
    (4, 7),
    (5, 11),
    (3, 1),
];

/// `2 * x mod p` for canonical `x < p`.
pub(super) const fn double_mod(x: &[u64; 4], p: &[u64; 4]) -> [u64; 4] {
    let mut doubled = [0u64; 4];
    let mut diff = [0u64; 4];
    let (mut carry, mut borrow) = (0u64, false);
    let mut i = 0;
    while i < 4 {
        doubled[i] = (x[i] << 1) | carry;
        carry = x[i] >> 63;
        let (lo, b1) = doubled[i].overflowing_sub(p[i]);
        let (lo, b2) = lo.overflowing_sub(borrow as u64);
        diff[i] = lo;
        borrow = b1 || b2;
        i += 1;
    }
    assert!(carry == 0);
    if borrow { doubled } else { diff }
}

/// Scales a canonical `x < p` by `2^k mod p`.
pub(super) const fn scale_pow2_mod(mut x: [u64; 4], p: &[u64; 4], mut k: u32) -> [u64; 4] {
    while k > 0 {
        x = double_mod(&x, p);
        k -= 1;
    }
    x
}

/// Computes `2^256 mod p` (Montgomery `1`) from `p = 2^254 + c`.
pub(super) const fn montgomery_r(p: &[u64; 4]) -> [u64; 4] {
    // 2^256 mod p = 4 * (2^254 mod p) = 4 * (p - (p - 2^254))? Simpler:
    // 2^256 - 3*p: since 3p < 2^256 < 4p, R = 2^256 - 3p.
    // Compute via repeated doubling starting from 1 (256 steps, const-only).
    let mut x = [1u64, 0, 0, 0];
    let mut i = 0;
    while i < 256 {
        x = double_mod(&x, p);
        i += 1;
    }
    x
}

/// Converts a little-endian 256-bit integer to radix 2^29.
pub(super) const fn to29(x: &[u64; 4]) -> [u64; L29] {
    let mut out = [0u64; L29];
    let mut i = 0;
    while i < L29 {
        let bit = i * BITS29 as usize;
        let (w, s) = (bit / 64, bit % 64);
        let mut v = x[w] >> s;
        if s + BITS29 as usize > 64 && w + 1 < 4 {
            v |= x[w + 1] << (64 - s);
        }
        out[i] = v & MASK29;
        i += 1;
    }
    out
}

/// Converts a Pasta modulus to radix 2^29, checking the sparse shape assumed
/// by [`Field29::mul`] and [`Field29::sqr`].
pub(super) const fn pasta_limbs29(p: &[u64; 4]) -> [u64; L29] {
    let l = to29(p);
    assert!(l[0] == 1 && l[5] == 0 && l[6] == 0 && l[7] == 0 && l[8] == 1 << TOP_SHIFT29);
    l
}

/// `c * p` in radix 2^29 with limbs 0..8 raised to at least `2^30 - 2`.
#[cfg_attr(not(any(test, feature = "alloc")), allow(dead_code))]
pub(super) const fn kp29(p: &[u64; L29], c: u64) -> [u64; L29] {
    let mut k = [0u64; L29];
    let mut i = 0;
    while i < L29 {
        let received = if i < L29 - 1 { 1 << (BITS29 + 1) } else { 0 };
        let lent = if i > 0 { 2 } else { 0 };
        k[i] = c * p[i] + received - lent;
        i += 1;
    }
    k
}

/// Converts a little-endian 256-bit integer to radix 2^52.
pub(super) const fn to52(x: &[u64; 4]) -> [u64; L52] {
    [
        x[0] & MASK52,
        ((x[0] >> 52) | (x[1] << 12)) & MASK52,
        ((x[1] >> 40) | (x[2] << 24)) & MASK52,
        ((x[2] >> 28) | (x[3] << 36)) & MASK52,
        x[3] >> 16,
    ]
}

/// Converts a Pasta modulus to radix 2^52, checking the sparse shape assumed
/// by [`Field52::mul`] and [`Field52::sqr`].
pub(super) const fn pasta_limbs52(p: &[u64; 4]) -> [u64; L52] {
    let l = to52(p);
    assert!(
        (l[0] & 0xFFFF_FFFF) == 1
            && l[2] < (1u64 << 24)
            && l[3] == 0
            && l[4] == (1u64 << TOP_SHIFT52)
    );
    l
}

/// `-p^-1 mod 2^52` for AVX-512IFMA Montgomery reduction.
pub(super) const fn montgomery_inv52(p: &[u64; 4]) -> u64 {
    let p0 = pasta_limbs52(p)[0];
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(p0.wrapping_mul(inv)));
        i += 1;
    }
    let mu = inv.wrapping_neg() & MASK52;
    assert!(((p0.wrapping_mul(mu).wrapping_add(1)) & MASK52) == 0);
    mu
}

/// `c * p` in radix 2^52 with limbs 0..4 raised to at least `2^53 - 2`.
#[cfg_attr(not(any(test, feature = "alloc")), allow(dead_code))]
pub(super) const fn kp52(p: &[u64; L52], c: u64) -> [u64; L52] {
    let mut k = [0u64; L52];
    let mut i = 0;
    while i < L52 {
        let received = if i < L52 - 1 { 1u64 << (BITS52 + 1) } else { 0 };
        let lent = if i > 0 { 2 } else { 0 };
        k[i] = c * p[i] + received - lent;
        i += 1;
    }
    k
}

/// Loads up to `S::U64_LANES` 4x64-bit integers into word-major SIMD vectors.
#[inline(always)]
pub(super) fn load_words<S: Simd>(simd: S, lanes: &[[u64; 4]]) -> [S::U64; 4] {
    let w = S::U64_LANES;
    let mut w0 = [0u64; MAX_LANES];
    let mut w1 = [0u64; MAX_LANES];
    let mut w2 = [0u64; MAX_LANES];
    let mut w3 = [0u64; MAX_LANES];
    let n = lanes.len().min(w);
    let mut i = 0;
    while i < n {
        w0[i] = lanes[i][0];
        w1[i] = lanes[i][1];
        w2[i] = lanes[i][2];
        w3[i] = lanes[i][3];
        i += 1;
    }
    [
        simd.u64_load(&w0[..w]),
        simd.u64_load(&w1[..w]),
        simd.u64_load(&w2[..w]),
        simd.u64_load(&w3[..w]),
    ]
}

/// Stores the first `out.len().min(S::U64_LANES)` lanes of word-major SIMD
/// vectors into `out`.
#[inline(always)]
pub(super) fn store_words<S: Simd>(simd: S, words: [S::U64; 4], out: &mut [[u64; 4]]) {
    let w = S::U64_LANES;
    let mut w0 = [0u64; MAX_LANES];
    let mut w1 = [0u64; MAX_LANES];
    let mut w2 = [0u64; MAX_LANES];
    let mut w3 = [0u64; MAX_LANES];
    simd.u64_store(words[0], &mut w0[..w]);
    simd.u64_store(words[1], &mut w1[..w]);
    simd.u64_store(words[2], &mut w2[..w]);
    simd.u64_store(words[3], &mut w3[..w]);
    let n = out.len().min(w);
    let mut i = 0;
    while i < n {
        out[i] = [w0[i], w1[i], w2[i], w3[i]];
        i += 1;
    }
}

// =============================================================================
// Portable radix-2^29 multi-lane field arithmetic (`Field29`)
// =============================================================================

/// Multi-lane field elements in radix 2^29, limb-major across `S::U64_LANES`.
#[derive(Clone, Copy)]
pub(super) struct Field29<S: Simd>(pub(super) [S::U64; L29]);

impl<S: Simd> Field29<S> {
    /// Broadcasts radix-2^29 limbs to all lanes.
    #[inline(always)]
    pub(super) fn splat(simd: S, limbs: [u64; L29]) -> Self {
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
    pub(super) fn splat_limbs(simd: S, x: &[u64; 4]) -> Self {
        Self::splat(simd, to29(x))
    }

    /// Converts word-major 4x64-bit vectors to radix 2^29.
    #[inline(always)]
    pub(super) fn from_words(simd: S, w: [S::U64; 4]) -> Self {
        let m = simd.u64_splat(MASK29);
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

    /// Converts normalized radix-2^29 lanes (`< 2^256`) to word-major 4x64-bit vectors.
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
    pub(super) fn load_lanes(simd: S, lanes: &[[u64; 4]]) -> Self {
        Self::from_words(simd, load_words(simd, lanes))
    }

    /// Stores the first `out.len().min(S::U64_LANES)` lanes as 4x64-bit integers.
    #[inline(always)]
    pub(super) fn store_lanes(self, simd: S, out: &mut [[u64; 4]]) {
        store_words(simd, self.to_words(simd), out);
    }

    /// Propagates carries so limbs 0..8 are below `2^29`.
    #[inline(always)]
    pub(super) fn normalize(simd: S, mut v: [S::U64; L29]) -> Self {
        let mask = simd.u64_splat(MASK29);
        let mut i = 0;
        while i < L29 - 1 {
            let carry = simd.u64_shr::<BITS29>(v[i]);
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
                simd.u64_shl::<5>(v[0]),
                simd.u64_shl::<5>(v[1]),
                simd.u64_shl::<5>(v[2]),
                simd.u64_shl::<5>(v[3]),
                simd.u64_shl::<5>(v[4]),
                simd.u64_shl::<5>(v[5]),
                simd.u64_shl::<5>(v[6]),
                simd.u64_shl::<5>(v[7]),
                simd.u64_shl::<5>(v[8]),
            ],
        )
    }

    /// Normalized `self + rhs`.
    #[cfg_attr(not(any(test, feature = "alloc")), allow(dead_code))]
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

    /// Normalized `self + k - rhs`, for `k` from [`kp29`] dominating `rhs`.
    #[cfg_attr(not(any(test, feature = "alloc")), allow(dead_code))]
    #[inline(always)]
    pub(super) fn sub(self, simd: S, rhs: Self, k: &[u64; L29]) -> Self {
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
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn canonical<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        self,
        simd: S,
    ) -> Self {
        let p = const { pasta_limbs29(&[P0, P1, P2, P3]) };
        let v = self.0;
        let zero = simd.u64_splat(0);
        let q = simd.u64_shr::<TOP_SHIFT29>(v[8]);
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
            simd.u64_sub(simd.u64_sub(v[8], off8), simd.u64_shl::<TOP_SHIFT29>(q)),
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
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn mul<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        self,
        simd: S,
        rhs: Self,
    ) -> Self {
        let p = const { pasta_limbs29(&[P0, P1, P2, P3]) };
        let mask = simd.u64_splat(MASK29);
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

        let mut q = [zero; L29];
        let mut out = [zero; L29];

        let col = m!(a[0], b[0]);
        q[0] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[0]));

        let col = add!(
            add!(m!(a[0], b[1]), m!(a[1], b[0])),
            add!(m!(q[0], p1), carry)
        );
        q[1] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[1]));

        let col = add!(
            add!(
                add!(m!(a[0], b[2]), m!(a[1], b[1])),
                add!(m!(a[2], b[0]), m!(q[0], p2))
            ),
            add!(m!(q[1], p1), carry)
        );
        q[2] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[2]));

        let col = add!(
            add!(
                add!(m!(a[0], b[3]), m!(a[1], b[2])),
                add!(m!(a[2], b[1]), m!(a[3], b[0]))
            ),
            add!(add!(m!(q[0], p3), m!(q[1], p2)), add!(m!(q[2], p1), carry))
        );
        q[3] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[3]));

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
        let carry = simd.u64_shr::<BITS29>(add!(col, q[4]));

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
        let carry = simd.u64_shr::<BITS29>(add!(col, q[5]));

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
        let carry = simd.u64_shr::<BITS29>(add!(col, q[6]));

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
        let carry = simd.u64_shr::<BITS29>(add!(col, q[7]));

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
                    add!(m!(a[8], b[0]), simd.u64_shl::<TOP_SHIFT29>(q[0])),
                    add!(m!(q[4], p4), m!(q[5], p3))
                ),
                add!(add!(m!(q[6], p2), m!(q[7], p1)), carry)
            )
        );
        q[8] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[8]));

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
                    add!(simd.u64_shl::<TOP_SHIFT29>(q[1]), m!(q[5], p4)),
                    add!(m!(q[6], p3), m!(q[7], p2))
                ),
                add!(m!(q[8], p1), carry)
            )
        );
        out[0] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(
                    add!(m!(a[2], b[8]), m!(a[3], b[7])),
                    add!(m!(a[4], b[6]), m!(a[5], b[5]))
                ),
                add!(
                    add!(m!(a[6], b[4]), m!(a[7], b[3])),
                    add!(m!(a[8], b[2]), simd.u64_shl::<TOP_SHIFT29>(q[2]))
                )
            ),
            add!(add!(m!(q[6], p4), m!(q[7], p3)), add!(m!(q[8], p2), carry))
        );
        out[1] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(
                    add!(m!(a[3], b[8]), m!(a[4], b[7])),
                    add!(m!(a[5], b[6]), m!(a[6], b[5]))
                ),
                add!(
                    add!(m!(a[7], b[4]), m!(a[8], b[3])),
                    add!(simd.u64_shl::<TOP_SHIFT29>(q[3]), m!(q[7], p4))
                )
            ),
            add!(m!(q[8], p3), carry)
        );
        out[2] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(m!(a[4], b[8]), m!(a[5], b[7])),
                add!(m!(a[6], b[6]), m!(a[7], b[5]))
            ),
            add!(
                add!(m!(a[8], b[4]), simd.u64_shl::<TOP_SHIFT29>(q[4])),
                add!(m!(q[8], p4), carry)
            )
        );
        out[3] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(m!(a[5], b[8]), m!(a[6], b[7])),
                add!(m!(a[7], b[6]), m!(a[8], b[5]))
            ),
            add!(simd.u64_shl::<TOP_SHIFT29>(q[5]), carry)
        );
        out[4] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(m!(a[6], b[8]), m!(a[7], b[7])),
                add!(m!(a[8], b[6]), simd.u64_shl::<TOP_SHIFT29>(q[6]))
            ),
            carry
        );
        out[5] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(m!(a[7], b[8]), m!(a[8], b[7])),
            add!(simd.u64_shl::<TOP_SHIFT29>(q[7]), carry)
        );
        out[6] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(m!(a[8], b[8]), simd.u64_shl::<TOP_SHIFT29>(q[8])),
            carry
        );
        out[7] = simd.u64_and(col, mask);
        out[8] = simd.u64_shr::<BITS29>(col);
        Self(out)
    }

    /// Lane-wise Montgomery square `a^2 * 2^-261 mod p`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn sqr<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        self,
        simd: S,
    ) -> Self {
        let p = const { pasta_limbs29(&[P0, P1, P2, P3]) };
        let mask = simd.u64_splat(MASK29);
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

        let mut q = [zero; L29];
        let mut out = [zero; L29];

        let col = m!(a[0], a[0]);
        q[0] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[0]));

        let col = add!(add!(m!(a[0], d[1]), m!(q[0], p1)), carry);
        q[1] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[1]));

        let col = add!(
            add!(
                add!(m!(a[0], d[2]), m!(a[1], a[1])),
                add!(m!(q[0], p2), m!(q[1], p1))
            ),
            carry
        );
        q[2] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[2]));

        let col = add!(
            add!(
                add!(m!(a[0], d[3]), m!(a[1], d[2])),
                add!(m!(q[0], p3), m!(q[1], p2))
            ),
            add!(m!(q[2], p1), carry)
        );
        q[3] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[3]));

        let col = add!(
            add!(
                add!(m!(a[0], d[4]), m!(a[1], d[3])),
                add!(m!(a[2], a[2]), m!(q[0], p4))
            ),
            add!(add!(m!(q[1], p3), m!(q[2], p2)), add!(m!(q[3], p1), carry))
        );
        q[4] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[4]));

        let col = add!(
            add!(
                add!(m!(a[0], d[5]), m!(a[1], d[4])),
                add!(m!(a[2], d[3]), m!(q[1], p4))
            ),
            add!(add!(m!(q[2], p3), m!(q[3], p2)), add!(m!(q[4], p1), carry))
        );
        q[5] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[5]));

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
        let carry = simd.u64_shr::<BITS29>(add!(col, q[6]));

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
        let carry = simd.u64_shr::<BITS29>(add!(col, q[7]));

        let col = add!(
            add!(
                add!(
                    add!(m!(a[0], d[8]), m!(a[1], d[7])),
                    add!(m!(a[2], d[6]), m!(a[3], d[5]))
                ),
                add!(
                    add!(m!(a[4], a[4]), simd.u64_shl::<TOP_SHIFT29>(q[0])),
                    add!(m!(q[4], p4), m!(q[5], p3))
                )
            ),
            add!(add!(m!(q[6], p2), m!(q[7], p1)), carry)
        );
        q[8] = simd.u64_and(simd.u64_sub(zero, col), mask);
        let carry = simd.u64_shr::<BITS29>(add!(col, q[8]));

        let col = add!(
            add!(
                add!(
                    add!(m!(a[1], d[8]), m!(a[2], d[7])),
                    add!(m!(a[3], d[6]), m!(a[4], d[5]))
                ),
                add!(
                    add!(simd.u64_shl::<TOP_SHIFT29>(q[1]), m!(q[5], p4)),
                    add!(m!(q[6], p3), m!(q[7], p2))
                )
            ),
            add!(m!(q[8], p1), carry)
        );
        out[0] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(
                    add!(m!(a[2], d[8]), m!(a[3], d[7])),
                    add!(m!(a[4], d[6]), m!(a[5], a[5]))
                ),
                add!(
                    add!(simd.u64_shl::<TOP_SHIFT29>(q[2]), m!(q[6], p4)),
                    add!(m!(q[7], p3), m!(q[8], p2))
                )
            ),
            carry
        );
        out[1] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(m!(a[3], d[8]), m!(a[4], d[7])),
                add!(m!(a[5], d[6]), simd.u64_shl::<TOP_SHIFT29>(q[3]))
            ),
            add!(add!(m!(q[7], p4), m!(q[8], p3)), carry)
        );
        out[2] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(
                add!(m!(a[4], d[8]), m!(a[5], d[7])),
                add!(m!(a[6], a[6]), simd.u64_shl::<TOP_SHIFT29>(q[4]))
            ),
            add!(m!(q[8], p4), carry)
        );
        out[3] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(m!(a[5], d[8]), m!(a[6], d[7])),
            add!(simd.u64_shl::<TOP_SHIFT29>(q[5]), carry)
        );
        out[4] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(m!(a[6], d[8]), m!(a[7], a[7])),
            add!(simd.u64_shl::<TOP_SHIFT29>(q[6]), carry)
        );
        out[5] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(m!(a[7], d[8]), simd.u64_shl::<TOP_SHIFT29>(q[7])),
            carry
        );
        out[6] = simd.u64_and(col, mask);
        let carry = simd.u64_shr::<BITS29>(col);

        let col = add!(
            add!(m!(a[8], a[8]), simd.u64_shl::<TOP_SHIFT29>(q[8])),
            carry
        );
        out[7] = simd.u64_and(col, mask);
        out[8] = simd.u64_shr::<BITS29>(col);
        Self(out)
    }

    /// Accumulates schoolbook product columns of `self * rhs` into `cols`.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(super) fn mac_cols(self, simd: S, rhs: Self, cols: &mut [S::U64; COLS29]) {
        let a = self.0;
        let b = rhs.0;
        let mut i = 0;
        while i < L29 {
            let mut j = 0;
            while j < L29 {
                cols[i + j] = simd.u64_add(cols[i + j], simd.u64_mul_lo32(a[i], b[j]));
                j += 1;
            }
            i += 1;
        }
    }

    /// Propagates carries across 17 product columns.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(super) fn carry_cols(simd: S, cols: &mut [S::U64; COLS29]) {
        let mask = simd.u64_splat(MASK29);
        let mut carry = simd.u64_shr::<BITS29>(cols[0]);
        cols[0] = simd.u64_and(cols[0], mask);
        let mut i = 1;
        while i < COLS29 - 1 {
            let v = simd.u64_add(cols[i], carry);
            cols[i] = simd.u64_and(v, mask);
            carry = simd.u64_shr::<BITS29>(v);
            i += 1;
        }
        cols[COLS29 - 1] = simd.u64_add(cols[COLS29 - 1], carry);
    }

    /// Montgomery-reduces 17 product columns (`X * 2^-261 mod p`).
    #[cfg(feature = "alloc")]
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn reduce_cols<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        simd: S,
        mut cols: [S::U64; COLS29],
    ) -> Self {
        let p = const { pasta_limbs29(&[P0, P1, P2, P3]) };
        let mask = simd.u64_splat(MASK29);
        let zero = simd.u64_splat(0);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p3 = simd.u64_splat(p[3]);
        let p4 = simd.u64_splat(p[4]);

        Self::carry_cols(simd, &mut cols);

        let mut i = 0;
        while i < L29 {
            let q = simd.u64_and(simd.u64_sub(zero, cols[i]), mask);
            let carry = simd.u64_shr::<BITS29>(simd.u64_add(cols[i], q));
            cols[i + 1] = simd.u64_add(simd.u64_add(cols[i + 1], carry), simd.u64_mul_lo32(q, p1));
            cols[i + 2] = simd.u64_add(cols[i + 2], simd.u64_mul_lo32(q, p2));
            cols[i + 3] = simd.u64_add(cols[i + 3], simd.u64_mul_lo32(q, p3));
            cols[i + 4] = simd.u64_add(cols[i + 4], simd.u64_mul_lo32(q, p4));
            cols[i + 8] = simd.u64_add(cols[i + 8], simd.u64_shl::<TOP_SHIFT29>(q));
            i += 1;
        }

        let mut out = [zero; L29];
        let mut carry = zero;
        let mut j = 0;
        while j < L29 - 1 {
            let v = simd.u64_add(cols[L29 + j], carry);
            out[j] = simd.u64_and(v, mask);
            carry = simd.u64_shr::<BITS29>(v);
            j += 1;
        }
        out[L29 - 1] = carry;
        Self(out)
    }
}

// =============================================================================
// Specialized 5x52-bit AVX-512IFMA (`X86V4C`) arithmetic (`Field52`)
// =============================================================================

/// Multi-lane field elements in radix 2^52 (`R_52 = 2^260`), limb-major across
/// `S::U64_LANES` (8 lanes on `X86V4C`).
#[derive(Clone, Copy)]
pub(super) struct Field52<S: X86V4C>(pub(super) [S::U64; L52]);

impl<S: X86V4C> Field52<S> {
    /// Broadcasts radix-2^52 limbs to all lanes.
    #[inline(always)]
    pub(super) fn splat(simd: S, limbs: [u64; L52]) -> Self {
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
    pub(super) fn splat_limbs(simd: S, x: &[u64; 4]) -> Self {
        Self::splat(simd, to52(x))
    }

    /// Converts word-major 4x64-bit vectors to radix 2^52.
    #[inline(always)]
    pub(super) fn from_words(simd: S, w: [S::U64; 4]) -> Self {
        let m = simd.u64_splat(MASK52);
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

    /// Converts normalized radix-2^52 lanes (`< 2^256`) to word-major 4x64-bit vectors.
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

    /// Loads up to `S::U64_LANES` elements (zero-padding unused lanes).
    #[inline(always)]
    pub(super) fn load_lanes(simd: S, lanes: &[[u64; 4]]) -> Self {
        Self::from_words(simd, load_words(simd, lanes))
    }

    /// Stores the first `out.len().min(S::U64_LANES)` lanes as 4x64-bit integers.
    #[inline(always)]
    pub(super) fn store_lanes(self, simd: S, out: &mut [[u64; 4]]) {
        store_words(simd, self.to_words(simd), out);
    }

    /// Propagates carries so limbs 0..4 are below `2^52`.
    #[inline(always)]
    pub(super) fn normalize(simd: S, mut v: [S::U64; L52]) -> Self {
        let mask = simd.u64_splat(MASK52);
        let mut i = 0;
        while i < L52 - 1 {
            let carry = simd.u64_shr::<BITS52>(v[i]);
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
                simd.u64_shl::<4>(v[0]),
                simd.u64_shl::<4>(v[1]),
                simd.u64_shl::<4>(v[2]),
                simd.u64_shl::<4>(v[3]),
                simd.u64_shl::<4>(v[4]),
            ],
        )
    }

    /// `32 * self`, normalized (valid for inputs `< 32p`, leaving all limbs `< 2^52`).
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(super) fn shl5(self, simd: S) -> Self {
        let v = self.0;
        Self::normalize(
            simd,
            [
                simd.u64_shl::<5>(v[0]),
                simd.u64_shl::<5>(v[1]),
                simd.u64_shl::<5>(v[2]),
                simd.u64_shl::<5>(v[3]),
                simd.u64_shl::<5>(v[4]),
            ],
        )
    }

    /// Normalized `self + rhs`.
    #[cfg_attr(not(any(test, feature = "alloc")), allow(dead_code))]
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

    /// Normalized `self + k - rhs`, for `k` from [`kp52`] dominating `rhs`.
    #[cfg_attr(not(any(test, feature = "alloc")), allow(dead_code))]
    #[inline(always)]
    pub(super) fn sub(self, simd: S, rhs: Self, k: &[u64; L52]) -> Self {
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
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn canonical<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        self,
        simd: S,
    ) -> Self {
        let p = const { pasta_limbs52(&[P0, P1, P2, P3]) };
        let v = self.0;
        let zero = simd.u64_splat(0);
        let p0 = simd.u64_splat(p[0]);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p4 = simd.u64_splat(p[4]);
        let q = simd.u64_shr::<TOP_SHIFT52>(v[4]);

        let d0 = simd.u64_madd52lo(zero, q, p0);
        let d1 = simd.u64_madd52lo(simd.u64_madd52hi(zero, q, p0), q, p1);
        let d2 = simd.u64_madd52lo(simd.u64_madd52hi(zero, q, p1), q, p2);
        let d4 = simd.u64_shl::<TOP_SHIFT52>(q);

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

    /// Divides a canonical `[0, p)` value by `2` modulo `p`, returning a
    /// canonical `[0, p)` value.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(super) fn halve_canonical<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        self,
        simd: S,
    ) -> Self {
        let p = const { pasta_limbs52(&[P0, P1, P2, P3]) };
        let zero = simd.u64_splat(0);
        let one = simd.u64_splat(1);
        let odd = simd.u64_sub(zero, simd.u64_and(self.0[0], one));
        let u = Self::normalize(
            simd,
            [
                simd.u64_add(self.0[0], simd.u64_and(odd, simd.u64_splat(p[0]))),
                simd.u64_add(self.0[1], simd.u64_and(odd, simd.u64_splat(p[1]))),
                simd.u64_add(self.0[2], simd.u64_and(odd, simd.u64_splat(p[2]))),
                self.0[3],
                simd.u64_add(self.0[4], simd.u64_and(odd, simd.u64_splat(p[4]))),
            ],
        )
        .0;
        Self([
            simd.u64_or(
                simd.u64_shr::<1>(u[0]),
                simd.u64_shl::<51>(simd.u64_and(u[1], one)),
            ),
            simd.u64_or(
                simd.u64_shr::<1>(u[1]),
                simd.u64_shl::<51>(simd.u64_and(u[2], one)),
            ),
            simd.u64_or(
                simd.u64_shr::<1>(u[2]),
                simd.u64_shl::<51>(simd.u64_and(u[3], one)),
            ),
            simd.u64_or(
                simd.u64_shr::<1>(u[3]),
                simd.u64_shl::<51>(simd.u64_and(u[4], one)),
            ),
            simd.u64_shr::<1>(u[4]),
        ])
    }

    /// Lane-wise CIOS Montgomery product `a * b * 2^-260 mod p` using
    /// AVX-512IFMA `u64_madd52lo`/`u64_madd52hi`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn mul<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        self,
        simd: S,
        rhs: Self,
    ) -> Self {
        let p = const { pasta_limbs52(&[P0, P1, P2, P3]) };
        let mu = simd.u64_splat(const { montgomery_inv52(&[P0, P1, P2, P3]) });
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
        while i < L52 {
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
            t1 = simd.u64_add(t1, simd.u64_shr::<BITS52>(t0));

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

    /// Lane-wise symmetric Montgomery square `a^2 * 2^-260 mod p` using
    /// AVX-512IFMA `u64_madd52lo`/`u64_madd52hi`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn sqr<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        self,
        simd: S,
    ) -> Self {
        let a = self.0;
        let zero = simd.u64_splat(0);
        let mut c = [zero; COLS52];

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

        Self::reduce_cols::<P0, P1, P2, P3>(simd, c)
    }

    /// Accumulates `self * rhs` into 10 radix-2^52 product columns.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(super) fn mac_cols(self, simd: S, rhs: Self, cols: &mut [S::U64; COLS52]) {
        let a = self.0;
        let b = rhs.0;
        let mut i = 0;
        while i < L52 {
            let bi = b[i];
            let mut j = 0;
            while j < L52 {
                cols[i + j] = simd.u64_madd52lo(cols[i + j], a[j], bi);
                cols[i + j + 1] = simd.u64_madd52hi(cols[i + j + 1], a[j], bi);
                j += 1;
            }
            i += 1;
        }
    }

    /// Montgomery-reduces 10 radix-2^52 product columns (`X * 2^-260 mod p`).
    #[cfg_attr(not(debug_assertions), inline(always))]
    #[cfg_attr(debug_assertions, inline)]
    pub(super) fn reduce_cols<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        simd: S,
        mut c: [S::U64; COLS52],
    ) -> Self {
        let p = const { pasta_limbs52(&[P0, P1, P2, P3]) };
        let mu = simd.u64_splat(const { montgomery_inv52(&[P0, P1, P2, P3]) });
        let zero = simd.u64_splat(0);
        let p0 = simd.u64_splat(p[0]);
        let p1 = simd.u64_splat(p[1]);
        let p2 = simd.u64_splat(p[2]);
        let p4 = simd.u64_splat(p[4]);

        let mut i = 0;
        while i < L52 {
            let q = simd.u64_madd52lo(zero, c[i], mu);
            c[i] = simd.u64_madd52lo(c[i], q, p0);
            c[i + 1] = simd.u64_add(c[i + 1], simd.u64_shr::<BITS52>(c[i]));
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

// =============================================================================
// Register-level leaf `Operation`s (`mul_mont_vec` & `sqr_mont_vec`)
// =============================================================================

/// Register-level leaf [`Operation`] computing canonical lane-wise scalar
/// Montgomery multiplication `a * b * 2^-256 mod p`, specializing `X86V4C` to
/// 5x52-bit AVX-512IFMA.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn mul_mont_vec<const P0: u64, const P1: u64, const P2: u64, const P3: u64, S: Simd>(
    a: [S::U64; 4],
    b: [S::U64; 4],
) -> impl Operation<S, Output = [S::U64; 4]> {
    struct MulMontVec<const P0: u64, const P1: u64, const P2: u64, const P3: u64, S: Simd>(
        [S::U64; 4],
        [S::U64; 4],
    );

    impl<const P0: u64, const P1: u64, const P2: u64, const P3: u64, S: Simd> Operation<S>
        for MulMontVec<P0, P1, P2, P3, S>
    {
        type Output = [S::U64; 4];

        #[inline(always)]
        fn portable(self, simd: S) -> [S::U64; 4] {
            let a = Field29::from_words(simd, self.0);
            let b = Field29::from_words(simd, self.1).shl5(simd);
            a.mul::<P0, P1, P2, P3>(simd, b)
                .canonical::<P0, P1, P2, P3>(simd)
                .to_words(simd)
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> [S::U64; 4]
        where
            S: X86V4C,
        {
            let a = Field52::from_words(simd, self.0);
            let b = Field52::from_words(simd, self.1).shl4(simd);
            a.mul::<P0, P1, P2, P3>(simd, b)
                .canonical::<P0, P1, P2, P3>(simd)
                .to_words(simd)
        }
    }

    MulMontVec::<P0, P1, P2, P3, S>(a, b)
}

/// Register-level leaf [`Operation`] computing canonical lane-wise scalar
/// Montgomery squaring `a^2 * 2^-256 mod p`, specializing `X86V4C` to 5x52-bit
/// AVX-512IFMA.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn sqr_mont_vec<const P0: u64, const P1: u64, const P2: u64, const P3: u64, S: Simd>(
    a: [S::U64; 4],
) -> impl Operation<S, Output = [S::U64; 4]> {
    struct SqrMontVec<const P0: u64, const P1: u64, const P2: u64, const P3: u64, S: Simd>(
        [S::U64; 4],
    );

    impl<const P0: u64, const P1: u64, const P2: u64, const P3: u64, S: Simd> Operation<S>
        for SqrMontVec<P0, P1, P2, P3, S>
    {
        type Output = [S::U64; 4];

        #[inline(always)]
        fn portable(self, simd: S) -> [S::U64; 4] {
            const {
                let _ = pasta_limbs29(&[P0, P1, P2, P3]);
            }
            let r = const { montgomery_r(&[P0, P1, P2, P3]) };
            let c_in = Field29::splat_limbs(
                simd,
                &const { scale_pow2_mod(montgomery_r(&[P0, P1, P2, P3]), &[P0, P1, P2, P3], 10) },
            );
            let c_out = Field29::splat_limbs(simd, &r);
            let a = Field29::from_words(simd, self.0).mul::<P0, P1, P2, P3>(simd, c_in);
            a.sqr::<P0, P1, P2, P3>(simd)
                .mul::<P0, P1, P2, P3>(simd, c_out)
                .canonical::<P0, P1, P2, P3>(simd)
                .to_words(simd)
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> [S::U64; 4]
        where
            S: X86V4C,
        {
            let r = const { montgomery_r(&[P0, P1, P2, P3]) };
            let c_in = Field52::splat_limbs(
                simd,
                &const { scale_pow2_mod(montgomery_r(&[P0, P1, P2, P3]), &[P0, P1, P2, P3], 8) },
            );
            let c_out = Field52::splat_limbs(simd, &r);
            let a = Field52::from_words(simd, self.0).mul::<P0, P1, P2, P3>(simd, c_in);
            a.sqr::<P0, P1, P2, P3>(simd)
                .mul::<P0, P1, P2, P3>(simd, c_out)
                .canonical::<P0, P1, P2, P3>(simd)
                .to_words(simd)
        }
    }

    SqrMontVec::<P0, P1, P2, P3, S>(a)
}

// =============================================================================
// Dispatched multi-lane square-root exponentiation chain
// =============================================================================

/// Evaluates the square-root exponentiation chain for `N` field elements,
/// returning canonical `[uv, x0, x1, x2, x3]`.
#[cfg_attr(not(any(test, feature = "sqrt-table")), allow(dead_code))]
#[derive(Clone, Copy)]
pub(super) struct SqrtChainOp<
    'a,
    const P0: u64,
    const P1: u64,
    const P2: u64,
    const P3: u64,
    const N: usize,
> {
    pub(super) u: &'a [[u64; 4]; N],
    pub(super) c_in: &'a [u64; 4],
    pub(super) c_out: &'a [u64; 4],
    pub(super) steps: &'a [(u32, u32)],
    pub(super) final_squarings: u32,
}

impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64, const N: usize>
    Operation<S> for SqrtChainOp<'_, P0, P1, P2, P3, N>
{
    type Output = [[[u64; 4]; N]; 5];

    #[inline(always)]
    fn portable(self, simd: S) -> [[[u64; 4]; N]; 5] {
        let w = S::U64_LANES;
        let c_in = Field29::splat_limbs(simd, self.c_in);
        let c_out = Field29::splat_limbs(simd, self.c_out);
        let mut out = [[[0u64; 4]; N]; 5];

        #[inline(always)]
        fn sqr_n<
            S: Simd,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const G: usize,
        >(
            simd: S,
            mut t: [Field29<S>; G],
            n: u32,
        ) -> [Field29<S>; G] {
            for _ in 0..n {
                let mut g = 0;
                while g < G {
                    t[g] = t[g].sqr::<P0, P1, P2, P3>(simd);
                    g += 1;
                }
            }
            t
        }

        #[inline(always)]
        fn mul_g<
            S: Simd,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const G: usize,
        >(
            simd: S,
            mut a: [Field29<S>; G],
            b: [Field29<S>; G],
        ) -> [Field29<S>; G] {
            let mut g = 0;
            while g < G {
                a[g] = a[g].mul::<P0, P1, P2, P3>(simd, b[g]);
                g += 1;
            }
            a
        }

        #[inline(always)]
        fn run_group<
            S: Simd,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const G: usize,
        >(
            simd: S,
            x: [Field29<S>; G],
            steps: &[(u32, u32)],
            final_squarings: u32,
        ) -> [[Field29<S>; G]; 5] {
            let x2 = sqr_n::<S, P0, P1, P2, P3, G>(simd, x, 1);
            let x3 = mul_g::<S, P0, P1, P2, P3, G>(simd, x2, x);
            let x7 =
                mul_g::<S, P0, P1, P2, P3, G>(simd, sqr_n::<S, P0, P1, P2, P3, G>(simd, x3, 1), x);
            let x9 = mul_g::<S, P0, P1, P2, P3, G>(simd, x7, x2);
            let x11 = mul_g::<S, P0, P1, P2, P3, G>(simd, x9, x2);
            let x13 = mul_g::<S, P0, P1, P2, P3, G>(simd, x11, x2);
            let mut acc = x;
            for &(n, e) in steps {
                let by = match e {
                    1 => x,
                    3 => x3,
                    7 => x7,
                    9 => x9,
                    11 => x11,
                    13 => x13,
                    _ => unreachable!("unsupported addition-chain power"),
                };
                acc = mul_g::<S, P0, P1, P2, P3, G>(
                    simd,
                    sqr_n::<S, P0, P1, P2, P3, G>(simd, acc, n),
                    by,
                );
            }
            let v = sqr_n::<S, P0, P1, P2, P3, G>(simd, acc, final_squarings);
            let uv = mul_g::<S, P0, P1, P2, P3, G>(simd, x, v);
            let p3 = mul_g::<S, P0, P1, P2, P3, G>(simd, uv, v);
            let p2 = sqr_n::<S, P0, P1, P2, P3, G>(simd, p3, 8);
            let p1 = sqr_n::<S, P0, P1, P2, P3, G>(simd, p2, 8);
            let p0 = sqr_n::<S, P0, P1, P2, P3, G>(simd, p1, 8);
            [uv, p0, p1, p2, p3]
        }

        let mut offset = 0;
        while offset + w < N {
            let take1 = (N - offset - w).min(w);
            let x0 = Field29::load_lanes(simd, &self.u[offset..offset + w])
                .mul::<P0, P1, P2, P3>(simd, c_in);
            let x1 = Field29::load_lanes(simd, &self.u[offset + w..offset + w + take1])
                .mul::<P0, P1, P2, P3>(simd, c_in);
            let res =
                run_group::<S, P0, P1, P2, P3, 2>(simd, [x0, x1], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                vals[0]
                    .mul::<P0, P1, P2, P3>(simd, c_out)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut slot[offset..offset + w]);
                vals[1]
                    .mul::<P0, P1, P2, P3>(simd, c_out)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut slot[offset + w..offset + w + take1]);
            }
            offset += w + take1;
        }
        while offset < N {
            let take = (N - offset).min(w);
            let x0 = Field29::load_lanes(simd, &self.u[offset..offset + take])
                .mul::<P0, P1, P2, P3>(simd, c_in);
            let res =
                run_group::<S, P0, P1, P2, P3, 1>(simd, [x0], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                vals[0]
                    .mul::<P0, P1, P2, P3>(simd, c_out)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut slot[offset..offset + take]);
            }
            offset += take;
        }
        out
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S) -> [[[u64; 4]; N]; 5]
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        // `c_out` is `2^256 mod p`; `2^264 mod p = 2^8 * c_out mod p` moves
        // scalar Montgomery values into the `R_52 = 2^260` domain.
        let c_in52 = Field52::splat_limbs(simd, &scale_pow2_mod(*self.c_out, &[P0, P1, P2, P3], 8));
        let c_out = Field52::splat_limbs(simd, self.c_out);
        let mut out = [[[0u64; 4]; N]; 5];

        #[inline(always)]
        fn sqr_n<
            S: X86V4C,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const G: usize,
        >(
            simd: S,
            mut t: [Field52<S>; G],
            n: u32,
        ) -> [Field52<S>; G] {
            for _ in 0..n {
                let mut g = 0;
                while g < G {
                    t[g] = t[g].sqr::<P0, P1, P2, P3>(simd);
                    g += 1;
                }
            }
            t
        }

        #[inline(always)]
        fn mul_g<
            S: X86V4C,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const G: usize,
        >(
            simd: S,
            mut a: [Field52<S>; G],
            b: [Field52<S>; G],
        ) -> [Field52<S>; G] {
            let mut g = 0;
            while g < G {
                a[g] = a[g].mul::<P0, P1, P2, P3>(simd, b[g]);
                g += 1;
            }
            a
        }

        #[inline(always)]
        fn run_group<
            S: X86V4C,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const G: usize,
        >(
            simd: S,
            x: [Field52<S>; G],
            steps: &[(u32, u32)],
            final_squarings: u32,
        ) -> [[Field52<S>; G]; 5] {
            let x2 = sqr_n::<S, P0, P1, P2, P3, G>(simd, x, 1);
            let x3 = mul_g::<S, P0, P1, P2, P3, G>(simd, x2, x);
            let x7 =
                mul_g::<S, P0, P1, P2, P3, G>(simd, sqr_n::<S, P0, P1, P2, P3, G>(simd, x3, 1), x);
            let x9 = mul_g::<S, P0, P1, P2, P3, G>(simd, x7, x2);
            let x11 = mul_g::<S, P0, P1, P2, P3, G>(simd, x9, x2);
            let x13 = mul_g::<S, P0, P1, P2, P3, G>(simd, x11, x2);
            let mut acc = x;
            for &(n, e) in steps {
                let by = match e {
                    1 => x,
                    3 => x3,
                    7 => x7,
                    9 => x9,
                    11 => x11,
                    13 => x13,
                    _ => unreachable!("unsupported addition-chain power"),
                };
                acc = mul_g::<S, P0, P1, P2, P3, G>(
                    simd,
                    sqr_n::<S, P0, P1, P2, P3, G>(simd, acc, n),
                    by,
                );
            }
            let v = sqr_n::<S, P0, P1, P2, P3, G>(simd, acc, final_squarings);
            let uv = mul_g::<S, P0, P1, P2, P3, G>(simd, x, v);
            let p3 = mul_g::<S, P0, P1, P2, P3, G>(simd, uv, v);
            let p2 = sqr_n::<S, P0, P1, P2, P3, G>(simd, p3, 8);
            let p1 = sqr_n::<S, P0, P1, P2, P3, G>(simd, p2, 8);
            let p0 = sqr_n::<S, P0, P1, P2, P3, G>(simd, p1, 8);
            [uv, p0, p1, p2, p3]
        }

        let mut offset = 0;
        while offset + w < N {
            let take1 = (N - offset - w).min(w);
            let x0 = Field52::load_lanes(simd, &self.u[offset..offset + w])
                .mul::<P0, P1, P2, P3>(simd, c_in52);
            let x1 = Field52::load_lanes(simd, &self.u[offset + w..offset + w + take1])
                .mul::<P0, P1, P2, P3>(simd, c_in52);
            let res =
                run_group::<S, P0, P1, P2, P3, 2>(simd, [x0, x1], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                vals[0]
                    .mul::<P0, P1, P2, P3>(simd, c_out)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut slot[offset..offset + w]);
                vals[1]
                    .mul::<P0, P1, P2, P3>(simd, c_out)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut slot[offset + w..offset + w + take1]);
            }
            offset += w + take1;
        }
        while offset < N {
            let take = (N - offset).min(w);
            let x0 = Field52::load_lanes(simd, &self.u[offset..offset + take])
                .mul::<P0, P1, P2, P3>(simd, c_in52);
            let res =
                run_group::<S, P0, P1, P2, P3, 1>(simd, [x0], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                vals[0]
                    .mul::<P0, P1, P2, P3>(simd, c_out)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut slot[offset..offset + take]);
            }
            offset += take;
        }
        out
    }
}

/// Dispatches [`SqrtChainOp`] on the fastest available SIMD backend.
#[cfg_attr(not(any(test, feature = "sqrt-table")), allow(dead_code))]
#[inline]
pub(crate) fn sqrt_chain_n<
    const P0: u64,
    const P1: u64,
    const P2: u64,
    const P3: u64,
    const N: usize,
>(
    u: &[[u64; 4]; N],
    c_in: &[u64; 4],
    c_out: &[u64; 4],
    steps: &[(u32, u32)],
    final_squarings: u32,
) -> [[[u64; 4]; N]; 5] {
    zakura_simd::dispatch(SqrtChainOp::<P0, P1, P2, P3, N> {
        u,
        c_in,
        c_out,
        steps,
        final_squarings,
    })
}

/// Dispatches the `Fp` square-root exponentiation chain on `N` elements.
#[cfg(feature = "sqrt-table")]
#[inline]
pub(crate) fn sqrt_chain_fp<const N: usize>(u: &[[u64; 4]; N]) -> [[[u64; 4]; N]; 5] {
    let r = const { montgomery_r(&PALLAS_MODULUS) };
    let c_in = const { scale_pow2_mod(montgomery_r(&PALLAS_MODULUS), &PALLAS_MODULUS, 10) };
    sqrt_chain_n::<
        { PALLAS_MODULUS[0] },
        { PALLAS_MODULUS[1] },
        { PALLAS_MODULUS[2] },
        { PALLAS_MODULUS[3] },
        N,
    >(u, &c_in, &r, FP_SQRT_STEPS, 1)
}

/// Dispatches the `Fq` square-root exponentiation chain on `N` elements.
#[cfg(feature = "sqrt-table")]
#[inline]
pub(crate) fn sqrt_chain_fq<const N: usize>(u: &[[u64; 4]; N]) -> [[[u64; 4]; N]; 5] {
    let r = const { montgomery_r(&VESTA_MODULUS) };
    let c_in = const { scale_pow2_mod(montgomery_r(&VESTA_MODULUS), &VESTA_MODULUS, 10) };
    sqrt_chain_n::<
        { VESTA_MODULUS[0] },
        { VESTA_MODULUS[1] },
        { VESTA_MODULUS[2] },
        { VESTA_MODULUS[3] },
        N,
    >(u, &c_in, &r, FQ_SQRT_STEPS, 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fp, Fq};
    use ff::Field;
    use rand::SeedableRng;
    use rand_xorshift::XorShiftRng;
    use std::{vec, vec::Vec};
    use zakura_simd::{check_consistent, check_dispatch};

    #[derive(Clone, Copy)]
    struct LeafMulSlice<'a, const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        &'a [[u64; 4]],
        &'a [[u64; 4]],
    );

    impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64> Operation<S>
        for LeafMulSlice<'_, P0, P1, P2, P3>
    {
        type Output = Vec<[u64; 4]>;

        fn portable(self, simd: S) -> Vec<[u64; 4]> {
            let w = S::U64_LANES;
            let mut out = vec![[0u64; 4]; self.0.len()];
            let mut offset = 0;
            while offset < self.0.len() {
                let take = (self.0.len() - offset).min(w);
                let va = load_words(simd, &self.0[offset..offset + take]);
                let vb = load_words(simd, &self.1[offset..offset + take]);
                let vr = simd.execute(mul_mont_vec::<P0, P1, P2, P3, S>(va, vb));
                store_words(simd, vr, &mut out[offset..offset + take]);
                offset += take;
            }
            out
        }
    }

    #[derive(Clone, Copy)]
    struct LeafSqrSlice<'a, const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        &'a [[u64; 4]],
    );

    impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64> Operation<S>
        for LeafSqrSlice<'_, P0, P1, P2, P3>
    {
        type Output = Vec<[u64; 4]>;

        fn portable(self, simd: S) -> Vec<[u64; 4]> {
            let w = S::U64_LANES;
            let mut out = vec![[0u64; 4]; self.0.len()];
            let mut offset = 0;
            while offset < self.0.len() {
                let take = (self.0.len() - offset).min(w);
                let va = load_words(simd, &self.0[offset..offset + take]);
                let vr = simd.execute(sqr_mont_vec::<P0, P1, P2, P3, S>(va));
                store_words(simd, vr, &mut out[offset..offset + take]);
                offset += take;
            }
            out
        }
    }

    #[test]
    fn leaf_mul_and_sqr_match_scalar_across_all_backends() {
        let mut rng = XorShiftRng::from_seed([0x5a; 16]);
        let fp_a: Vec<Fp> = (0..33)
            .map(|i| match i {
                0 => Fp::ZERO,
                1 => Fp::ONE,
                2 => -Fp::ONE,
                _ => Fp::random(&mut rng),
            })
            .collect();
        let fp_b: Vec<Fp> = (0..33).map(|_| Fp::random(&mut rng)).collect();
        let a_limbs: Vec<[u64; 4]> = fp_a.iter().map(|x| x.0).collect();
        let b_limbs: Vec<[u64; 4]> = fp_b.iter().map(|x| x.0).collect();

        for len in [1, 2, 3, 4, 7, 8, 9, 16, 17, 33] {
            let got_mul = check_dispatch(LeafMulSlice::<
                { PALLAS_MODULUS[0] },
                { PALLAS_MODULUS[1] },
                { PALLAS_MODULUS[2] },
                { PALLAS_MODULUS[3] },
            >(&a_limbs[..len], &b_limbs[..len]));
            let got_sqr = check_dispatch(LeafSqrSlice::<
                { PALLAS_MODULUS[0] },
                { PALLAS_MODULUS[1] },
                { PALLAS_MODULUS[2] },
                { PALLAS_MODULUS[3] },
            >(&a_limbs[..len]));
            for i in 0..len {
                assert_eq!(got_mul[i], (fp_a[i] * fp_b[i]).0);
                assert_eq!(got_sqr[i], fp_a[i].square().0);
            }
        }

        let fq_a: Vec<Fq> = (0..33)
            .map(|i| match i {
                0 => Fq::ZERO,
                1 => Fq::ONE,
                2 => -Fq::ONE,
                _ => Fq::random(&mut rng),
            })
            .collect();
        let fq_b: Vec<Fq> = (0..33).map(|_| Fq::random(&mut rng)).collect();
        let a_limbs: Vec<[u64; 4]> = fq_a.iter().map(|x| x.0).collect();
        let b_limbs: Vec<[u64; 4]> = fq_b.iter().map(|x| x.0).collect();
        for len in [1, 2, 4, 8, 17, 33] {
            let got_mul = check_dispatch(LeafMulSlice::<
                { VESTA_MODULUS[0] },
                { VESTA_MODULUS[1] },
                { VESTA_MODULUS[2] },
                { VESTA_MODULUS[3] },
            >(&a_limbs[..len], &b_limbs[..len]));
            let got_sqr = check_dispatch(LeafSqrSlice::<
                { VESTA_MODULUS[0] },
                { VESTA_MODULUS[1] },
                { VESTA_MODULUS[2] },
                { VESTA_MODULUS[3] },
            >(&a_limbs[..len]));
            for i in 0..len {
                assert_eq!(got_mul[i], (fq_a[i] * fq_b[i]).0);
                assert_eq!(got_sqr[i], fq_a[i].square().0);
            }
        }
    }

    #[cfg(feature = "sqrt-table")]
    #[test]
    fn sqrt_chain_matches_scalar_across_all_backends() {
        use super::super::fields::SqrtTableHelpers;

        let mut rng = XorShiftRng::from_seed([0x3c; 16]);
        let fp_vals: [Fp; 8] = core::array::from_fn(|i| match i {
            0 => Fp::ZERO,
            1 => Fp::ONE,
            2 => -Fp::ONE,
            _ => Fp::random(&mut rng),
        });
        let fp_limbs = fp_vals.map(|v| v.0);
        let r_p = montgomery_r(&PALLAS_MODULUS);
        let c_in_p = scale_pow2_mod(r_p, &PALLAS_MODULUS, 10);
        let op_p = SqrtChainOp::<
            { PALLAS_MODULUS[0] },
            { PALLAS_MODULUS[1] },
            { PALLAS_MODULUS[2] },
            { PALLAS_MODULUS[3] },
            8,
        > {
            u: &fp_limbs,
            c_in: &c_in_p,
            c_out: &r_p,
            steps: FP_SQRT_STEPS,
            final_squarings: 1,
        };
        check_consistent(|| op_p);
        let got_p = check_dispatch(op_p);
        for k in 0..8 {
            let v = fp_vals[k].pow_by_t_minus1_over2();
            let uv = fp_vals[k] * v;
            let x3 = uv * v;
            let x2 = x3.sqr_n(8);
            let x1 = x2.sqr_n(8);
            let x0 = x1.sqr_n(8);
            assert_eq!(got_p[0][k], uv.0);
            assert_eq!(got_p[1][k], x0.0);
            assert_eq!(got_p[2][k], x1.0);
            assert_eq!(got_p[3][k], x2.0);
            assert_eq!(got_p[4][k], x3.0);
        }

        let fq_vals: [Fq; 8] = core::array::from_fn(|i| match i {
            0 => Fq::ZERO,
            1 => Fq::ONE,
            2 => -Fq::ONE,
            _ => Fq::random(&mut rng),
        });
        let fq_limbs = fq_vals.map(|v| v.0);
        let r_q = montgomery_r(&VESTA_MODULUS);
        let c_in_q = scale_pow2_mod(r_q, &VESTA_MODULUS, 10);
        let op_q = SqrtChainOp::<
            { VESTA_MODULUS[0] },
            { VESTA_MODULUS[1] },
            { VESTA_MODULUS[2] },
            { VESTA_MODULUS[3] },
            8,
        > {
            u: &fq_limbs,
            c_in: &c_in_q,
            c_out: &r_q,
            steps: FQ_SQRT_STEPS,
            final_squarings: 4,
        };
        check_consistent(|| op_q);
        let got_q = check_dispatch(op_q);
        for k in 0..8 {
            let v = fq_vals[k].pow_by_t_minus1_over2();
            let uv = fq_vals[k] * v;
            let x3 = uv * v;
            let x2 = x3.sqr_n(8);
            let x1 = x2.sqr_n(8);
            let x0 = x1.sqr_n(8);
            assert_eq!(got_q[0][k], uv.0);
            assert_eq!(got_q[1][k], x0.0);
            assert_eq!(got_q[2][k], x1.0);
            assert_eq!(got_q[3][k], x2.0);
            assert_eq!(got_q[4][k], x3.0);
        }
    }
}
