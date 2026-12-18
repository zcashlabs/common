//! Zero-`unsafe`, cross-platform multi-lane Pasta field arithmetic via
//! [`zakura_simd`].
//!
//! - Portable path ([`field29`]): radix-2^29 Montgomery arithmetic (`R' = 2^261`)
//!   running across `S::U64_LANES` (1 lane on `EmulatedScalar`, 2 on `Neon`/`ArmV9`,
//!   4 on `X86V3`/AVX2, 8 on `X86V4C`).
//! - Specialized `X86V4C` path ([`field52`]): 5x52-bit AVX-512IFMA
//!   (`u64_madd52lo`/`u64_madd52hi`, `R_52 = 2^260`) running 8 Pasta field lanes
//!   per 512-bit vector.

#![forbid(unsafe_code)]

mod field29;
mod field52;
mod kernels;

#[cfg(test)]
mod tests;

use core::marker::PhantomData;

use zakura_simd::{Operation, Simd, X86V4C};

use crate::field::pasta::PrimeModulus;

#[cfg(feature = "sqrt-table-large")]
pub(crate) use kernels::sqrt_power_chain;
pub(crate) use kernels::{
    CHORD_MAX_LANES, CHORD_MIN_PAIRS, ChordOperands, ChordStorage, SqrtChain, affine_ladder_double,
    affine_ladder_fused_pass1, affine_ladder_fused_pass2, butterfly_slice, chord_inverse_scale,
    chord_level, fold_weighted_lanes, pow_sqrt_chain,
};

pub(super) type Limbs = [u64; 4];

/// Maximum `S::U64_LANES` across all `zakura_simd` backends (`X86V4C` = 8).
pub(super) const MAX_LANES: usize = 8;

/// Returns `true` when the running CPU supports a wide (`>= 4` `u64` lanes)
/// native SIMD backend (`NativeX86V4C` or `NativeX86V3`).
///
/// 9x29-bit radix-2^29 Montgomery arithmetic (`Field29`) performs 162
/// 32x32->64 multiplies per vector and is slower than 4x64-bit scalar
/// `MUL`/`UMULH` when `U64_LANES < 4` (e.g., 128-bit 2-lane NEON or scalar).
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

/// Returns `true` when the running CPU supports 512-bit AVX-512IFMA
/// (`NativeX86V4C`, 8-lane `Field52`).
///
/// Used by deferred-product kernels (such as `fold_weighted`) where 4x64-bit
/// scalar `ProductSum` (`MULX`/`ADCX`/`ADOX`) outperforms 4-lane radix-2^29
/// `Field29` on AVX2, while 8-lane 5x52-bit `vpmadd52` outperforms scalar.
#[inline]
pub(crate) fn has_avx512_ifma() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        zakura_simd::native::NativeX86V4C::new().is_some()
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        false
    }
}

/// `2 * x mod p` for canonical `x < p`.
pub(super) const fn double_mod(x: &Limbs, p: &Limbs) -> Limbs {
    // Both Pasta moduli are below 2^255, so `2 * x` fits four 64-bit limbs.
    let mut doubled = [0u64; 4];
    let mut difference = [0u64; 4];
    let (mut carry, mut borrow) = (0u64, false);
    let mut i = 0;
    while i < 4 {
        doubled[i] = (x[i] << 1) | carry;
        carry = x[i] >> 63;
        let (low, first) = doubled[i].overflowing_sub(p[i]);
        let (low, second) = low.overflowing_sub(borrow as u64);
        difference[i] = low;
        borrow = first || second;
        i += 1;
    }
    assert!(carry == 0);
    if borrow { doubled } else { difference }
}

/// Loads up to `S::U64_LANES` 4x64-bit integers into word-major SIMD vectors,
/// zero-padding unused lanes.
#[inline(always)]
pub(super) fn load_words<S: Simd>(simd: S, lanes: &[Limbs]) -> [S::U64; 4] {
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
pub(super) fn store_words<S: Simd>(simd: S, words: [S::U64; 4], out: &mut [Limbs]) {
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

/// Register-level leaf [`Operation`] computing canonical lane-wise scalar
/// Montgomery multiplication `a * b * 2^-256 mod p` on word-major vectors
/// (`[S::U64; 4]`), specializing `X86V4C` to 5x52-bit AVX-512IFMA.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn mul_mont_vec<M: PrimeModulus, S: Simd>(
    a: [S::U64; 4],
    b: [S::U64; 4],
) -> impl Operation<S, Output = [S::U64; 4]> {
    struct MulMontVec<M: PrimeModulus, S: Simd>([S::U64; 4], [S::U64; 4], PhantomData<M>);

    impl<M: PrimeModulus, S: Simd> Operation<S> for MulMontVec<M, S> {
        type Output = [S::U64; 4];

        #[inline(always)]
        fn portable(self, simd: S) -> [S::U64; 4] {
            let a = field29::Field29::from_words(simd, self.0);
            let b = field29::Field29::from_words(simd, self.1).shl5(simd);
            a.mul::<M>(simd, b).canonical::<M>(simd).to_words(simd)
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> [S::U64; 4]
        where
            S: X86V4C,
        {
            let a = field52::Field52::from_words(simd, self.0);
            let b = field52::Field52::from_words(simd, self.1).shl4(simd);
            a.mul::<M>(simd, b).canonical::<M>(simd).to_words(simd)
        }
    }

    MulMontVec(a, b, PhantomData::<M>)
}

/// Register-level leaf [`Operation`] computing canonical lane-wise scalar
/// Montgomery squaring `a^2 * 2^-256 mod p` on word-major vectors
/// (`[S::U64; 4]`), specializing `X86V4C` to 5x52-bit AVX-512IFMA.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn sqr_mont_vec<M: PrimeModulus, S: Simd>(
    a: [S::U64; 4],
) -> impl Operation<S, Output = [S::U64; 4]> {
    struct SqrMontVec<M: PrimeModulus, S: Simd>([S::U64; 4], PhantomData<M>);

    impl<M: PrimeModulus, S: Simd> Operation<S> for SqrMontVec<M, S> {
        type Output = [S::U64; 4];

        #[inline(always)]
        fn portable(self, simd: S) -> [S::U64; 4] {
            let c_in = field29::Field29::splat_limbs(simd, &const { field29::entry_factor::<M>() });
            let c_out = field29::Field29::splat_limbs(simd, &M::R);
            let a = field29::Field29::from_words(simd, self.0).mul::<M>(simd, c_in);
            a.sqr::<M>(simd)
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .to_words(simd)
        }

        #[inline(always)]
        fn x86_v4c(self, simd: S) -> [S::U64; 4]
        where
            S: X86V4C,
        {
            let c_in = field52::Field52::splat_limbs(simd, &const { field52::entry_factor::<M>() });
            let c_out = field52::Field52::splat_limbs(simd, &M::R);
            let a = field52::Field52::from_words(simd, self.0).mul::<M>(simd, c_in);
            a.sqr::<M>(simd)
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .to_words(simd)
        }
    }

    SqrMontVec(a, PhantomData::<M>)
}
