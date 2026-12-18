//! Dispatched multi-lane Pasta field kernels for `udon`.
//!
//! Each kernel is a `zakura_simd::Operation` whose `portable` path runs in
//! radix-2^29 ([`Field29`]) across `S::U64_LANES` (1, 2, 4, or 8 lanes) and
//! whose `x86_v4c` path runs in 5x52-bit AVX-512IFMA ([`Field52`]) across 8
//! lanes. Every kernel canonicalizes its outputs to `[0, p)` at exit so all
//! backends produce bit-for-bit identical results.

use core::marker::PhantomData;

use bento::addchain::AdditionChain;
use zakura_simd::{Operation, Simd, X86V4C};

use crate::field::pasta::{PastaField, PrimeModulus, ReductionState};

use super::field29::{self, Field29};
use super::field52::{self, Field52};
use super::{Limbs, MAX_LANES, double_mod};

/// Addition chain for `(t - 1) / 2` parameterized over any [`AdditionChain`]
/// carrier (both [`Field29`] and [`Field52`] vector chains).
pub(crate) trait SqrtChain<M: PrimeModulus>: Copy {
    /// Evaluates the field's square-root exponentiation chain on `base`.
    fn eval<T: AdditionChain>(self, base: T) -> T;
}

// -----------------------------------------------------------------------------
// Multi-lane square-root exponentiation chains
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Chain29<S: Simd, M: PrimeModulus, const G: usize> {
    simd: S,
    vectors: [Field29<S>; G],
    marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus, const G: usize> AdditionChain for Chain29<S, M, G> {
    #[inline(always)]
    fn double(&self) -> Self {
        self.double_n(1)
    }

    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        let mut out = *self;
        let mut g = 0;
        while g < G {
            out.vectors[g] = out.vectors[g].mul::<M>(self.simd, rhs.vectors[g]);
            g += 1;
        }
        out
    }

    #[inline(always)]
    fn double_n(&self, count: usize) -> Self {
        let mut out = *self;
        for _ in 0..count {
            let mut g = 0;
            while g < G {
                out.vectors[g] = out.vectors[g].sqr::<M>(self.simd);
                g += 1;
            }
        }
        out
    }

    #[inline(always)]
    fn double_n_add(&self, count: usize, rhs: &Self) -> Self {
        let mut out = self.double_n(count);
        let mut g = 0;
        while g < G {
            out.vectors[g] = out.vectors[g].mul::<M>(self.simd, rhs.vectors[g]);
            g += 1;
        }
        out
    }
}

#[derive(Clone, Copy)]
struct Chain52<S: X86V4C, M: PrimeModulus, const G: usize> {
    simd: S,
    vectors: [Field52<S>; G],
    marker: PhantomData<M>,
}

impl<S: X86V4C, M: PrimeModulus, const G: usize> AdditionChain for Chain52<S, M, G> {
    #[inline(always)]
    fn double(&self) -> Self {
        self.double_n(1)
    }

    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        let mut out = *self;
        let mut g = 0;
        while g < G {
            out.vectors[g] = out.vectors[g].mul::<M>(self.simd, rhs.vectors[g]);
            g += 1;
        }
        out
    }

    #[inline(always)]
    fn double_n(&self, count: usize) -> Self {
        let mut out = *self;
        for _ in 0..count {
            let mut g = 0;
            while g < G {
                out.vectors[g] = out.vectors[g].sqr::<M>(self.simd);
                g += 1;
            }
        }
        out
    }

    #[inline(always)]
    fn double_n_add(&self, count: usize, rhs: &Self) -> Self {
        let mut out = self.double_n(count);
        let mut g = 0;
        while g < G {
            out.vectors[g] = out.vectors[g].mul::<M>(self.simd, rhs.vectors[g]);
            g += 1;
        }
        out
    }
}

/// Evaluates `chain` on `L` lanes, returning canonical scalar Montgomery limbs.
#[derive(Clone, Copy)]
pub(crate) struct PowSqrtOp<M: PrimeModulus, C: SqrtChain<M>, const L: usize> {
    pub(crate) values: [Limbs; L],
    pub(crate) chain: C,
    pub(crate) marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus, C: SqrtChain<M>, const L: usize> Operation<S>
    for PowSqrtOp<M, C, L>
{
    type Output = [Limbs; L];

    #[inline(always)]
    fn portable(self, simd: S) -> [Limbs; L] {
        let w = S::U64_LANES;
        let c_in = Field29::splat_limbs(simd, &const { field29::entry_factor::<M>() });
        let c_out = Field29::splat_limbs(simd, &M::R);
        let mut out = [[0u64; 4]; L];
        let mut offset = 0;
        // Interleave two vectors when at least 2*W lanes remain to hide
        // multiply latency across independent chains.
        while offset + 2 * w <= L {
            let v0 =
                Field29::load_lanes(simd, &self.values[offset..offset + w]).mul::<M>(simd, c_in);
            let v1 = Field29::load_lanes(simd, &self.values[offset + w..offset + 2 * w])
                .mul::<M>(simd, c_in);
            let res = self.chain.eval(Chain29::<S, M, 2> {
                simd,
                vectors: [v0, v1],
                marker: PhantomData,
            });
            res.vectors[0]
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .store_lanes(simd, &mut out[offset..offset + w]);
            res.vectors[1]
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .store_lanes(simd, &mut out[offset + w..offset + 2 * w]);
            offset += 2 * w;
        }
        while offset < L {
            let take = (L - offset).min(w);
            let v0 =
                Field29::load_lanes(simd, &self.values[offset..offset + take]).mul::<M>(simd, c_in);
            let res = self.chain.eval(Chain29::<S, M, 1> {
                simd,
                vectors: [v0],
                marker: PhantomData,
            });
            res.vectors[0]
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .store_lanes(simd, &mut out[offset..offset + take]);
            offset += take;
        }
        out
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S) -> [Limbs; L]
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let c_in = Field52::splat_limbs(simd, &const { field52::entry_factor::<M>() });
        let c_out = Field52::splat_limbs(simd, &M::R);
        let mut out = [[0u64; 4]; L];
        let mut offset = 0;
        while offset + 2 * w <= L {
            let v0 =
                Field52::load_lanes(simd, &self.values[offset..offset + w]).mul::<M>(simd, c_in);
            let v1 = Field52::load_lanes(simd, &self.values[offset + w..offset + 2 * w])
                .mul::<M>(simd, c_in);
            let res = self.chain.eval(Chain52::<S, M, 2> {
                simd,
                vectors: [v0, v1],
                marker: PhantomData,
            });
            res.vectors[0]
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .store_lanes(simd, &mut out[offset..offset + w]);
            res.vectors[1]
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .store_lanes(simd, &mut out[offset + w..offset + 2 * w]);
            offset += 2 * w;
        }
        while offset < L {
            let take = (L - offset).min(w);
            let v0 =
                Field52::load_lanes(simd, &self.values[offset..offset + take]).mul::<M>(simd, c_in);
            let res = self.chain.eval(Chain52::<S, M, 1> {
                simd,
                vectors: [v0],
                marker: PhantomData,
            });
            res.vectors[0]
                .mul::<M>(simd, c_out)
                .canonical::<M>(simd)
                .store_lanes(simd, &mut out[offset..offset + take]);
            offset += take;
        }
        out
    }
}

/// Evaluates `w = a^((t-1)/2)`, `x = a * w`, `x3 = x * w`, and `x2, x1, x0`
/// (each `digit_bits` squarings apart) for `L` lanes.
#[cfg(any(test, feature = "sqrt-table-large"))]
#[derive(Clone, Copy)]
pub(crate) struct SqrtPowersOp<M: PrimeModulus, C: SqrtChain<M>, const L: usize> {
    pub(crate) values: [Limbs; L],
    pub(crate) digit_bits: usize,
    pub(crate) chain: C,
    pub(crate) marker: PhantomData<M>,
}

#[cfg(any(test, feature = "sqrt-table-large"))]
impl<S: Simd, M: PrimeModulus, C: SqrtChain<M>, const L: usize> Operation<S>
    for SqrtPowersOp<M, C, L>
{
    type Output = [(Limbs, [Limbs; 4]); L];

    #[inline(always)]
    fn portable(self, simd: S) -> [(Limbs, [Limbs; 4]); L] {
        let w_lanes = S::U64_LANES;
        let c_in = Field29::splat_limbs(simd, &const { field29::entry_factor::<M>() });
        let c_out = Field29::splat_limbs(simd, &M::R);
        let mut xs = [[0u64; 4]; L];
        let mut x0s = [[0u64; 4]; L];
        let mut x1s = [[0u64; 4]; L];
        let mut x2s = [[0u64; 4]; L];
        let mut x3s = [[0u64; 4]; L];

        let mut offset = 0;
        while offset + 2 * w_lanes <= L {
            let v0 = Field29::load_lanes(simd, &self.values[offset..offset + w_lanes])
                .mul::<M>(simd, c_in);
            let v1 =
                Field29::load_lanes(simd, &self.values[offset + w_lanes..offset + 2 * w_lanes])
                    .mul::<M>(simd, c_in);
            let base = Chain29::<S, M, 2> {
                simd,
                vectors: [v0, v1],
                marker: PhantomData,
            };
            let w = self.chain.eval(base);
            let x = base.add(&w);
            let x3 = x.add(&w);
            let x2 = x3.double_n(self.digit_bits);
            let x1 = x2.double_n(self.digit_bits);
            let x0 = x1.double_n(self.digit_bits);
            for (dst, chain_val) in [
                (&mut xs, x),
                (&mut x0s, x0),
                (&mut x1s, x1),
                (&mut x2s, x2),
                (&mut x3s, x3),
            ] {
                chain_val.vectors[0]
                    .mul::<M>(simd, c_out)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut dst[offset..offset + w_lanes]);
                chain_val.vectors[1]
                    .mul::<M>(simd, c_out)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut dst[offset + w_lanes..offset + 2 * w_lanes]);
            }
            offset += 2 * w_lanes;
        }
        while offset < L {
            let take = (L - offset).min(w_lanes);
            let v0 =
                Field29::load_lanes(simd, &self.values[offset..offset + take]).mul::<M>(simd, c_in);
            let base = Chain29::<S, M, 1> {
                simd,
                vectors: [v0],
                marker: PhantomData,
            };
            let w = self.chain.eval(base);
            let x = base.add(&w);
            let x3 = x.add(&w);
            let x2 = x3.double_n(self.digit_bits);
            let x1 = x2.double_n(self.digit_bits);
            let x0 = x1.double_n(self.digit_bits);
            for (dst, chain_val) in [
                (&mut xs, x),
                (&mut x0s, x0),
                (&mut x1s, x1),
                (&mut x2s, x2),
                (&mut x3s, x3),
            ] {
                chain_val.vectors[0]
                    .mul::<M>(simd, c_out)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut dst[offset..offset + take]);
            }
            offset += take;
        }
        core::array::from_fn(|i| (xs[i], [x0s[i], x1s[i], x2s[i], x3s[i]]))
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S) -> [(Limbs, [Limbs; 4]); L]
    where
        S: X86V4C,
    {
        let w_lanes = S::U64_LANES;
        let c_in = Field52::splat_limbs(simd, &const { field52::entry_factor::<M>() });
        let c_out = Field52::splat_limbs(simd, &M::R);
        let mut xs = [[0u64; 4]; L];
        let mut x0s = [[0u64; 4]; L];
        let mut x1s = [[0u64; 4]; L];
        let mut x2s = [[0u64; 4]; L];
        let mut x3s = [[0u64; 4]; L];

        let mut offset = 0;
        while offset + 2 * w_lanes <= L {
            let v0 = Field52::load_lanes(simd, &self.values[offset..offset + w_lanes])
                .mul::<M>(simd, c_in);
            let v1 =
                Field52::load_lanes(simd, &self.values[offset + w_lanes..offset + 2 * w_lanes])
                    .mul::<M>(simd, c_in);
            let base = Chain52::<S, M, 2> {
                simd,
                vectors: [v0, v1],
                marker: PhantomData,
            };
            let w = self.chain.eval(base);
            let x = base.add(&w);
            let x3 = x.add(&w);
            let x2 = x3.double_n(self.digit_bits);
            let x1 = x2.double_n(self.digit_bits);
            let x0 = x1.double_n(self.digit_bits);
            for (dst, chain_val) in [
                (&mut xs, x),
                (&mut x0s, x0),
                (&mut x1s, x1),
                (&mut x2s, x2),
                (&mut x3s, x3),
            ] {
                chain_val.vectors[0]
                    .mul::<M>(simd, c_out)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut dst[offset..offset + w_lanes]);
                chain_val.vectors[1]
                    .mul::<M>(simd, c_out)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut dst[offset + w_lanes..offset + 2 * w_lanes]);
            }
            offset += 2 * w_lanes;
        }
        while offset < L {
            let take = (L - offset).min(w_lanes);
            let v0 =
                Field52::load_lanes(simd, &self.values[offset..offset + take]).mul::<M>(simd, c_in);
            let base = Chain52::<S, M, 1> {
                simd,
                vectors: [v0],
                marker: PhantomData,
            };
            let w = self.chain.eval(base);
            let x = base.add(&w);
            let x3 = x.add(&w);
            let x2 = x3.double_n(self.digit_bits);
            let x1 = x2.double_n(self.digit_bits);
            let x0 = x1.double_n(self.digit_bits);
            for (dst, chain_val) in [
                (&mut xs, x),
                (&mut x0s, x0),
                (&mut x1s, x1),
                (&mut x2s, x2),
                (&mut x3s, x3),
            ] {
                chain_val.vectors[0]
                    .mul::<M>(simd, c_out)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut dst[offset..offset + take]);
            }
            offset += take;
        }
        core::array::from_fn(|i| (xs[i], [x0s[i], x1s[i], x2s[i], x3s[i]]))
    }
}

/// Dispatches [`PowSqrtOp`] on the fastest available SIMD backend.
#[inline]
pub(crate) fn pow_sqrt_chain<M: PrimeModulus, C: SqrtChain<M>, const L: usize>(
    values: [Limbs; L],
    chain: C,
) -> [Limbs; L] {
    zakura_simd::dispatch(PowSqrtOp::<M, C, L> {
        values,
        chain,
        marker: PhantomData,
    })
}

/// Dispatches [`SqrtPowersOp`] on the fastest available SIMD backend.
#[cfg(feature = "sqrt-table-large")]
#[inline]
pub(crate) fn sqrt_power_chain<M: PrimeModulus, C: SqrtChain<M>, const L: usize>(
    values: [Limbs; L],
    digit_bits: usize,
    chain: C,
) -> [(Limbs, [Limbs; 4]); L] {
    zakura_simd::dispatch(SqrtPowersOp::<M, C, L> {
        values,
        digit_bits,
        chain,
        marker: PhantomData,
    })
}

// -----------------------------------------------------------------------------
// Batched affine chord additions
// -----------------------------------------------------------------------------

/// Two vectors in flight per chord chunk to overlap independent chains.
const CHORD_VECTORS: usize = 2;
/// Maximum lane products handed to [`ChordStorage::invert`] (at `U64_LANES = 8`).
pub(crate) const CHORD_MAX_LANES: usize = MAX_LANES * CHORD_VECTORS;
/// Minimum pair count for invoking the SIMD chord kernel.
pub(crate) const CHORD_MIN_PAIRS: usize = 8;

/// `[left_x, left_y, right_x, right_y]` as canonical scalar Montgomery limbs.
pub(crate) type ChordOperands = [Limbs; 4];

/// Caller-owned points, scratch, and inversion for [`chord_level`].
pub(crate) trait ChordStorage {
    /// Returns the operands of addition `pair`.
    fn operands(&self, pair: usize) -> ChordOperands;
    /// Receives the canonical sum of addition `pair`.
    fn emit(&mut self, pair: usize, x: Limbs, y: Limbs);
    /// Returns the value last given to [`Self::set_scratch`] for `pair`.
    fn scratch(&self, pair: usize) -> Limbs;
    /// Stores one canonical value per addition between the level's two passes.
    fn set_scratch(&mut self, pair: usize, value: Limbs);
    /// Replaces each nonzero residue in `lanes` (at most [`CHORD_MAX_LANES`])
    /// by [`chord_inverse_scale`] times its inverse, or returns `false` if any
    /// lane is zero.
    fn invert(&mut self, lanes: &mut [Limbs]) -> bool;
}

/// The scale (`32 * R mod p`) applied by [`ChordStorage::invert`].
pub(crate) const fn chord_inverse_scale<M: PrimeModulus>() -> Limbs {
    field29::montgomery_scale32::<M>()
}

/// [`Operation`] running one level of batched affine chord additions.
pub(crate) struct ChordLevelOp<'a, M: PrimeModulus, St: ChordStorage> {
    pub(crate) pairs: usize,
    pub(crate) storage: &'a mut St,
    pub(crate) marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus, St: ChordStorage> Operation<S> for ChordLevelOp<'_, M, St> {
    type Output = bool;

    #[inline(always)]
    fn portable(self, simd: S) -> bool {
        let w = S::U64_LANES;
        let chunk_lanes = CHORD_VECTORS * w;
        let k2 = const { field29::dominating_multiple::<M>(2) };
        let k3 = const { field29::dominating_multiple::<M>(3) };
        let k5 = const { field29::dominating_multiple::<M>(5) };
        let padding: ChordOperands = [M::R, [0; 4], [0; 4], [0; 4]];
        let chunks = self.pairs.div_ceil(chunk_lanes);

        let mut products =
            [Field29::splat_limbs(simd, &const { field29::montgomery_scale32::<M>() });
                CHORD_VECTORS];
        for chunk in (0..chunks).rev() {
            for (vector, product) in products.iter_mut().enumerate() {
                let first = chunk * chunk_lanes + vector * w;
                let mut lxs = [padding[0]; MAX_LANES];
                let mut lys = [padding[1]; MAX_LANES];
                let mut rxs = [padding[2]; MAX_LANES];
                let mut rys = [padding[3]; MAX_LANES];
                for lane in 0..w {
                    if first + lane < self.pairs {
                        let op = self.storage.operands(first + lane);
                        lxs[lane] = op[0];
                        lys[lane] = op[1];
                        rxs[lane] = op[2];
                        rys[lane] = op[3];
                    }
                }
                let lx = Field29::load_lanes(simd, &lxs[..w]);
                let ly = Field29::load_lanes(simd, &lys[..w]);
                let rx = Field29::load_lanes(simd, &rxs[..w]);
                let ry = Field29::load_lanes(simd, &rys[..w]);
                let numerator = ry.sub(simd, ly, &k2).shl5(simd);
                let denominator = rx.sub(simd, lx, &k2).shl5(simd);
                let mut scaled = [[0u64; 4]; MAX_LANES];
                numerator
                    .mul::<M>(simd, *product)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut scaled[..w]);
                *product = product.mul::<M>(simd, denominator);
                for (lane, &val) in scaled[..w].iter().enumerate() {
                    if first + lane < self.pairs {
                        self.storage.set_scratch(first + lane, val);
                    }
                }
            }
        }

        let mut inv_buf = [[0u64; 4]; CHORD_MAX_LANES];
        for (vector, product) in products.iter().enumerate() {
            product
                .canonical::<M>(simd)
                .store_lanes(simd, &mut inv_buf[vector * w..(vector + 1) * w]);
        }
        if !self.storage.invert(&mut inv_buf[..chunk_lanes]) {
            return false;
        }
        let mut inverses = [
            Field29::load_lanes(simd, &inv_buf[..w]),
            Field29::load_lanes(simd, &inv_buf[w..2 * w]),
        ];

        for chunk in 0..chunks {
            for (vector, inverse) in inverses.iter_mut().enumerate() {
                let first = chunk * chunk_lanes + vector * w;
                let mut lxs = [padding[0]; MAX_LANES];
                let mut lys = [padding[1]; MAX_LANES];
                let mut rxs = [padding[2]; MAX_LANES];
                let mut scs = [[0u64; 4]; MAX_LANES];
                for lane in 0..w {
                    if first + lane < self.pairs {
                        let op = self.storage.operands(first + lane);
                        lxs[lane] = op[0];
                        lys[lane] = op[1];
                        rxs[lane] = op[2];
                        scs[lane] = self.storage.scratch(first + lane);
                    }
                }
                let lx = Field29::load_lanes(simd, &lxs[..w]);
                let ly = Field29::load_lanes(simd, &lys[..w]);
                let rx = Field29::load_lanes(simd, &rxs[..w]);
                let scaled = Field29::load_lanes(simd, &scs[..w]);
                let denominator = rx.sub(simd, lx, &k2).shl5(simd);
                let slope = scaled.mul::<M>(simd, *inverse);
                *inverse = inverse.mul::<M>(simd, denominator);
                let slope_scaled = slope.shl5(simd);
                let x3 = slope
                    .mul::<M>(simd, slope_scaled)
                    .sub(simd, lx.add(simd, rx), &k3);
                let y3 = slope_scaled
                    .mul::<M>(simd, lx.sub(simd, x3, &k5))
                    .sub(simd, ly, &k2);
                let mut xs = [[0u64; 4]; MAX_LANES];
                let mut ys = [[0u64; 4]; MAX_LANES];
                x3.canonical::<M>(simd).store_lanes(simd, &mut xs[..w]);
                y3.canonical::<M>(simd).store_lanes(simd, &mut ys[..w]);
                for lane in 0..w {
                    if first + lane < self.pairs {
                        self.storage.emit(first + lane, xs[lane], ys[lane]);
                    }
                }
            }
        }
        true
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S) -> bool
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let chunk_lanes = CHORD_VECTORS * w;
        let k2 = const { field52::dominating_multiple::<M>(2) };
        let k3 = const { field52::dominating_multiple::<M>(3) };
        let k5 = const { field52::dominating_multiple::<M>(5) };
        let padding: ChordOperands = [M::R, [0; 4], [0; 4], [0; 4]];
        let chunks = self.pairs.div_ceil(chunk_lanes);

        // `Field52::mul` divides by `2^260 = 16 * 2^256`, so lane products
        // carry scale 16 and are doubled once before `storage.invert` (which
        // scales inverses by 32 = 2 * 16).
        let mut products =
            [Field52::splat_limbs(simd, &const { field52::montgomery_scale16::<M>() });
                CHORD_VECTORS];
        for chunk in (0..chunks).rev() {
            for (vector, product) in products.iter_mut().enumerate() {
                let first = chunk * chunk_lanes + vector * w;
                let mut lxs = [padding[0]; MAX_LANES];
                let mut lys = [padding[1]; MAX_LANES];
                let mut rxs = [padding[2]; MAX_LANES];
                let mut rys = [padding[3]; MAX_LANES];
                for lane in 0..w {
                    if first + lane < self.pairs {
                        let op = self.storage.operands(first + lane);
                        lxs[lane] = op[0];
                        lys[lane] = op[1];
                        rxs[lane] = op[2];
                        rys[lane] = op[3];
                    }
                }
                let lx = Field52::load_lanes(simd, &lxs[..w]);
                let ly = Field52::load_lanes(simd, &lys[..w]);
                let rx = Field52::load_lanes(simd, &rxs[..w]);
                let ry = Field52::load_lanes(simd, &rys[..w]);
                let numerator = ry.sub(simd, ly, &k2).shl4(simd);
                let denominator = rx.sub(simd, lx, &k2).shl4(simd);
                let mut scaled = [[0u64; 4]; MAX_LANES];
                numerator
                    .mul::<M>(simd, *product)
                    .canonical::<M>(simd)
                    .store_lanes(simd, &mut scaled[..w]);
                *product = product.mul::<M>(simd, denominator);
                for (lane, &val) in scaled[..w].iter().enumerate() {
                    if first + lane < self.pairs {
                        self.storage.set_scratch(first + lane, val);
                    }
                }
            }
        }

        let mut inv_buf = [[0u64; 4]; CHORD_MAX_LANES];
        for (vector, product) in products.iter().enumerate() {
            // Double from scale 16 to scale 32 so `invert` yields scale 1.
            product
                .add(simd, *product)
                .canonical::<M>(simd)
                .store_lanes(simd, &mut inv_buf[vector * w..(vector + 1) * w]);
        }
        if !self.storage.invert(&mut inv_buf[..chunk_lanes]) {
            return false;
        }
        let mut inverses = [
            Field52::load_lanes(simd, &inv_buf[..w]),
            Field52::load_lanes(simd, &inv_buf[w..2 * w]),
        ];

        for chunk in 0..chunks {
            for (vector, inverse) in inverses.iter_mut().enumerate() {
                let first = chunk * chunk_lanes + vector * w;
                let mut lxs = [padding[0]; MAX_LANES];
                let mut lys = [padding[1]; MAX_LANES];
                let mut rxs = [padding[2]; MAX_LANES];
                let mut scs = [[0u64; 4]; MAX_LANES];
                for lane in 0..w {
                    if first + lane < self.pairs {
                        let op = self.storage.operands(first + lane);
                        lxs[lane] = op[0];
                        lys[lane] = op[1];
                        rxs[lane] = op[2];
                        scs[lane] = self.storage.scratch(first + lane);
                    }
                }
                let lx = Field52::load_lanes(simd, &lxs[..w]);
                let ly = Field52::load_lanes(simd, &lys[..w]);
                let rx = Field52::load_lanes(simd, &rxs[..w]);
                let scaled = Field52::load_lanes(simd, &scs[..w]);
                let denominator = rx.sub(simd, lx, &k2).shl4(simd);
                let slope = scaled.mul::<M>(simd, *inverse);
                *inverse = inverse.mul::<M>(simd, denominator);
                let slope_scaled = slope.shl4(simd);
                let x3 = slope
                    .mul::<M>(simd, slope_scaled)
                    .sub(simd, lx.add(simd, rx), &k3);
                let y3 = slope_scaled
                    .mul::<M>(simd, lx.sub(simd, x3, &k5))
                    .sub(simd, ly, &k2);
                let mut xs = [[0u64; 4]; MAX_LANES];
                let mut ys = [[0u64; 4]; MAX_LANES];
                x3.canonical::<M>(simd).store_lanes(simd, &mut xs[..w]);
                y3.canonical::<M>(simd).store_lanes(simd, &mut ys[..w]);
                for lane in 0..w {
                    if first + lane < self.pairs {
                        self.storage.emit(first + lane, xs[lane], ys[lane]);
                    }
                }
            }
        }
        true
    }
}

/// Runs one level of batched affine chord additions on the best SIMD backend.
#[inline]
pub(crate) fn chord_level<M: PrimeModulus, St: ChordStorage>(
    pairs: usize,
    storage: &mut St,
) -> bool {
    zakura_simd::dispatch(ChordLevelOp::<M, St> {
        pairs,
        storage,
        marker: PhantomData,
    })
}

// -----------------------------------------------------------------------------
// Multi-lane FFT butterflies (DIT & DIF)
// -----------------------------------------------------------------------------

/// [`Operation`] applying radix-2 DIT (`!DIF`) or DIF (`DIF`) butterflies across
/// equal-length slices of loose Pasta field elements.
pub(crate) struct ButterflySliceOp<'a, M: PrimeModulus, const DIF: bool> {
    pub(crate) left: &'a mut [PastaField<M>],
    pub(crate) right: &'a mut [PastaField<M>],
    pub(crate) twiddles: &'a [PastaField<M>],
}

impl<S: Simd, M: PrimeModulus, const DIF: bool> Operation<S> for ButterflySliceOp<'_, M, DIF> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let len = self.left.len();
        debug_assert_eq!(self.right.len(), len);
        debug_assert_eq!(self.twiddles.len(), len);
        let w = S::U64_LANES;
        // Loose inputs are below `2p` (top limb up to `2^23`), and products
        // `b * (32 * tw) / 2^261 + p` are below `2.01p`; `k3` dominates both.
        let k3 = const { field29::dominating_multiple::<M>(3) };

        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let mut l_buf = [[0u64; 4]; MAX_LANES];
            let mut r_buf = [[0u64; 4]; MAX_LANES];
            let mut t_buf = [[0u64; 4]; MAX_LANES];
            for i in 0..take {
                l_buf[i] = self.left[offset + i].montgomery_limbs();
                r_buf[i] = self.right[offset + i].montgomery_limbs();
                t_buf[i] = self.twiddles[offset + i].montgomery_limbs();
            }
            let a = Field29::load_lanes(simd, &l_buf[..take]);
            let b = Field29::load_lanes(simd, &r_buf[..take]);
            let tw = Field29::load_lanes(simd, &t_buf[..take]).shl5(simd);

            let (out_l, out_r) = if DIF {
                let sum = a.add(simd, b).canonical::<M>(simd);
                let diff = a.sub(simd, b, &k3);
                let prod = diff.mul::<M>(simd, tw).canonical::<M>(simd);
                (sum, prod)
            } else {
                let prod = b.mul::<M>(simd, tw);
                let sum = a.add(simd, prod).canonical::<M>(simd);
                let diff = a.sub(simd, prod, &k3).canonical::<M>(simd);
                (sum, diff)
            };

            out_l.store_lanes(simd, &mut l_buf[..take]);
            out_r.store_lanes(simd, &mut r_buf[..take]);
            for i in 0..take {
                self.left[offset + i] = PastaField::from_montgomery_limbs(l_buf[i]);
                self.right[offset + i] = PastaField::from_montgomery_limbs(r_buf[i]);
            }
            offset += take;
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let len = self.left.len();
        debug_assert_eq!(self.right.len(), len);
        debug_assert_eq!(self.twiddles.len(), len);
        let w = S::U64_LANES;
        let k3 = const { field52::dominating_multiple::<M>(3) };

        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let mut l_buf = [[0u64; 4]; MAX_LANES];
            let mut r_buf = [[0u64; 4]; MAX_LANES];
            let mut t_buf = [[0u64; 4]; MAX_LANES];
            for i in 0..take {
                l_buf[i] = self.left[offset + i].montgomery_limbs();
                r_buf[i] = self.right[offset + i].montgomery_limbs();
                t_buf[i] = self.twiddles[offset + i].montgomery_limbs();
            }
            let a = Field52::load_lanes(simd, &l_buf[..take]);
            let b = Field52::load_lanes(simd, &r_buf[..take]);
            let tw = Field52::load_lanes(simd, &t_buf[..take]).shl4(simd);

            let (out_l, out_r) = if DIF {
                let sum = a.add(simd, b).canonical::<M>(simd);
                let diff = a.sub(simd, b, &k3);
                let prod = diff.mul::<M>(simd, tw).canonical::<M>(simd);
                (sum, prod)
            } else {
                let prod = b.mul::<M>(simd, tw);
                let sum = a.add(simd, prod).canonical::<M>(simd);
                let diff = a.sub(simd, prod, &k3).canonical::<M>(simd);
                (sum, diff)
            };

            out_l.store_lanes(simd, &mut l_buf[..take]);
            out_r.store_lanes(simd, &mut r_buf[..take]);
            for i in 0..take {
                self.left[offset + i] = PastaField::from_montgomery_limbs(l_buf[i]);
                self.right[offset + i] = PastaField::from_montgomery_limbs(r_buf[i]);
            }
            offset += take;
        }
    }
}

/// Applies radix-2 DIT (`!DIF`) or DIF (`DIF`) butterflies across slices on
/// the fastest available SIMD backend.
#[inline]
pub(crate) fn butterfly_slice<M: PrimeModulus, const DIF: bool>(
    left: &mut [PastaField<M>],
    right: &mut [PastaField<M>],
    twiddles: &[PastaField<M>],
) {
    zakura_simd::dispatch(ButterflySliceOp::<M, DIF> {
        left,
        right,
        twiddles,
    });
}

// -----------------------------------------------------------------------------
// Multi-lane deferred weighted polynomial fold
// -----------------------------------------------------------------------------

/// Terms between carry passes in radix-2^29 deferred column accumulation.
const FOLD_CARRY_EVERY: usize = 6;
/// Terms per reduction flush (keeps both radix-2^29 and radix-2^52 sums well
/// below their overflow and canonicalization bounds for arbitrary input counts).
const FOLD_FLUSH_EVERY: usize = 200;

/// Scales a canonical limb array by `2^shift mod p`.
#[inline(always)]
fn scale_pow2_mod<M: PrimeModulus>(mut limbs: Limbs, shift: u32) -> Limbs {
    let mut i = 0;
    while i < shift {
        limbs = double_mod(&limbs, &M::MODULUS);
        i += 1;
    }
    limbs
}

/// [`Operation`] computing `output[j] = sum_i weights[i] * inputs[i][j]` with
/// deferred multi-lane column accumulation and zero heap allocation.
pub(crate) struct FoldWeightedOp<'a, M: PrimeModulus, St: ReductionState, W: ReductionState> {
    pub(crate) inputs: &'a [&'a [PastaField<M, St>]],
    pub(crate) weights: &'a [PastaField<M, W>],
    pub(crate) output: &'a mut [PastaField<M>],
}

impl<S: Simd, M: PrimeModulus, St: ReductionState, W: ReductionState> Operation<S>
    for FoldWeightedOp<'_, M, St, W>
{
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        const WEIGHT_CACHE: usize = 64;
        let w = S::U64_LANES;
        let extent = self.output.len();
        let zero_vec = simd.u64_splat(0);
        let one32 = const { field29::montgomery_scale32::<M>() };
        let cached = self.weights.len().min(WEIGHT_CACHE);
        let mut w_cache = [[0u64; 4]; WEIGHT_CACHE];
        let mut w_zero = [false; WEIGHT_CACHE];
        for (i, weight) in self.weights[..cached].iter().enumerate() {
            if weight.is_zero() {
                w_zero[i] = true;
            } else if weight.is_one() {
                w_cache[i] = one32;
            } else {
                w_cache[i] =
                    scale_pow2_mod::<M>(weight.reduce().montgomery_limbs(), field29::SCALE_SHIFT);
            }
        }

        let mut offset = 0;
        while offset < extent {
            let take = (extent - offset).min(w);
            let mut total = Field29([zero_vec; field29::LIMBS]);
            let mut cols = [zero_vec; field29::COLS];
            let mut pending = 0usize;
            let mut batch_terms = 0usize;

            for (idx, (input, weight)) in self.inputs.iter().zip(self.weights).enumerate() {
                let Some(tail) = input.get(offset..) else {
                    continue;
                };
                if tail.is_empty()
                    || if idx < cached {
                        w_zero[idx]
                    } else {
                        weight.is_zero()
                    }
                {
                    continue;
                }
                let w32 = if idx < cached {
                    w_cache[idx]
                } else if weight.is_one() {
                    one32
                } else {
                    scale_pow2_mod::<M>(weight.reduce().montgomery_limbs(), field29::SCALE_SHIFT)
                };
                let w_vec = Field29::splat_limbs(simd, &w32);
                let n = tail.len().min(take);
                let mut t_buf = [[0u64; 4]; MAX_LANES];
                for i in 0..n {
                    t_buf[i] = tail[i].montgomery_limbs();
                }
                let t_vec = Field29::load_lanes(simd, &t_buf[..take]);
                t_vec.mac_cols(simd, w_vec, &mut cols);
                pending += 1;
                batch_terms += 1;
                if pending == FOLD_CARRY_EVERY {
                    Field29::carry_cols(simd, &mut cols);
                    pending = 0;
                }
                if batch_terms == FOLD_FLUSH_EVERY {
                    let batch = Field29::reduce_cols::<M>(simd, cols).canonical::<M>(simd);
                    total = total.add(simd, batch).canonical::<M>(simd);
                    cols = [zero_vec; field29::COLS];
                    pending = 0;
                    batch_terms = 0;
                }
            }

            if batch_terms > 0 {
                let batch = Field29::reduce_cols::<M>(simd, cols).canonical::<M>(simd);
                total = total.add(simd, batch).canonical::<M>(simd);
            }

            let mut out_buf = [[0u64; 4]; MAX_LANES];
            total.store_lanes(simd, &mut out_buf[..take]);
            for (dst, &limbs) in self.output[offset..offset + take]
                .iter_mut()
                .zip(&out_buf[..take])
            {
                *dst = PastaField::from_montgomery_limbs(limbs);
            }
            offset += take;
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        const WEIGHT_CACHE: usize = 64;
        let w = S::U64_LANES;
        let extent = self.output.len();
        let zero_vec = simd.u64_splat(0);
        let one16 = const { field52::montgomery_scale16::<M>() };
        let cached = self.weights.len().min(WEIGHT_CACHE);
        let mut w_cache = [[0u64; 4]; WEIGHT_CACHE];
        let mut w_zero = [false; WEIGHT_CACHE];
        for (i, weight) in self.weights[..cached].iter().enumerate() {
            if weight.is_zero() {
                w_zero[i] = true;
            } else if weight.is_one() {
                w_cache[i] = one16;
            } else {
                w_cache[i] =
                    scale_pow2_mod::<M>(weight.reduce().montgomery_limbs(), field52::SCALE_SHIFT);
            }
        }

        let mut offset = 0;
        while offset < extent {
            let take = (extent - offset).min(w);
            let mut total = Field52([zero_vec; field52::LIMBS]);
            let mut cols = [zero_vec; field52::COLS];
            let mut batch_terms = 0usize;

            for (idx, (input, weight)) in self.inputs.iter().zip(self.weights).enumerate() {
                let Some(tail) = input.get(offset..) else {
                    continue;
                };
                if tail.is_empty()
                    || if idx < cached {
                        w_zero[idx]
                    } else {
                        weight.is_zero()
                    }
                {
                    continue;
                }
                let w16 = if idx < cached {
                    w_cache[idx]
                } else if weight.is_one() {
                    one16
                } else {
                    scale_pow2_mod::<M>(weight.reduce().montgomery_limbs(), field52::SCALE_SHIFT)
                };
                let w_vec = Field52::splat_limbs(simd, &w16);
                let n = tail.len().min(take);
                let mut t_buf = [[0u64; 4]; MAX_LANES];
                for i in 0..n {
                    t_buf[i] = tail[i].montgomery_limbs();
                }
                let t_vec = Field52::load_lanes(simd, &t_buf[..take]);
                t_vec.mac_cols(simd, w_vec, &mut cols);
                batch_terms += 1;
                if batch_terms == FOLD_FLUSH_EVERY {
                    let batch = Field52::reduce_cols::<M>(simd, cols).canonical::<M>(simd);
                    total = total.add(simd, batch).canonical::<M>(simd);
                    cols = [zero_vec; field52::COLS];
                    batch_terms = 0;
                }
            }

            if batch_terms > 0 {
                let batch = Field52::reduce_cols::<M>(simd, cols).canonical::<M>(simd);
                total = total.add(simd, batch).canonical::<M>(simd);
            }

            let mut out_buf = [[0u64; 4]; MAX_LANES];
            total.store_lanes(simd, &mut out_buf[..take]);
            for (dst, &limbs) in self.output[offset..offset + take]
                .iter_mut()
                .zip(&out_buf[..take])
            {
                *dst = PastaField::from_montgomery_limbs(limbs);
            }
            offset += take;
        }
    }
}

/// Computes `output[j] = sum_i weights[i] * inputs[i][j]` using multi-lane
/// deferred accumulation on the fastest available SIMD backend.
#[inline]
pub(crate) fn fold_weighted_lanes<M: PrimeModulus, St: ReductionState, W: ReductionState>(
    inputs: &[&[PastaField<M, St>]],
    weights: &[PastaField<M, W>],
    output: &mut [PastaField<M>],
) {
    zakura_simd::dispatch(FoldWeightedOp {
        inputs,
        weights,
        output,
    });
}

// -----------------------------------------------------------------------------
// Multi-lane affine ladder helpers for `eisenstein_batch`
// -----------------------------------------------------------------------------

/// [`Operation`] applying one batch affine doubling step across `xs, ys` using
/// pre-inverted `invs = (2 * y)^-1`.
pub(crate) struct AffineLadderDoubleOp<'a, M: PrimeModulus> {
    pub(crate) xs: &'a mut [Limbs],
    pub(crate) ys: &'a mut [Limbs],
    pub(crate) invs: &'a [Limbs],
    pub(crate) marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus> Operation<S> for AffineLadderDoubleOp<'_, M> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let len = self.xs.len();
        let w = S::U64_LANES;
        let k3 = const { field29::dominating_multiple::<M>(3) };
        let k5 = const { field29::dominating_multiple::<M>(5) };
        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let x = Field29::load_lanes(simd, &self.xs[offset..offset + take]);
            let y = Field29::load_lanes(simd, &self.ys[offset..offset + take]);
            let inv = Field29::load_lanes(simd, &self.invs[offset..offset + take]);
            let xx = x.mul::<M>(simd, x.shl5(simd));
            let xx3 = xx.add(simd, xx).add(simd, xx).canonical::<M>(simd);
            let slope = xx3.mul::<M>(simd, inv.shl5(simd)).canonical::<M>(simd);
            let slope32 = slope.shl5(simd);
            let x_new = slope
                .mul::<M>(simd, slope32)
                .sub(simd, x.add(simd, x), &k5)
                .canonical::<M>(simd);
            let y_new = slope32
                .mul::<M>(simd, x.sub(simd, x_new, &k3))
                .sub(simd, y, &k3)
                .canonical::<M>(simd);
            x_new.store_lanes(simd, &mut self.xs[offset..offset + take]);
            y_new.store_lanes(simd, &mut self.ys[offset..offset + take]);
            offset += take;
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let len = self.xs.len();
        let w = S::U64_LANES;
        let k3 = const { field52::dominating_multiple::<M>(3) };
        let k5 = const { field52::dominating_multiple::<M>(5) };
        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let x = Field52::load_lanes(simd, &self.xs[offset..offset + take]);
            let y = Field52::load_lanes(simd, &self.ys[offset..offset + take]);
            let inv = Field52::load_lanes(simd, &self.invs[offset..offset + take]);
            let xx = x.mul::<M>(simd, x.shl4(simd));
            let xx3 = xx.add(simd, xx).add(simd, xx).canonical::<M>(simd);
            let slope = xx3.mul::<M>(simd, inv.shl4(simd)).canonical::<M>(simd);
            let slope16 = slope.shl4(simd);
            let x_new = slope
                .mul::<M>(simd, slope16)
                .sub(simd, x.add(simd, x), &k5)
                .canonical::<M>(simd);
            let y_new = slope16
                .mul::<M>(simd, x.sub(simd, x_new, &k3))
                .sub(simd, y, &k3)
                .canonical::<M>(simd);
            x_new.store_lanes(simd, &mut self.xs[offset..offset + take]);
            y_new.store_lanes(simd, &mut self.ys[offset..offset + take]);
            offset += take;
        }
    }
}

/// Dispatches [`AffineLadderDoubleOp`] on the fastest available SIMD backend.
#[inline]
pub(crate) fn affine_ladder_double<M: PrimeModulus>(
    xs: &mut [Limbs],
    ys: &mut [Limbs],
    invs: &[Limbs],
) {
    zakura_simd::dispatch(AffineLadderDoubleOp::<M> {
        xs,
        ys,
        invs,
        marker: PhantomData,
    });
}

/// [`Operation`] computing pass 1 of fused `2P + D`:
/// `h = dx - px`, `r = dy - py`, `h2 = h^2`, `denom = h2 * (2*px + dx) - r^2`.
pub(crate) struct AffineLadderFusedPass1Op<'a, M: PrimeModulus> {
    pub(crate) pxs: &'a [Limbs],
    pub(crate) pys: &'a [Limbs],
    pub(crate) dxs: &'a [Limbs],
    pub(crate) dys: &'a [Limbs],
    pub(crate) hs: &'a mut [Limbs],
    pub(crate) rs: &'a mut [Limbs],
    pub(crate) h2s: &'a mut [Limbs],
    pub(crate) denoms: &'a mut [Limbs],
    pub(crate) marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus> Operation<S> for AffineLadderFusedPass1Op<'_, M> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let len = self.pxs.len();
        let w = S::U64_LANES;
        let k3 = const { field29::dominating_multiple::<M>(3) };
        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let px = Field29::load_lanes(simd, &self.pxs[offset..offset + take]);
            let py = Field29::load_lanes(simd, &self.pys[offset..offset + take]);
            let dx = Field29::load_lanes(simd, &self.dxs[offset..offset + take]);
            let dy = Field29::load_lanes(simd, &self.dys[offset..offset + take]);
            let h = dx.sub(simd, px, &k3).canonical::<M>(simd);
            let r = dy.sub(simd, py, &k3).canonical::<M>(simd);
            let h2 = h.mul::<M>(simd, h.shl5(simd)).canonical::<M>(simd);
            let r2 = r.mul::<M>(simd, r.shl5(simd)).canonical::<M>(simd);
            let two_px_dx = px.add(simd, px).add(simd, dx).canonical::<M>(simd);
            let denom = h2
                .mul::<M>(simd, two_px_dx.shl5(simd))
                .sub(simd, r2, &k3)
                .canonical::<M>(simd);
            h.store_lanes(simd, &mut self.hs[offset..offset + take]);
            r.store_lanes(simd, &mut self.rs[offset..offset + take]);
            h2.store_lanes(simd, &mut self.h2s[offset..offset + take]);
            denom.store_lanes(simd, &mut self.denoms[offset..offset + take]);
            offset += take;
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let len = self.pxs.len();
        let w = S::U64_LANES;
        let k3 = const { field52::dominating_multiple::<M>(3) };
        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let px = Field52::load_lanes(simd, &self.pxs[offset..offset + take]);
            let py = Field52::load_lanes(simd, &self.pys[offset..offset + take]);
            let dx = Field52::load_lanes(simd, &self.dxs[offset..offset + take]);
            let dy = Field52::load_lanes(simd, &self.dys[offset..offset + take]);
            let h = dx.sub(simd, px, &k3).canonical::<M>(simd);
            let r = dy.sub(simd, py, &k3).canonical::<M>(simd);
            let h2 = h.mul::<M>(simd, h.shl4(simd)).canonical::<M>(simd);
            let r2 = r.mul::<M>(simd, r.shl4(simd)).canonical::<M>(simd);
            let two_px_dx = px.add(simd, px).add(simd, dx).canonical::<M>(simd);
            let denom = h2
                .mul::<M>(simd, two_px_dx.shl4(simd))
                .sub(simd, r2, &k3)
                .canonical::<M>(simd);
            h.store_lanes(simd, &mut self.hs[offset..offset + take]);
            r.store_lanes(simd, &mut self.rs[offset..offset + take]);
            h2.store_lanes(simd, &mut self.h2s[offset..offset + take]);
            denom.store_lanes(simd, &mut self.denoms[offset..offset + take]);
            offset += take;
        }
    }
}

/// [`Operation`] computing pass 2 of fused `2P + D` given `dxs, pys, hs, rs, h2s, invs`.
pub(crate) struct AffineLadderFusedPass2Op<'a, M: PrimeModulus> {
    pub(crate) xs: &'a mut [Limbs],
    pub(crate) ys: &'a mut [Limbs],
    pub(crate) hs: &'a [Limbs],
    pub(crate) rs: &'a [Limbs],
    pub(crate) h2s: &'a [Limbs],
    pub(crate) invs: &'a [Limbs],
    pub(crate) marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus> Operation<S> for AffineLadderFusedPass2Op<'_, M> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let len = self.xs.len();
        let w = S::U64_LANES;
        let k2 = const { field29::dominating_multiple::<M>(2) };
        let k5 = const { field29::dominating_multiple::<M>(5) };
        let one = Field29::splat_limbs(simd, &M::R);
        let zero = Field29([simd.u64_splat(0); field29::LIMBS]);
        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let dx = Field29::load_lanes(simd, &self.xs[offset..offset + take]);
            let py = Field29::load_lanes(simd, &self.ys[offset..offset + take]);
            let h = Field29::load_lanes(simd, &self.hs[offset..offset + take]);
            let r = Field29::load_lanes(simd, &self.rs[offset..offset + take]);
            let h2 = Field29::load_lanes(simd, &self.h2s[offset..offset + take]);
            let inv = Field29::load_lanes(simd, &self.invs[offset..offset + take]);

            let a = py.mul::<M>(simd, inv.shl5(simd)).canonical::<M>(simd);
            let b = a.mul::<M>(simd, h.shl5(simd)).canonical::<M>(simd);
            let c = b.mul::<M>(simd, h2.shl5(simd)).canonical::<M>(simd);
            let lambda = c.sub(simd, r, &k2).canonical::<M>(simd);
            let lambda32 = lambda.shl5(simd);

            let bl = b.mul::<M>(simd, lambda32);
            let bl2 = bl.add(simd, bl);
            let x_new = dx.add(simd, bl2.add(simd, bl2)).canonical::<M>(simd);

            let al = a.mul::<M>(simd, lambda32);
            let al2 = al.add(simd, al);
            let factor = one.add(simd, al2.add(simd, al2)).canonical::<M>(simd);
            let lam_c = lambda.add(simd, c).canonical::<M>(simd);
            let prod = factor.mul::<M>(simd, lam_c.shl5(simd));
            let y_new = zero.sub(simd, py.add(simd, prod), &k5).canonical::<M>(simd);

            x_new.store_lanes(simd, &mut self.xs[offset..offset + take]);
            y_new.store_lanes(simd, &mut self.ys[offset..offset + take]);
            offset += take;
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let len = self.xs.len();
        let w = S::U64_LANES;
        let k2 = const { field52::dominating_multiple::<M>(2) };
        let k5 = const { field52::dominating_multiple::<M>(5) };
        let one = Field52::splat_limbs(simd, &M::R);
        let zero = Field52([simd.u64_splat(0); field52::LIMBS]);
        let mut offset = 0;
        while offset < len {
            let take = (len - offset).min(w);
            let dx = Field52::load_lanes(simd, &self.xs[offset..offset + take]);
            let py = Field52::load_lanes(simd, &self.ys[offset..offset + take]);
            let h = Field52::load_lanes(simd, &self.hs[offset..offset + take]);
            let r = Field52::load_lanes(simd, &self.rs[offset..offset + take]);
            let h2 = Field52::load_lanes(simd, &self.h2s[offset..offset + take]);
            let inv = Field52::load_lanes(simd, &self.invs[offset..offset + take]);

            let a = py.mul::<M>(simd, inv.shl4(simd)).canonical::<M>(simd);
            let b = a.mul::<M>(simd, h.shl4(simd)).canonical::<M>(simd);
            let c = b.mul::<M>(simd, h2.shl4(simd)).canonical::<M>(simd);
            let lambda = c.sub(simd, r, &k2).canonical::<M>(simd);
            let lambda16 = lambda.shl4(simd);

            let bl = b.mul::<M>(simd, lambda16);
            let bl2 = bl.add(simd, bl);
            let x_new = dx.add(simd, bl2.add(simd, bl2)).canonical::<M>(simd);

            let al = a.mul::<M>(simd, lambda16);
            let al2 = al.add(simd, al);
            let factor = one.add(simd, al2.add(simd, al2)).canonical::<M>(simd);
            let lam_c = lambda.add(simd, c).canonical::<M>(simd);
            let prod = factor.mul::<M>(simd, lam_c.shl4(simd));
            let y_new = zero.sub(simd, py.add(simd, prod), &k5).canonical::<M>(simd);

            x_new.store_lanes(simd, &mut self.xs[offset..offset + take]);
            y_new.store_lanes(simd, &mut self.ys[offset..offset + take]);
            offset += take;
        }
    }
}

/// Dispatches pass 1 of fused `2P + D`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn affine_ladder_fused_pass1<M: PrimeModulus>(
    pxs: &[Limbs],
    pys: &[Limbs],
    dxs: &[Limbs],
    dys: &[Limbs],
    hs: &mut [Limbs],
    rs: &mut [Limbs],
    h2s: &mut [Limbs],
    denoms: &mut [Limbs],
) {
    zakura_simd::dispatch(AffineLadderFusedPass1Op::<M> {
        pxs,
        pys,
        dxs,
        dys,
        hs,
        rs,
        h2s,
        denoms,
        marker: PhantomData,
    });
}

/// Dispatches pass 2 of fused `2P + D`.
#[inline]
pub(crate) fn affine_ladder_fused_pass2<M: PrimeModulus>(
    xs: &mut [Limbs],
    ys: &mut [Limbs],
    hs: &[Limbs],
    rs: &[Limbs],
    h2s: &[Limbs],
    invs: &[Limbs],
) {
    zakura_simd::dispatch(AffineLadderFusedPass2Op::<M> {
        xs,
        ys,
        hs,
        rs,
        h2s,
        invs,
        marker: PhantomData,
    });
}
