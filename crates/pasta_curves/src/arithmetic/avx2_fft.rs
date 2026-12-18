//! Multi-lane SIMD radix-2 FFT butterflies for the Pasta fields.
//!
//! Runs decimation-in-time butterflies via [`super::simd_field`] (`zakura_simd`),
//! automatically dispatching to portable radix-2^29 vectors (`Field29`) across
//! NEON, AVX2, and Scalar, and 5x52-bit AVX-512IFMA (`Field52`) on `X86V4C`
//! with zero `unsafe`.

use alloc::vec::Vec;

use zakura_simd::{Operation, Simd, X86V4C};

use super::simd_field::{Field29, Field52, MAX_LANES, kp29, kp52, pasta_limbs29, pasta_limbs52};

/// Maximum depth-first block stages; keeps values below `62p < 2^260`.
const MAX_STAGES: usize = 29;

/// Twiddles of one transform length, stored as canonical Montgomery limbs of
/// `32 * w^(j * 2^level)` per level.
#[derive(Clone, Default)]
pub struct Twiddles {
    log_n: u32,
    levels: Vec<Vec<[u64; 4]>>,
}

impl core::fmt::Debug for Twiddles {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Twiddles")
            .field("log_n", &self.log_n)
            .finish_non_exhaustive()
    }
}

impl Twiddles {
    /// Builds the tables from `twiddles[j] = w^j` (`j < n / 2`), given each
    /// twiddle's canonical Montgomery limbs scaled by 32 (`scaled`).
    pub(crate) fn new(n: usize, scaled: impl Fn(usize) -> [u64; 4], _one: [u64; 4]) -> Self {
        assert!(n.is_power_of_two() && n >= 8);
        let log_n = n.trailing_zeros();
        let mut levels = Vec::with_capacity(log_n as usize);
        let mut half = n / 2;
        let mut stride = 1;
        while half >= 1 {
            levels.push((0..half).map(|j| scaled(j * stride)).collect());
            half /= 2;
            stride *= 2;
        }
        Twiddles { log_n, levels }
    }

    /// The transform length.
    pub(crate) fn len(&self) -> usize {
        1 << self.log_n
    }
}

/// Reusable scratch buffer for [`butterflies`] and [`zero_padded`].
///
/// Stores 5 `u64` words per element (either two 29-bit limbs packed per word
/// for [`Field29`], or five 52-bit limbs for [`Field52`]), grouped in
/// `S::U64_LANES`-wide limb-major blocks.
#[derive(Debug, Default)]
pub struct Scratch(Vec<u64>);

// -----------------------------------------------------------------------------
// Block load/store helpers (5 * S::U64_LANES u64s per block)
// -----------------------------------------------------------------------------

#[inline(always)]
fn load_block29<S: Simd>(simd: S, block: &[u64]) -> Field29<S> {
    let w = S::U64_LANES;
    let lo = simd.u64_splat(0xFFFF_FFFF);
    let w0 = simd.u64_load(&block[0..w]);
    let w1 = simd.u64_load(&block[w..2 * w]);
    let w2 = simd.u64_load(&block[2 * w..3 * w]);
    let w3 = simd.u64_load(&block[3 * w..4 * w]);
    let w4 = simd.u64_load(&block[4 * w..5 * w]);
    Field29([
        simd.u64_and(w0, lo),
        simd.u64_shr::<32>(w0),
        simd.u64_and(w1, lo),
        simd.u64_shr::<32>(w1),
        simd.u64_and(w2, lo),
        simd.u64_shr::<32>(w2),
        simd.u64_and(w3, lo),
        simd.u64_shr::<32>(w3),
        w4,
    ])
}

#[inline(always)]
fn store_block29<S: Simd>(simd: S, v: Field29<S>, block: &mut [u64]) {
    let w = S::U64_LANES;
    let l = v.0;
    simd.u64_store(
        simd.u64_or(l[0], simd.u64_shl::<32>(l[1])),
        &mut block[0..w],
    );
    simd.u64_store(
        simd.u64_or(l[2], simd.u64_shl::<32>(l[3])),
        &mut block[w..2 * w],
    );
    simd.u64_store(
        simd.u64_or(l[4], simd.u64_shl::<32>(l[5])),
        &mut block[2 * w..3 * w],
    );
    simd.u64_store(
        simd.u64_or(l[6], simd.u64_shl::<32>(l[7])),
        &mut block[3 * w..4 * w],
    );
    simd.u64_store(l[8], &mut block[4 * w..5 * w]);
}

#[inline(always)]
fn load_block52<S: X86V4C>(simd: S, block: &[u64]) -> Field52<S> {
    let w = S::U64_LANES;
    Field52([
        simd.u64_load(&block[0..w]),
        simd.u64_load(&block[w..2 * w]),
        simd.u64_load(&block[2 * w..3 * w]),
        simd.u64_load(&block[3 * w..4 * w]),
        simd.u64_load(&block[4 * w..5 * w]),
    ])
}

#[inline(always)]
fn store_block52<S: X86V4C>(simd: S, v: Field52<S>, block: &mut [u64]) {
    let w = S::U64_LANES;
    simd.u64_store(v.0[0], &mut block[0..w]);
    simd.u64_store(v.0[1], &mut block[w..2 * w]);
    simd.u64_store(v.0[2], &mut block[2 * w..3 * w]);
    simd.u64_store(v.0[3], &mut block[3 * w..4 * w]);
    simd.u64_store(v.0[4], &mut block[4 * w..5 * w]);
}

// -----------------------------------------------------------------------------
// Depth-first block recursion (radix-4 / radix-2)
// -----------------------------------------------------------------------------

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline)]
fn recurse29<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    simd: S,
    blocks: &mut [u64],
    completed: usize,
    level: usize,
    levels: &[Vec<[u64; 4]>],
    k2: &[u64; 9],
) {
    let w = S::U64_LANES;
    let stride = 5 * w;
    let total = blocks.len() / stride;
    if total <= completed {
        return;
    }

    let stages = (total / completed).trailing_zeros() as usize;
    let mut size = completed;
    let mut lvl = level + stages;

    // If the number of remaining stages is odd, run one radix-2 stage first so
    // every remaining pair of stages can run fused radix-4 butterflies.
    if !stages.is_multiple_of(2) {
        let half = size;
        size *= 2;
        lvl -= 1;
        let table = &levels[lvl];
        for node in blocks.chunks_exact_mut(size * stride) {
            let (left, right) = node.split_at_mut(half * stride);
            for b in 0..half {
                let off = b * stride;
                let a = load_block29(simd, &left[off..off + stride]);
                let r = load_block29(simd, &right[off..off + stride]);
                let tw = Field29::load_lanes(simd, &table[b * w..(b + 1) * w]);
                let t = r.mul::<P0, P1, P2, P3>(simd, tw);
                store_block29(simd, a.add(simd, t), &mut left[off..off + stride]);
                store_block29(simd, a.sub(simd, t, k2), &mut right[off..off + stride]);
            }
        }
    }

    while size < total {
        let q = size;
        size *= 4;
        lvl -= 2;
        let inner = &levels[lvl + 1];
        let outer = &levels[lvl];
        let q_elems = q * w;
        for node in blocks.chunks_exact_mut(size * stride) {
            let (half0, half1) = node.split_at_mut(2 * q * stride);
            let (q0, q1) = half0.split_at_mut(q * stride);
            let (q2, q3) = half1.split_at_mut(q * stride);
            for b in 0..q {
                let off = b * stride;
                let tw1 = Field29::load_lanes(simd, &inner[b * w..(b + 1) * w]);
                let a = load_block29(simd, &q0[off..off + stride]);
                let t = load_block29(simd, &q1[off..off + stride]).mul::<P0, P1, P2, P3>(simd, tw1);
                let a1 = a.add(simd, t);
                let b1 = a.sub(simd, t, k2);

                let c = load_block29(simd, &q2[off..off + stride]);
                let t = load_block29(simd, &q3[off..off + stride]).mul::<P0, P1, P2, P3>(simd, tw1);
                let c1 = c.add(simd, t);
                let d1 = c.sub(simd, t, k2);

                let tw0 = Field29::load_lanes(simd, &outer[b * w..(b + 1) * w]);
                let t = c1.mul::<P0, P1, P2, P3>(simd, tw0);
                store_block29(simd, a1.add(simd, t), &mut q0[off..off + stride]);
                store_block29(simd, a1.sub(simd, t, k2), &mut q2[off..off + stride]);

                let tw0h =
                    Field29::load_lanes(simd, &outer[q_elems + b * w..q_elems + (b + 1) * w]);
                let t = d1.mul::<P0, P1, P2, P3>(simd, tw0h);
                store_block29(simd, b1.add(simd, t), &mut q1[off..off + stride]);
                store_block29(simd, b1.sub(simd, t, k2), &mut q3[off..off + stride]);
            }
        }
    }
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline)]
fn recurse52<S: X86V4C, const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    simd: S,
    blocks: &mut [u64],
    completed: usize,
    level: usize,
    levels: &[Vec<[u64; 4]>],
    k2: &[u64; 5],
) {
    let w = S::U64_LANES;
    let stride = 5 * w;
    let total = blocks.len() / stride;
    if total <= completed {
        return;
    }

    let stages = (total / completed).trailing_zeros() as usize;
    let mut size = completed;
    let mut lvl = level + stages;

    if !stages.is_multiple_of(2) {
        let half = size;
        size *= 2;
        lvl -= 1;
        let table = &levels[lvl];
        for node in blocks.chunks_exact_mut(size * stride) {
            let (left, right) = node.split_at_mut(half * stride);
            for b in 0..half {
                let off = b * stride;
                let a = load_block52(simd, &left[off..off + stride]);
                let r = load_block52(simd, &right[off..off + stride]);
                let tw = Field52::load_lanes(simd, &table[b * w..(b + 1) * w])
                    .halve_canonical::<P0, P1, P2, P3>(simd);
                let t = r.mul::<P0, P1, P2, P3>(simd, tw);
                store_block52(simd, a.add(simd, t), &mut left[off..off + stride]);
                store_block52(simd, a.sub(simd, t, k2), &mut right[off..off + stride]);
            }
        }
    }

    while size < total {
        let q = size;
        size *= 4;
        lvl -= 2;
        let inner = &levels[lvl + 1];
        let outer = &levels[lvl];
        let q_elems = q * w;
        for node in blocks.chunks_exact_mut(size * stride) {
            let (half0, half1) = node.split_at_mut(2 * q * stride);
            let (q0, q1) = half0.split_at_mut(q * stride);
            let (q2, q3) = half1.split_at_mut(q * stride);
            for b in 0..q {
                let off = b * stride;
                let tw1 = Field52::load_lanes(simd, &inner[b * w..(b + 1) * w])
                    .halve_canonical::<P0, P1, P2, P3>(simd);
                let a = load_block52(simd, &q0[off..off + stride]);
                let t = load_block52(simd, &q1[off..off + stride]).mul::<P0, P1, P2, P3>(simd, tw1);
                let a1 = a.add(simd, t);
                let b1 = a.sub(simd, t, k2);

                let c = load_block52(simd, &q2[off..off + stride]);
                let t = load_block52(simd, &q3[off..off + stride]).mul::<P0, P1, P2, P3>(simd, tw1);
                let c1 = c.add(simd, t);
                let d1 = c.sub(simd, t, k2);

                let tw0 = Field52::load_lanes(simd, &outer[b * w..(b + 1) * w])
                    .halve_canonical::<P0, P1, P2, P3>(simd);
                let t = c1.mul::<P0, P1, P2, P3>(simd, tw0);
                store_block52(simd, a1.add(simd, t), &mut q0[off..off + stride]);
                store_block52(simd, a1.sub(simd, t, k2), &mut q2[off..off + stride]);

                let tw0h =
                    Field52::load_lanes(simd, &outer[q_elems + b * w..q_elems + (b + 1) * w])
                        .halve_canonical::<P0, P1, P2, P3>(simd);
                let t = d1.mul::<P0, P1, P2, P3>(simd, tw0h);
                store_block52(simd, b1.add(simd, t), &mut q1[off..off + stride]);
                store_block52(simd, b1.sub(simd, t, k2), &mut q3[off..off + stride]);
            }
        }
    }
}

/// Runs one small DIT stage (`half < S::U64_LANES`) across `values` using
/// full-width SIMD vectors across independent sub-nodes.
#[inline(always)]
fn small_stage29<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    simd: S,
    values: &mut [[u64; 4]],
    half: usize,
    table: &[[u64; 4]],
    k2: &[u64; 9],
) {
    let w = S::U64_LANES;
    let total_butterflies = values.len() / 2;
    let mut b = 0;
    while b < total_butterflies {
        let mut l_buf = [[0u64; 4]; MAX_LANES];
        let mut r_buf = [[0u64; 4]; MAX_LANES];
        let mut tw_buf = [[0u64; 4]; MAX_LANES];
        for lane in 0..w {
            let idx = b + lane;
            let node = idx / half;
            let j = idx % half;
            let base = node * 2 * half + j;
            l_buf[lane] = values[base];
            r_buf[lane] = values[base + half];
            tw_buf[lane] = table[j];
        }
        let a = Field29::load_lanes(simd, &l_buf[..w]);
        let r = Field29::load_lanes(simd, &r_buf[..w]);
        let tw = Field29::load_lanes(simd, &tw_buf[..w]);
        let t = r.mul::<P0, P1, P2, P3>(simd, tw);
        a.add(simd, t)
            .canonical::<P0, P1, P2, P3>(simd)
            .store_lanes(simd, &mut l_buf[..w]);
        a.sub(simd, t, k2)
            .canonical::<P0, P1, P2, P3>(simd)
            .store_lanes(simd, &mut r_buf[..w]);
        for lane in 0..w {
            let idx = b + lane;
            let node = idx / half;
            let j = idx % half;
            let base = node * 2 * half + j;
            values[base] = l_buf[lane];
            values[base + half] = r_buf[lane];
        }
        b += w;
    }
}

/// `Field52` counterpart of [`small_stage29`].
#[inline(always)]
fn small_stage52<S: X86V4C, const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    simd: S,
    values: &mut [[u64; 4]],
    half: usize,
    table: &[[u64; 4]],
    k2: &[u64; 5],
) {
    let w = S::U64_LANES;
    let total_butterflies = values.len() / 2;
    let mut b = 0;
    while b < total_butterflies {
        let mut l_buf = [[0u64; 4]; MAX_LANES];
        let mut r_buf = [[0u64; 4]; MAX_LANES];
        let mut tw_buf = [[0u64; 4]; MAX_LANES];
        for lane in 0..w {
            let idx = b + lane;
            let node = idx / half;
            let j = idx % half;
            let base = node * 2 * half + j;
            l_buf[lane] = values[base];
            r_buf[lane] = values[base + half];
            tw_buf[lane] = table[j];
        }
        let a = Field52::load_lanes(simd, &l_buf[..w]);
        let r = Field52::load_lanes(simd, &r_buf[..w]);
        let tw = Field52::load_lanes(simd, &tw_buf[..w]).halve_canonical::<P0, P1, P2, P3>(simd);
        let t = r.mul::<P0, P1, P2, P3>(simd, tw);
        a.add(simd, t)
            .canonical::<P0, P1, P2, P3>(simd)
            .store_lanes(simd, &mut l_buf[..w]);
        a.sub(simd, t, k2)
            .canonical::<P0, P1, P2, P3>(simd)
            .store_lanes(simd, &mut r_buf[..w]);
        for lane in 0..w {
            let idx = b + lane;
            let node = idx / half;
            let j = idx % half;
            let base = node * 2 * half + j;
            values[base] = l_buf[lane];
            values[base + half] = r_buf[lane];
        }
        b += w;
    }
}

struct ButterfliesOp<'a, const P0: u64, const P1: u64, const P2: u64, const P3: u64> {
    values: &'a mut [[u64; 4]],
    completed: usize,
    level: usize,
    tw: &'a Twiddles,
    scratch: &'a mut Scratch,
}

impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64> Operation<S>
    for ButterfliesOp<'_, P0, P1, P2, P3>
{
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let w = S::U64_LANES;
        let len = self.values.len();
        let k2 = const { kp29(&pasta_limbs29(&[P0, P1, P2, P3]), 2) };

        // Run any stages with `half < w` directly across sub-nodes.
        let mut comp = self.completed;
        while comp < w {
            let node_len = comp * 2;
            let cur_level = self.level + (len / node_len).trailing_zeros() as usize;
            small_stage29::<S, P0, P1, P2, P3>(
                simd,
                self.values,
                comp,
                &self.tw.levels[cur_level],
                &k2,
            );
            comp *= 2;
        }
        if comp == len {
            return;
        }

        let stride = 5 * w;
        let blocks = &mut self.scratch.0;
        blocks.clear();
        blocks.resize((len / w) * stride, 0);
        for (b, chunk) in self.values.chunks_exact(w).enumerate() {
            let v = Field29::load_lanes(simd, chunk);
            store_block29(simd, v, &mut blocks[b * stride..(b + 1) * stride]);
        }

        recurse29::<S, P0, P1, P2, P3>(simd, blocks, comp / w, self.level, &self.tw.levels, &k2);

        for (b, chunk) in self.values.chunks_exact_mut(w).enumerate() {
            let v = load_block29(simd, &blocks[b * stride..(b + 1) * stride]);
            v.canonical::<P0, P1, P2, P3>(simd).store_lanes(simd, chunk);
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let len = self.values.len();
        let k2 = const { kp52(&pasta_limbs52(&[P0, P1, P2, P3]), 2) };

        let mut comp = self.completed;
        while comp < w {
            let node_len = comp * 2;
            let cur_level = self.level + (len / node_len).trailing_zeros() as usize;
            small_stage52::<S, P0, P1, P2, P3>(
                simd,
                self.values,
                comp,
                &self.tw.levels[cur_level],
                &k2,
            );
            comp *= 2;
        }
        if comp == len {
            return;
        }

        let stride = 5 * w;
        let blocks = &mut self.scratch.0;
        blocks.clear();
        blocks.resize((len / w) * stride, 0);
        for (b, chunk) in self.values.chunks_exact(w).enumerate() {
            let v = Field52::load_lanes(simd, chunk);
            store_block52(simd, v, &mut blocks[b * stride..(b + 1) * stride]);
        }

        recurse52::<S, P0, P1, P2, P3>(simd, blocks, comp / w, self.level, &self.tw.levels, &k2);

        for (b, chunk) in self.values.chunks_exact_mut(w).enumerate() {
            let v = load_block52(simd, &blocks[b * stride..(b + 1) * stride]);
            v.canonical::<P0, P1, P2, P3>(simd).store_lanes(simd, chunk);
        }
    }
}

/// Runs the decimation-in-time butterflies of a node at `level` (length
/// `values.len() = n / 2^level`) whose sub-nodes of length `completed` are
/// already transformed.
///
/// `values` holds canonical Montgomery limbs and receives canonical outputs.
/// Returns `false`, without touching `values`, for shapes this kernel does not
/// cover.
pub(crate) fn butterflies<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    values: &mut [[u64; 4]],
    completed: usize,
    level: usize,
    tw: &Twiddles,
    scratch: &mut Scratch,
) -> bool {
    let len = values.len();
    if !len.is_power_of_two()
        || len < 16
        || !completed.is_power_of_two()
        || completed > len
        || len << level != tw.len()
    {
        return false;
    }
    if completed == len {
        return true;
    }
    let stages = (len / completed.max(4)).trailing_zeros() as usize;
    if stages > MAX_STAGES {
        return false;
    }
    zakura_simd::dispatch(ButterfliesOp::<P0, P1, P2, P3> {
        values,
        completed,
        level,
        tw,
        scratch,
    });
    true
}

/// Whether [`zero_padded`] covers `n = 2^log_n` coefficients for `tw`.
pub(crate) fn zero_padded_applies(log_n: u32, tw: &Twiddles) -> bool {
    let n = 1usize << log_n;
    tw.log_n >= log_n + 2 && n >= 2 && (log_n as usize) <= MAX_STAGES + 1
}

struct ZeroPaddedOp<'a, const P0: u64, const P1: u64, const P2: u64, const P3: u64> {
    values: &'a mut [[u64; 4]],
    log_n: u32,
    tw: &'a Twiddles,
    scratch: &'a mut Scratch,
}

impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64> Operation<S>
    for ZeroPaddedOp<'_, P0, P1, P2, P3>
{
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let w = S::U64_LANES;
        let n = 1usize << self.log_n;
        let big = self.tw.len();
        let ext = big / n;
        let k2 = const { kp29(&pasta_limbs29(&[P0, P1, P2, P3]), 2) };
        let first = (self.log_n - 1) as usize;
        let table = &self.tw.levels[first];
        let reverse = |i: usize| i.reverse_bits() >> (usize::BITS - self.log_n);

        // Materialize the first retained stage (nodes of length `2 * ext`).
        if ext >= w {
            let stride = 5 * w;
            let blocks = &mut self.scratch.0;
            blocks.clear();
            blocks.resize((big / w) * stride, 0);
            let blocks_per_half = ext / w;
            for pair in 0..n / 2 {
                let a = Field29::splat_limbs(simd, &self.values[reverse(2 * pair)]);
                let b = Field29::splat_limbs(simd, &self.values[reverse(2 * pair + 1)]);
                let pair_base = pair * 2 * blocks_per_half * stride;
                let (lo, hi) = blocks[pair_base..pair_base + 2 * blocks_per_half * stride]
                    .split_at_mut(blocks_per_half * stride);
                for j in 0..blocks_per_half {
                    let off = j * stride;
                    let tw = Field29::load_lanes(simd, &table[j * w..(j + 1) * w]);
                    let t = b.mul::<P0, P1, P2, P3>(simd, tw);
                    store_block29(simd, a.add(simd, t), &mut lo[off..off + stride]);
                    store_block29(simd, a.sub(simd, t, &k2), &mut hi[off..off + stride]);
                }
            }
            recurse29::<S, P0, P1, P2, P3>(
                simd,
                blocks,
                2 * blocks_per_half,
                0,
                &self.tw.levels,
                &k2,
            );
            for (b, chunk) in self.values.chunks_exact_mut(w).enumerate() {
                let v = load_block29(simd, &blocks[b * stride..(b + 1) * stride]);
                v.canonical::<P0, P1, P2, P3>(simd).store_lanes(simd, chunk);
            }
        } else {
            // Only reached when `ext == 4` and `w == 8`.
            let stride = 5 * w;
            let blocks = &mut self.scratch.0;
            blocks.clear();
            blocks.resize((big / w) * stride, 0);
            let mut left_buf = [[0u64; 4]; MAX_LANES];
            let mut right_buf = [[0u64; 4]; MAX_LANES];
            let mut tw_buf = [[0u64; 4]; MAX_LANES];
            tw_buf[..ext].copy_from_slice(&table[..ext]);
            tw_buf[ext..2 * ext].copy_from_slice(&table[..ext]);
            let tw = Field29::load_lanes(simd, &tw_buf[..w]);
            // Two pairs (4 coefficients) fill one `w`-lane vector of `lo` and `hi`.
            let pairs_per_vec = w / ext;
            debug_assert_eq!(pairs_per_vec, 2);
            let mut pair = 0;
            while pair < n / 2 {
                for p_idx in 0..pairs_per_vec {
                    let l_val = self.values[reverse(2 * (pair + p_idx))];
                    let r_val = self.values[reverse(2 * (pair + p_idx) + 1)];
                    for j in 0..ext {
                        left_buf[p_idx * ext + j] = l_val;
                        right_buf[p_idx * ext + j] = r_val;
                    }
                }
                let a = Field29::load_lanes(simd, &left_buf[..w]);
                let b = Field29::load_lanes(simd, &right_buf[..w]);
                let t = b.mul::<P0, P1, P2, P3>(simd, tw);
                let mut sum_out = [[0u64; 4]; MAX_LANES];
                let mut diff_out = [[0u64; 4]; MAX_LANES];
                a.add(simd, t)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut sum_out[..w]);
                a.sub(simd, t, &k2)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut diff_out[..w]);
                for p_idx in 0..pairs_per_vec {
                    let mut node = [[0u64; 4]; MAX_LANES];
                    node[..ext].copy_from_slice(&sum_out[p_idx * ext..(p_idx + 1) * ext]);
                    node[ext..2 * ext].copy_from_slice(&diff_out[p_idx * ext..(p_idx + 1) * ext]);
                    let b_idx = pair + p_idx;
                    let v = Field29::load_lanes(simd, &node[..w]);
                    store_block29(simd, v, &mut blocks[b_idx * stride..(b_idx + 1) * stride]);
                }
                pair += pairs_per_vec;
            }
            recurse29::<S, P0, P1, P2, P3>(simd, blocks, 1, 0, &self.tw.levels, &k2);
            for (b, chunk) in self.values.chunks_exact_mut(w).enumerate() {
                let v = load_block29(simd, &blocks[b * stride..(b + 1) * stride]);
                v.canonical::<P0, P1, P2, P3>(simd).store_lanes(simd, chunk);
            }
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let n = 1usize << self.log_n;
        let big = self.tw.len();
        let ext = big / n;
        let k2 = const { kp52(&pasta_limbs52(&[P0, P1, P2, P3]), 2) };
        let first = (self.log_n - 1) as usize;
        let table = &self.tw.levels[first];
        let reverse = |i: usize| i.reverse_bits() >> (usize::BITS - self.log_n);
        let stride = 5 * w;
        let blocks = &mut self.scratch.0;
        blocks.clear();
        blocks.resize((big / w) * stride, 0);

        if ext >= w {
            let blocks_per_half = ext / w;
            for pair in 0..n / 2 {
                let a = Field52::splat_limbs(simd, &self.values[reverse(2 * pair)]);
                let b = Field52::splat_limbs(simd, &self.values[reverse(2 * pair + 1)]);
                let pair_base = pair * 2 * blocks_per_half * stride;
                let (lo, hi) = blocks[pair_base..pair_base + 2 * blocks_per_half * stride]
                    .split_at_mut(blocks_per_half * stride);
                for j in 0..blocks_per_half {
                    let off = j * stride;
                    let tw = Field52::load_lanes(simd, &table[j * w..(j + 1) * w])
                        .halve_canonical::<P0, P1, P2, P3>(simd);
                    let t = b.mul::<P0, P1, P2, P3>(simd, tw);
                    store_block52(simd, a.add(simd, t), &mut lo[off..off + stride]);
                    store_block52(simd, a.sub(simd, t, &k2), &mut hi[off..off + stride]);
                }
            }
            recurse52::<S, P0, P1, P2, P3>(
                simd,
                blocks,
                2 * blocks_per_half,
                0,
                &self.tw.levels,
                &k2,
            );
        } else {
            // `ext == 4`, `w == 8`: two pairs per 8-lane vector, each producing
            // one 8-element node (`[lo0..lo3, hi0..hi3]`).
            let mut left_buf = [[0u64; 4]; MAX_LANES];
            let mut right_buf = [[0u64; 4]; MAX_LANES];
            let mut tw_buf = [[0u64; 4]; MAX_LANES];
            tw_buf[..ext].copy_from_slice(&table[..ext]);
            tw_buf[ext..2 * ext].copy_from_slice(&table[..ext]);
            let tw =
                Field52::load_lanes(simd, &tw_buf[..w]).halve_canonical::<P0, P1, P2, P3>(simd);
            let pairs_per_vec = w / ext;
            debug_assert_eq!(pairs_per_vec, 2);
            let mut pair = 0;
            while pair < n / 2 {
                for p_idx in 0..pairs_per_vec {
                    let l_val = self.values[reverse(2 * (pair + p_idx))];
                    let r_val = self.values[reverse(2 * (pair + p_idx) + 1)];
                    for j in 0..ext {
                        left_buf[p_idx * ext + j] = l_val;
                        right_buf[p_idx * ext + j] = r_val;
                    }
                }
                let a = Field52::load_lanes(simd, &left_buf[..w]);
                let b = Field52::load_lanes(simd, &right_buf[..w]);
                let t = b.mul::<P0, P1, P2, P3>(simd, tw);
                let mut sum_out = [[0u64; 4]; MAX_LANES];
                let mut diff_out = [[0u64; 4]; MAX_LANES];
                a.add(simd, t)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut sum_out[..w]);
                a.sub(simd, t, &k2)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut diff_out[..w]);
                for p_idx in 0..pairs_per_vec {
                    let mut node = [[0u64; 4]; MAX_LANES];
                    node[..ext].copy_from_slice(&sum_out[p_idx * ext..(p_idx + 1) * ext]);
                    node[ext..2 * ext].copy_from_slice(&diff_out[p_idx * ext..(p_idx + 1) * ext]);
                    let b_idx = pair + p_idx;
                    let v = Field52::load_lanes(simd, &node[..w]);
                    store_block52(simd, v, &mut blocks[b_idx * stride..(b_idx + 1) * stride]);
                }
                pair += pairs_per_vec;
            }
            recurse52::<S, P0, P1, P2, P3>(simd, blocks, 1, 0, &self.tw.levels, &k2);
        }

        for (b, chunk) in self.values.chunks_exact_mut(w).enumerate() {
            let v = load_block52(simd, &blocks[b * stride..(b + 1) * stride]);
            v.canonical::<P0, P1, P2, P3>(simd).store_lanes(simd, chunk);
        }
    }
}

/// The forward FFT of `n = 2^log_n` coefficients zero-padded to the transform
/// length `N = tw.len()`.
pub(crate) fn zero_padded<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    values: &mut [[u64; 4]],
    log_n: u32,
    tw: &Twiddles,
    scratch: &mut Scratch,
) {
    assert!(zero_padded_applies(log_n, tw));
    assert_eq!(values.len(), tw.len());
    zakura_simd::dispatch(ZeroPaddedOp::<P0, P1, P2, P3> {
        values,
        log_n,
        tw,
        scratch,
    });
}

/// A Pasta field whose FFT butterflies can run in [`butterflies`].
#[allow(dead_code)]
pub(crate) trait Avx2FftField: ff::PrimeField + 'static {
    /// Canonical Montgomery limbs.
    fn fft_limbs(&self) -> [u64; 4];
    /// [`butterflies`] for this field.
    fn fft_butterflies(
        values: &mut [Self],
        completed: usize,
        level: usize,
        tw: &Twiddles,
        scratch: &mut Scratch,
    ) -> bool;
    /// [`zero_padded`] for this field; `values` has the transform length.
    fn fft_zero_padded(values: &mut [Self], log_n: u32, tw: &Twiddles, scratch: &mut Scratch);
}

/// Builds [`Twiddles`] from a scalar table `twiddles[j] = w^j`, `j < n / 2`.
#[allow(dead_code)]
pub(crate) fn twiddles_for<F: Avx2FftField>(twiddles: &[F]) -> Option<Twiddles> {
    let n = twiddles.len() * 2;
    if !n.is_power_of_two() || n < 16 {
        return None;
    }
    let thirty_two = F::from(32);
    Some(Twiddles::new(
        n,
        |j| (twiddles[j] * thirty_two).fft_limbs(),
        thirty_two.fft_limbs(),
    ))
}

/// Builds [`Twiddles`] directly from an [`Fp`](crate::Fp) scalar table.
pub(crate) fn twiddles_for_fp(twiddles: &[crate::Fp]) -> Option<Twiddles> {
    let n = twiddles.len() * 2;
    if !n.is_power_of_two() || n < 16 {
        return None;
    }
    let thirty_two = crate::Fp::from(32);
    Some(Twiddles::new(
        n,
        |j| (twiddles[j] * thirty_two).0,
        thirty_two.0,
    ))
}

/// Builds [`Twiddles`] directly from an [`Fq`](crate::Fq) scalar table.
pub(crate) fn twiddles_for_fq(twiddles: &[crate::Fq]) -> Option<Twiddles> {
    let n = twiddles.len() * 2;
    if !n.is_power_of_two() || n < 16 {
        return None;
    }
    let thirty_two = crate::Fq::from(32);
    Some(Twiddles::new(
        n,
        |j| (twiddles[j] * thirty_two).0,
        thirty_two.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fp, Fq};
    use ff::{Field, PrimeField};
    use rand::SeedableRng;
    use rand_xorshift::XorShiftRng;
    use zakura_simd::{check_consistent, check_dispatch};

    use super::super::simd_field::{PALLAS_MODULUS, VESTA_MODULUS};

    /// The scalar DIT recursion of `halo2_proofs` (after the bit reversal).
    fn reference<F: Field>(v: &mut [F], completed: usize, chunk: usize, tw: &[F]) {
        let n = v.len();
        if n == completed {
            return;
        }
        let (l, r) = v.split_at_mut(n / 2);
        if n / 2 > completed {
            reference(l, completed, chunk * 2, tw);
            reference(r, completed, chunk * 2, tw);
        }
        for (j, (a, b)) in l.iter_mut().zip(r.iter_mut()).enumerate() {
            let t = *b * tw[j * chunk];
            *b = *a - t;
            *a += t;
        }
    }

    macro_rules! fft_tests {
        ($mod_name:ident, $field:ty, $p:expr, $tw_fn:ident) => {
            mod $mod_name {
                use super::*;
                const P: [u64; 4] = $p;

                #[test]
                fn butterflies_match_scalar_across_all_backends() {
                    let mut rng = XorShiftRng::from_seed([7; 16]);
                    for log_n in [4u32, 5, 6, 8, 10] {
                        let n = 1usize << log_n;
                        let mut omega = <$field>::ROOT_OF_UNITY;
                        for _ in log_n..<$field>::S {
                            omega = omega.square();
                        }
                        let tw: Vec<$field> =
                            (0..n / 2).map(|j| omega.pow_vartime([j as u64])).collect();
                        let tables = $tw_fn(&tw).unwrap();
                        for completed in [1usize, 2, 4, 8, 16] {
                            for level in 0..3usize {
                                let len = n >> level;
                                if len < 16 || completed > len {
                                    continue;
                                }
                                let values: Vec<$field> = (0..len)
                                    .map(|i| match i % 7 {
                                        0 => -<$field>::ONE,
                                        1 => <$field>::ZERO,
                                        _ => <$field>::random(&mut rng),
                                    })
                                    .collect();
                                let mut expected = values.clone();
                                reference(&mut expected, completed, 1 << level, &tw);
                                let expected_limbs: Vec<[u64; 4]> =
                                    expected.iter().map(|v| v.0).collect();
                                let input_limbs: Vec<[u64; 4]> =
                                    values.iter().map(|v| v.0).collect();

                                #[derive(Clone, Copy)]
                                struct Run<'a>(&'a [[u64; 4]], usize, usize, &'a Twiddles);
                                impl<S: Simd> Operation<S> for Run<'_> {
                                    type Output = Vec<[u64; 4]>;
                                    fn portable(self, simd: S) -> Vec<[u64; 4]> {
                                        let mut out = self.0.to_vec();
                                        let mut scratch = Scratch::default();
                                        if self.1 < out.len() {
                                            simd.execute(ButterfliesOp::<
                                                { P[0] },
                                                { P[1] },
                                                { P[2] },
                                                { P[3] },
                                            > {
                                                values: &mut out,
                                                completed: self.1,
                                                level: self.2,
                                                tw: self.3,
                                                scratch: &mut scratch,
                                            });
                                        }
                                        out
                                    }
                                }
                                let op = Run(&input_limbs, completed, level, &tables);
                                check_consistent(|| op);
                                let got = check_dispatch(op);
                                assert_eq!(
                                    got, expected_limbs,
                                    "log_n={log_n} completed={completed} level={level}"
                                );
                            }
                        }
                    }
                }

                #[test]
                fn zero_padded_matches_scalar_across_all_backends() {
                    let mut rng = XorShiftRng::from_seed([9; 16]);
                    for (log_n, ext_log) in [(1u32, 3u32), (2, 2), (3, 3), (6, 2), (7, 3)] {
                        let extended_log_n = log_n + ext_log;
                        let n = 1usize << log_n;
                        let big = 1usize << extended_log_n;
                        let ext = big / n;
                        let mut omega = <$field>::ROOT_OF_UNITY;
                        for _ in extended_log_n..<$field>::S {
                            omega = omega.square();
                        }
                        let tw: Vec<$field> = (0..big / 2)
                            .map(|j| omega.pow_vartime([j as u64]))
                            .collect();
                        let tables = $tw_fn(&tw).unwrap();
                        let coefficients: Vec<$field> = (0..n)
                            .map(|i| {
                                if i % 5 == 0 {
                                    -<$field>::ONE
                                } else {
                                    <$field>::random(&mut rng)
                                }
                            })
                            .collect();
                        let rev = |i: usize| i.reverse_bits() >> (usize::BITS - log_n);
                        let mut expected = Vec::with_capacity(big);
                        for pair in 0..n / 2 {
                            let (l, r) =
                                (coefficients[rev(2 * pair)], coefficients[rev(2 * pair + 1)]);
                            let mut hi = Vec::new();
                            for j in 0..ext {
                                let t = r * tw[j * (n / 2)];
                                expected.push(l + t);
                                hi.push(l - t);
                            }
                            expected.extend(hi);
                        }
                        reference(&mut expected, 2 * ext, 1, &tw);
                        let expected_limbs: Vec<[u64; 4]> = expected.iter().map(|v| v.0).collect();

                        let mut padded = coefficients;
                        padded.resize(big, <$field>::ZERO);
                        let input_limbs: Vec<[u64; 4]> = padded.iter().map(|v| v.0).collect();

                        #[derive(Clone, Copy)]
                        struct RunZp<'a>(&'a [[u64; 4]], u32, &'a Twiddles);
                        impl<S: Simd> Operation<S> for RunZp<'_> {
                            type Output = Vec<[u64; 4]>;
                            fn portable(self, simd: S) -> Vec<[u64; 4]> {
                                let mut out = self.0.to_vec();
                                let mut scratch = Scratch::default();
                                simd.execute(ZeroPaddedOp::<
                                    { P[0] },
                                    { P[1] },
                                    { P[2] },
                                    { P[3] },
                                > {
                                    values: &mut out,
                                    log_n: self.1,
                                    tw: self.2,
                                    scratch: &mut scratch,
                                });
                                out
                            }
                        }
                        let op = RunZp(&input_limbs, log_n, &tables);
                        check_consistent(|| op);
                        let got = check_dispatch(op);
                        assert_eq!(
                            got, expected_limbs,
                            "log_n={log_n} extended={extended_log_n}"
                        );
                    }
                }
            }
        };
    }

    fft_tests!(fp_fft, Fp, PALLAS_MODULUS, twiddles_for_fp);
    fft_tests!(fq_fft, Fq, VESTA_MODULUS, twiddles_for_fq);
}
