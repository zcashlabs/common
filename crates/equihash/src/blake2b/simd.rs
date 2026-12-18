//! Solver-only batched BLAKE2b compression built on [`zakura_simd`].
//!
//! Caches the common header and nonce midstate, then compresses `S::U64_LANES`
//! consecutive final blocks in parallel (1 on scalar, 2 on NEON/Armv9, 4 on
//! AVX2, 8 on AVX-512). Inputs whose index crosses a 128-byte block boundary
//! fall back to the caller's `blake2b_simd::State`.
//!
//! Reference: <https://www.rfc-editor.org/rfc/rfc7693#section-3.2>.
// Copyright (c) 2026 The Zakura developers
// Distributed under the MIT software license, see the accompanying COPYING.
#![forbid(unsafe_code)]

use blake2b_simd::{BLOCKBYTES, OUTBYTES};
use zakura_simd::{ArmV9, Operation, Simd, X86V4C, dispatch};

use crate::leaf_hash::{
    ArmV9Ops, Blake2bOps, IV, MAX_U64_LANES, PortableOps, X86V4COps, compress_prefix_block,
    compress_rounds,
};

const INDEX_BYTES: usize = core::mem::size_of::<u32>();
const WORD_BATCH_LANES: usize = 8;

/// Cached prefix midstate and final-block template for batched solver hashing.
#[derive(Clone, Copy)]
pub(super) struct Context {
    words: [u64; 8],
    message: [u64; 16],
    count: u128,
    index_word: usize,
    index_shift: u32,
    hash_len: usize,
}

impl Context {
    pub(super) fn new(input: &[u8], nonce: &[u8], n: u32, k: u32, hash_len: usize) -> Option<Self> {
        // Rehashing a short shared prefix costs little compared to a solver run.
        // Keep arbitrary large caller inputs on the existing incremental path.
        const MAX_PREFIX_BYTES: usize = 16 * BLOCKBYTES;
        let prefix_len = input.len().checked_add(nonce.len())?;
        if prefix_len > MAX_PREFIX_BYTES
            || prefix_len % BLOCKBYTES > BLOCKBYTES - INDEX_BYTES
            || !(1..=OUTBYTES).contains(&hash_len)
        {
            return None;
        }
        let mut words = IV;
        words[0] ^= 0x0101_0000 | hash_len as u64;
        words[6] ^= u64::from_le_bytes(crate::BLAKE2B_PERSONALIZATION_PREFIX);
        words[7] ^= u64::from(n) | (u64::from(k) << 32);

        let mut count = 0u128;
        let mut block = [0u8; BLOCKBYTES];
        let mut filled = 0;
        for mut part in [input, nonce] {
            while !part.is_empty() {
                let take = part.len().min(BLOCKBYTES - filled);
                block[filled..filled + take].copy_from_slice(&part[..take]);
                filled += take;
                part = &part[take..];
                if filled == BLOCKBYTES {
                    count += BLOCKBYTES as u128;
                    compress_prefix_block(&mut words, &block, count);
                    block.fill(0);
                    filled = 0;
                }
            }
        }
        let message = core::array::from_fn(|i| {
            u64::from_le_bytes(block[8 * i..8 * i + 8].try_into().unwrap())
        });
        Some(Self {
            words,
            message,
            count: count + filled as u128 + INDEX_BYTES as u128,
            index_word: filled / 8,
            // `filled % 8` is in `0..8`, so `(filled % 8) * 8` fits in `u32` (at most 56).
            index_shift: (filled % 8 * 8) as u32,
            hash_len,
        })
    }

    /// Generates consecutive compact digests starting at block index `first`.
    pub(super) fn generate(&self, first: u32, output: &mut [u8]) {
        debug_assert!(output.len().is_multiple_of(self.hash_len));
        dispatch(GenerateBytesOp {
            ctx: self,
            first,
            output,
        });
    }

    /// Generates complete eight-lane batches of little-endian digest words.
    ///
    /// Returns `false` if `WORDS` does not match the configured digest length.
    /// Only the configured digest-length bytes in the final word are defined.
    pub(super) fn generate_words<const WORDS: usize>(
        &self,
        first: u32,
        output: &mut [[[u64; WORD_BATCH_LANES]; WORDS]],
    ) -> bool {
        if WORDS != self.hash_len.div_ceil(core::mem::size_of::<u64>()) {
            return false;
        }
        dispatch(GenerateWordsOp {
            ctx: self,
            first,
            output,
        });
        true
    }
}

/// Initializes a BLAKE2b final-block working state `v` from `ctx`.
#[inline(always)]
fn init_final_state<S: Simd>(simd: S, ctx: &Context) -> [S::U64; 16] {
    let mut v = [simd.u64_splat(0); 16];
    for i in 0..8 {
        v[i] = simd.u64_splat(ctx.words[i]);
        v[8 + i] = simd.u64_splat(IV[i]);
    }
    // Truncating `ctx.count` extracts the low 64 bits of the 128-bit counter.
    v[12] = simd.u64_splat(IV[4] ^ (ctx.count as u64));
    v[13] = simd.u64_splat(IV[5] ^ ((ctx.count >> 64) as u64));
    // Final-block flag.
    v[14] = simd.u64_splat(!IV[6]);
    v
}

/// Stateful cursor that produces one compressed `S::U64_LANES`-wide final-block
/// state per call, keeping compression logic independent of output formatting.
enum BatchCursor<S: Simd> {
    /// Zcash 140-byte header + nonce (`index_word == 1, index_shift == 32`):
    /// message words 2..16 are statically zero.
    Header140 {
        m0: S::U64,
        m1: S::U64,
        step: S::U64,
    },
    /// 104-byte prefix (`index_word == 13, index_shift == 0`):
    /// message words 14..16 are statically zero.
    Prefix104 {
        base_m: [S::U64; 13],
        m13: S::U64,
        step: S::U64,
    },
    /// Arbitrary byte-aligned index placement within the final block.
    General {
        base_m: [S::U64; 16],
        next_start: u32,
    },
}

impl<S: Simd> BatchCursor<S> {
    #[inline(always)]
    fn new(simd: S, ctx: &Context, first: u32) -> Self {
        let lanes = S::U64_LANES;
        debug_assert!(lanes <= MAX_U64_LANES);
        match (ctx.index_word, ctx.index_shift) {
            (1, 32) => {
                let m0 = simd.u64_splat(ctx.message[0]);
                let m1_low = ctx.message[1];
                let mut m1_lanes = [0u64; MAX_U64_LANES];
                for (lane, slot) in m1_lanes[..lanes].iter_mut().enumerate() {
                    // `lane < MAX_U64_LANES == 8`, so `lane as u32` never truncates.
                    *slot = m1_low | (u64::from(first.wrapping_add(lane as u32)) << 32);
                }
                let m1 = simd.u64_load(&m1_lanes[..lanes]);
                // Adding `lanes << 32` increments the high 32-bit index without
                // carrying from the low 32-bit prefix tail.
                let step = simd.u64_splat((lanes as u64) << 32);
                Self::Header140 { m0, m1, step }
            }
            (13, 0) => {
                debug_assert_eq!(ctx.message[13], 0);
                let mut base_m = [simd.u64_splat(0); 13];
                for i in 0..13 {
                    base_m[i] = simd.u64_splat(ctx.message[i]);
                }
                let mut m13_lanes = [0u64; MAX_U64_LANES];
                for (lane, slot) in m13_lanes[..lanes].iter_mut().enumerate() {
                    // `lane < MAX_U64_LANES == 8`, so `lane as u32` never truncates.
                    *slot = u64::from(first.wrapping_add(lane as u32));
                }
                let m13 = simd.u64_load(&m13_lanes[..lanes]);
                let step = simd.u64_splat(lanes as u64);
                Self::Prefix104 { base_m, m13, step }
            }
            _ => {
                let mut base_m = [simd.u64_splat(0); 16];
                for i in 0..16 {
                    base_m[i] = simd.u64_splat(ctx.message[i]);
                }
                Self::General {
                    base_m,
                    next_start: first,
                }
            }
        }
    }

    #[inline(always)]
    fn next_batch<Ops: Blake2bOps<S>>(&mut self, simd: S, ctx: &Context) -> [S::U64; 16] {
        let lanes = S::U64_LANES;
        let mut v = init_final_state(simd, ctx);
        match self {
            Self::Header140 { m0, m1, step } => {
                let (m0, cur_m1) = (*m0, *m1);
                compress_rounds::<S, Ops>(simd, &mut v, |i| match i {
                    0 => Some(m0),
                    1 => Some(cur_m1),
                    _ => None,
                });
                *m1 = simd.u64_add(cur_m1, *step);
            }
            Self::Prefix104 { base_m, m13, step } => {
                let cur_m13 = *m13;
                compress_rounds::<S, Ops>(simd, &mut v, |i| match i {
                    0..=12 => Some(base_m[i]),
                    13 => Some(cur_m13),
                    _ => None,
                });
                *m13 = simd.u64_add(cur_m13, *step);
            }
            Self::General { base_m, next_start } => {
                let start = *next_start;
                *next_start = start.wrapping_add(lanes as u32);
                let index_word = ctx.index_word;
                let index_shift = ctx.index_shift;
                let mut m = *base_m;
                let mut lo_lanes = [0u64; MAX_U64_LANES];
                let base_lo = ctx.message[index_word];
                for (lane, slot) in lo_lanes[..lanes].iter_mut().enumerate() {
                    let idx = u64::from(start.wrapping_add(lane as u32));
                    *slot = base_lo | (idx << index_shift);
                }
                m[index_word] = simd.u64_load(&lo_lanes[..lanes]);
                if index_shift > 32 {
                    let mut hi_lanes = [0u64; MAX_U64_LANES];
                    let base_hi = ctx.message[index_word + 1];
                    let rshift = u64::BITS - index_shift;
                    for (lane, slot) in hi_lanes[..lanes].iter_mut().enumerate() {
                        let idx = u64::from(start.wrapping_add(lane as u32));
                        *slot = base_hi | (idx >> rshift);
                    }
                    m[index_word + 1] = simd.u64_load(&hi_lanes[..lanes]);
                }
                compress_rounds::<S, Ops>(simd, &mut v, |i| Some(m[i]));
            }
        }
        v
    }
}

#[inline(always)]
fn generate_bytes_with<S: Simd, Ops: Blake2bOps<S>>(
    simd: S,
    ctx: &Context,
    first: u32,
    output: &mut [u8],
) {
    let lanes = S::U64_LANES;
    let hash_len = ctx.hash_len;
    let count = output.len() / hash_len;
    if count == 0 {
        return;
    }
    let words_needed = hash_len.div_ceil(core::mem::size_of::<u64>());
    let mut lane_words = [0u64; MAX_U64_LANES];
    let mut cursor = BatchCursor::new(simd, ctx, first);

    for chunk_out in output.chunks_mut(lanes * hash_len) {
        let v = cursor.next_batch::<Ops>(simd, ctx);
        for word in 0..words_needed {
            let h_word = simd.u64_splat(ctx.words[word]);
            let hash_word = Ops::xor3(simd, h_word, v[word], v[word + 8]);
            simd.u64_store(hash_word, &mut lane_words[..lanes]);
            let byte_start = word * 8;
            let byte_end = (byte_start + 8).min(hash_len);
            let take = byte_end - byte_start;
            for (lane, digest_out) in chunk_out.chunks_exact_mut(hash_len).enumerate() {
                digest_out[byte_start..byte_end]
                    .copy_from_slice(&lane_words[lane].to_le_bytes()[..take]);
            }
        }
    }
}

#[inline(always)]
fn generate_words_with<S: Simd, Ops: Blake2bOps<S>, const WORDS: usize>(
    simd: S,
    ctx: &Context,
    first: u32,
    output: &mut [[[u64; WORD_BATCH_LANES]; WORDS]],
) {
    let lanes = S::U64_LANES;
    debug_assert!(lanes <= WORD_BATCH_LANES && WORD_BATCH_LANES.is_multiple_of(lanes));
    if output.is_empty() {
        return;
    }
    let sub_batches = WORD_BATCH_LANES / lanes;
    let mut cursor = BatchCursor::new(simd, ctx, first);

    for group_out in output.iter_mut() {
        for sub in 0..sub_batches {
            let lane_offset = sub * lanes;
            let v = cursor.next_batch::<Ops>(simd, ctx);
            for (word, dst) in group_out.iter_mut().enumerate() {
                let h_word = simd.u64_splat(ctx.words[word]);
                let hash_word = Ops::xor3(simd, h_word, v[word], v[word + 8]);
                simd.u64_store(hash_word, &mut dst[lane_offset..lane_offset + lanes]);
            }
        }
    }
}

struct GenerateBytesOp<'a> {
    ctx: &'a Context,
    first: u32,
    output: &'a mut [u8],
}

impl<S: Simd> Operation<S> for GenerateBytesOp<'_> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        generate_bytes_with::<S, PortableOps>(simd, self.ctx, self.first, self.output);
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        generate_bytes_with::<S, X86V4COps>(simd, self.ctx, self.first, self.output);
    }

    #[inline(always)]
    fn arm_v9(self, simd: S)
    where
        S: ArmV9,
    {
        generate_bytes_with::<S, ArmV9Ops>(simd, self.ctx, self.first, self.output);
    }
}

struct GenerateWordsOp<'a, const WORDS: usize> {
    ctx: &'a Context,
    first: u32,
    output: &'a mut [[[u64; WORD_BATCH_LANES]; WORDS]],
}

impl<S: Simd, const WORDS: usize> Operation<S> for GenerateWordsOp<'_, WORDS> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        generate_words_with::<S, PortableOps, WORDS>(simd, self.ctx, self.first, self.output);
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        generate_words_with::<S, X86V4COps, WORDS>(simd, self.ctx, self.first, self.output);
    }

    #[inline(always)]
    fn arm_v9(self, simd: S)
    where
        S: ArmV9,
    {
        generate_words_with::<S, ArmV9Ops, WORDS>(simd, self.ctx, self.first, self.output);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use zakura_simd::{ArmV9, Operation, Simd, X86V4C, check_consistent, check_dispatch};

    use super::*;

    #[derive(Clone, Copy)]
    struct BytesCheckOp {
        ctx: Context,
        first: u32,
        count: usize,
    }

    impl<S: Simd> Operation<S> for BytesCheckOp {
        type Output = Vec<u8>;

        fn portable(self, simd: S) -> Vec<u8> {
            let mut out = vec![0xa5; self.count * self.ctx.hash_len];
            generate_bytes_with::<S, PortableOps>(simd, &self.ctx, self.first, &mut out);
            out
        }

        fn x86_v4c(self, simd: S) -> Vec<u8>
        where
            S: X86V4C,
        {
            let mut out = vec![0xa5; self.count * self.ctx.hash_len];
            generate_bytes_with::<S, X86V4COps>(simd, &self.ctx, self.first, &mut out);
            out
        }

        fn arm_v9(self, simd: S) -> Vec<u8>
        where
            S: ArmV9,
        {
            let mut out = vec![0xa5; self.count * self.ctx.hash_len];
            generate_bytes_with::<S, ArmV9Ops>(simd, &self.ctx, self.first, &mut out);
            out
        }
    }

    #[derive(Clone, Copy)]
    struct WordsCheckOp<const WORDS: usize> {
        ctx: Context,
        first: u32,
        groups: usize,
    }

    impl<S: Simd, const WORDS: usize> Operation<S> for WordsCheckOp<WORDS> {
        type Output = Vec<[[u64; WORD_BATCH_LANES]; WORDS]>;

        fn portable(self, simd: S) -> Vec<[[u64; WORD_BATCH_LANES]; WORDS]> {
            let mut out = vec![[[0xfeed_face_cafe_beef; WORD_BATCH_LANES]; WORDS]; self.groups];
            generate_words_with::<S, PortableOps, WORDS>(simd, &self.ctx, self.first, &mut out);
            out
        }

        fn x86_v4c(self, simd: S) -> Vec<[[u64; WORD_BATCH_LANES]; WORDS]>
        where
            S: X86V4C,
        {
            let mut out = vec![[[0xfeed_face_cafe_beef; WORD_BATCH_LANES]; WORDS]; self.groups];
            generate_words_with::<S, X86V4COps, WORDS>(simd, &self.ctx, self.first, &mut out);
            out
        }

        fn arm_v9(self, simd: S) -> Vec<[[u64; WORD_BATCH_LANES]; WORDS]>
        where
            S: ArmV9,
        {
            let mut out = vec![[[0xfeed_face_cafe_beef; WORD_BATCH_LANES]; WORDS]; self.groups];
            generate_words_with::<S, ArmV9Ops, WORDS>(simd, &self.ctx, self.first, &mut out);
            out
        }
    }

    fn check_word_sink<const WORDS: usize>(ctx: &Context, first: u32, compact: &[u8]) {
        const WORD_BYTES: usize = core::mem::size_of::<u64>();
        let count = compact.len() / ctx.hash_len;
        if !count.is_multiple_of(WORD_BATCH_LANES) {
            return;
        }
        let groups = count / WORD_BATCH_LANES;
        let guard = [[0xfeed_face_cafe_beef; WORD_BATCH_LANES]; WORDS];
        let mut words = vec![guard; groups + 2];
        let end = words.len() - 1;
        assert!(ctx.generate_words(first, &mut words[1..end]));
        assert_eq!(words[0], guard);
        assert_eq!(words[end], guard);

        let check_op = WordsCheckOp::<WORDS> {
            ctx: *ctx,
            first,
            groups,
        };
        let checked = check_dispatch(check_op);
        assert_eq!(&words[1..end], &checked[..]);

        for (index, expected) in compact.chunks_exact(ctx.hash_len).enumerate() {
            let mut bytes = [0u8; OUTBYTES];
            for (word, values) in words[1 + index / WORD_BATCH_LANES].iter().enumerate() {
                bytes[word * WORD_BYTES..(word + 1) * WORD_BYTES]
                    .copy_from_slice(&values[index % WORD_BATCH_LANES].to_le_bytes());
            }
            assert_eq!(&bytes[..ctx.hash_len], expected);
        }
    }

    #[test]
    fn simd_batches_consistent_across_all_backends_and_match_reference() {
        let n = 200u32;
        let k = 9u32;
        // Exercise every final-block alignment (index_word 0..16, index_shift
        // 0..=56 including index_shift > 32 straddling two words), specialized
        // paths (104 and 140 bytes), and multi-block prefixes.
        let lengths = [
            0, 1, 4, 5, 7, 8, 12, 13, 15, 104, 119, 120, 123, 124, 125, 127, 128, 132, 133, 140,
            252, 255, 256, 384,
        ];
        for len in lengths {
            let prefix: Vec<u8> = (0..len).map(|i| (i * 197) as u8).collect();
            for hash_len in [1, 32, 50, 64] {
                let Some(ctx) =
                    Context::new(&prefix[..len / 2], &prefix[len / 2..], n, k, hash_len)
                else {
                    assert!(len % BLOCKBYTES > BLOCKBYTES - INDEX_BYTES);
                    continue;
                };
                let mut personal = [0u8; 16];
                personal[..8].copy_from_slice(&crate::BLAKE2B_PERSONALIZATION_PREFIX);
                personal[8..12].copy_from_slice(&n.to_le_bytes());
                personal[12..].copy_from_slice(&k.to_le_bytes());
                let mut state = blake2b_simd::Params::new()
                    .hash_length(hash_len)
                    .personal(&personal)
                    .to_state();
                state.update(&prefix);
                for (first, count) in [
                    (0, 0),
                    (0, 1),
                    (3, 2),
                    (17, 3),
                    (100, 4),
                    (65534, 7),
                    (123456, 8),
                    (200000, 9),
                    (1048512, 16),
                    (u32::MAX - 3, 4),
                    (u32::MAX - 7, 8),
                ] {
                    let op = BytesCheckOp { ctx, first, count };
                    check_consistent(|| op);
                    let out = check_dispatch(op);

                    let mut direct = vec![0u8; count * hash_len];
                    ctx.generate(first, &mut direct);
                    assert_eq!(out, direct);

                    match hash_len {
                        1 => check_word_sink::<1>(&ctx, first, &out),
                        32 => check_word_sink::<4>(&ctx, first, &out),
                        50 => check_word_sink::<7>(&ctx, first, &out),
                        64 => check_word_sink::<8>(&ctx, first, &out),
                        _ => unreachable!(),
                    }
                    for (offset, chunk) in out.chunks_exact(hash_len).enumerate() {
                        let mut expected = state.clone();
                        expected.update(&(first + offset as u32).to_le_bytes());
                        assert_eq!(
                            chunk,
                            expected.finalize().as_bytes(),
                            "len={len},hash_len={hash_len},first={first},offset={offset}"
                        );
                    }
                }
            }
        }
    }
}
