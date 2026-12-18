//! Batched BLAKE2b leaf hashing for Equihash verification.
//!
//! Every leaf of an Equihash solution hashes the same personalized
//! `input || nonce` prefix followed by a little-endian block index. For the
//! Zcash block-header layout (a 108-byte header and a 32-byte nonce), the
//! final BLAKE2b block holds only the last 12 prefix bytes and the index, so
//! message words 2 through 15 are zero. This module caches the prefix
//! midstate and compresses several final blocks at once with those zero words
//! folded away. Verification supports only this layout.
//!
//! Reference: <https://www.rfc-editor.org/rfc/rfc7693#section-3.2>.
#![forbid(unsafe_code)]

use blake2b_simd::BLOCKBYTES;
use zakura_simd::{ArmV9, EmulatedScalar, Operation, Simd, X86V4C};

use crate::params::Params;

/// A BLAKE2b digest of up to 64 bytes. Bytes past the digest length are zero.
pub(crate) type Digest = [u8; 64];

pub(crate) const IV: [u64; 8] = [
    0x6A09E667F3BCC908,
    0xBB67AE8584CAA73B,
    0x3C6EF372FE94F82B,
    0xA54FF53A5F1D36F1,
    0x510E527FADE682D1,
    0x9B05688C2B3E6C1F,
    0x1F83D9ABFB41BD6B,
    0x5BE0CD19137E2179,
];

pub(crate) const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

/// Length of a Zcash block header without its nonce and solution.
pub(crate) const HEADER_BYTES: usize = 108;

/// Length of a Zcash block header nonce.
pub(crate) const NONCE_BYTES: usize = 32;

/// Prefix bytes left in the final block for the Zcash header layout.
const TAIL_BYTES: usize = (HEADER_BYTES + NONCE_BYTES) % BLOCKBYTES;

/// The widest `u64` lane count across all `zakura_simd` backends (`X86V4C`).
pub(crate) const MAX_U64_LANES: usize = 8;

/// Backend-specialized BLAKE2b mixing primitives over native `S::U64` registers.
pub(crate) trait Blake2bOps<S: Simd>: Copy {
    /// Computes `(a ^ b).rotate_right(R)` across all `u64` lanes.
    fn xor_rotr<const R: u32>(simd: S, a: S::U64, b: S::U64) -> S::U64;

    /// Computes `a ^ b ^ c` across all `u64` lanes.
    fn xor3(simd: S, a: S::U64, b: S::U64, c: S::U64) -> S::U64;
}

/// Portable BLAKE2b primitives using [`Simd::u64_xor`] and [`Simd::u64_rotate_right`].
#[derive(Clone, Copy)]
pub(crate) struct PortableOps;

impl<S: Simd> Blake2bOps<S> for PortableOps {
    #[inline(always)]
    fn xor_rotr<const R: u32>(simd: S, a: S::U64, b: S::U64) -> S::U64 {
        simd.u64_xor_rotate_right::<R>(a, b)
    }

    #[inline(always)]
    fn xor3(simd: S, a: S::U64, b: S::U64, c: S::U64) -> S::U64 {
        simd.u64_eor3(a, b, c)
    }
}

/// AVX-512 (`X86V4C`) BLAKE2b primitives using native `vprorq` rotates and
/// single-instruction `vpternlogq` 3-way XOR.
#[derive(Clone, Copy)]
pub(crate) struct X86V4COps;

impl<S: X86V4C> Blake2bOps<S> for X86V4COps {
    #[inline(always)]
    fn xor_rotr<const R: u32>(simd: S, a: S::U64, b: S::U64) -> S::U64 {
        simd.u64_rotate_right::<R>(simd.u64_xor(a, b))
    }

    #[inline(always)]
    fn xor3(simd: S, a: S::U64, b: S::U64, c: S::U64) -> S::U64 {
        // Truth table 0x96 computes `a ^ b ^ c`.
        simd.u64_ternary::<0x96>(a, b, c)
    }
}

/// Armv9 BLAKE2b primitives using fused SHA3 `XAR` (`u64_xor_rotate_right`) and
/// `EOR3` (`u64_eor3`).
#[derive(Clone, Copy)]
pub(crate) struct ArmV9Ops;

impl<S: ArmV9> Blake2bOps<S> for ArmV9Ops {
    #[inline(always)]
    fn xor_rotr<const R: u32>(simd: S, a: S::U64, b: S::U64) -> S::U64 {
        simd.u64_xor_rotate_right::<R>(a, b)
    }

    #[inline(always)]
    fn xor3(simd: S, a: S::U64, b: S::U64, c: S::U64) -> S::U64 {
        simd.u64_eor3(a, b, c)
    }
}

#[inline(always)]
fn maybe_add<S: Simd>(simd: S, a: S::U64, m: Option<S::U64>) -> S::U64 {
    match m {
        Some(x) => simd.u64_add(a, x),
        None => a,
    }
}

/// Advances four independent BLAKE2b mixing groups one step at a time so
/// vector execution pipes stay saturated.
#[inline(always)]
fn parallel_g<S: Simd, Ops: Blake2bOps<S>>(
    simd: S,
    v: &mut [S::U64; 16],
    groups: [[usize; 4]; 4],
    x: [Option<S::U64>; 4],
    y: [Option<S::U64>; 4],
) {
    let mut a = [
        v[groups[0][0]],
        v[groups[1][0]],
        v[groups[2][0]],
        v[groups[3][0]],
    ];
    let mut b = [
        v[groups[0][1]],
        v[groups[1][1]],
        v[groups[2][1]],
        v[groups[3][1]],
    ];
    let mut c = [
        v[groups[0][2]],
        v[groups[1][2]],
        v[groups[2][2]],
        v[groups[3][2]],
    ];
    let mut d = [
        v[groups[0][3]],
        v[groups[1][3]],
        v[groups[2][3]],
        v[groups[3][3]],
    ];

    for i in 0..4 {
        a[i] = maybe_add(simd, simd.u64_add(a[i], b[i]), x[i]);
    }
    for i in 0..4 {
        d[i] = Ops::xor_rotr::<32>(simd, d[i], a[i]);
    }
    for i in 0..4 {
        c[i] = simd.u64_add(c[i], d[i]);
    }
    for i in 0..4 {
        b[i] = Ops::xor_rotr::<24>(simd, b[i], c[i]);
    }
    for i in 0..4 {
        a[i] = maybe_add(simd, simd.u64_add(a[i], b[i]), y[i]);
    }
    for i in 0..4 {
        d[i] = Ops::xor_rotr::<16>(simd, d[i], a[i]);
    }
    for i in 0..4 {
        c[i] = simd.u64_add(c[i], d[i]);
    }
    for i in 0..4 {
        b[i] = Ops::xor_rotr::<63>(simd, b[i], c[i]);
    }

    for i in 0..4 {
        v[groups[i][0]] = a[i];
        v[groups[i][1]] = b[i];
        v[groups[i][2]] = c[i];
        v[groups[i][3]] = d[i];
    }
}

#[inline(always)]
fn round<S: Simd, Ops: Blake2bOps<S>>(
    simd: S,
    v: &mut [S::U64; 16],
    s: [usize; 16],
    word: &impl Fn(usize) -> Option<S::U64>,
) {
    parallel_g::<S, Ops>(
        simd,
        v,
        [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]],
        [word(s[0]), word(s[2]), word(s[4]), word(s[6])],
        [word(s[1]), word(s[3]), word(s[5]), word(s[7])],
    );
    parallel_g::<S, Ops>(
        simd,
        v,
        [[0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]],
        [word(s[8]), word(s[10]), word(s[12]), word(s[14])],
        [word(s[9]), word(s[11]), word(s[13]), word(s[15])],
    );
}

/// Advances four independent BLAKE2b mixing groups across two interleaved
/// vectors (`v0` and `v1`) so narrow 128-bit SIMD pipelines (such as NEON)
/// stay saturated across instruction latencies.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn parallel_g2<S: Simd, Ops: Blake2bOps<S>>(
    simd: S,
    v0: &mut [S::U64; 16],
    v1: &mut [S::U64; 16],
    groups: [[usize; 4]; 4],
    x0: [Option<S::U64>; 4],
    y0: [Option<S::U64>; 4],
    x1: [Option<S::U64>; 4],
    y1: [Option<S::U64>; 4],
) {
    let mut a0 = [
        v0[groups[0][0]],
        v0[groups[1][0]],
        v0[groups[2][0]],
        v0[groups[3][0]],
    ];
    let mut b0 = [
        v0[groups[0][1]],
        v0[groups[1][1]],
        v0[groups[2][1]],
        v0[groups[3][1]],
    ];
    let mut c0 = [
        v0[groups[0][2]],
        v0[groups[1][2]],
        v0[groups[2][2]],
        v0[groups[3][2]],
    ];
    let mut d0 = [
        v0[groups[0][3]],
        v0[groups[1][3]],
        v0[groups[2][3]],
        v0[groups[3][3]],
    ];
    let mut a1 = [
        v1[groups[0][0]],
        v1[groups[1][0]],
        v1[groups[2][0]],
        v1[groups[3][0]],
    ];
    let mut b1 = [
        v1[groups[0][1]],
        v1[groups[1][1]],
        v1[groups[2][1]],
        v1[groups[3][1]],
    ];
    let mut c1 = [
        v1[groups[0][2]],
        v1[groups[1][2]],
        v1[groups[2][2]],
        v1[groups[3][2]],
    ];
    let mut d1 = [
        v1[groups[0][3]],
        v1[groups[1][3]],
        v1[groups[2][3]],
        v1[groups[3][3]],
    ];

    for i in 0..4 {
        a0[i] = maybe_add(simd, simd.u64_add(a0[i], b0[i]), x0[i]);
        a1[i] = maybe_add(simd, simd.u64_add(a1[i], b1[i]), x1[i]);
    }
    for i in 0..4 {
        d0[i] = Ops::xor_rotr::<32>(simd, d0[i], a0[i]);
        d1[i] = Ops::xor_rotr::<32>(simd, d1[i], a1[i]);
    }
    for i in 0..4 {
        c0[i] = simd.u64_add(c0[i], d0[i]);
        c1[i] = simd.u64_add(c1[i], d1[i]);
    }
    for i in 0..4 {
        b0[i] = Ops::xor_rotr::<24>(simd, b0[i], c0[i]);
        b1[i] = Ops::xor_rotr::<24>(simd, b1[i], c1[i]);
    }
    for i in 0..4 {
        a0[i] = maybe_add(simd, simd.u64_add(a0[i], b0[i]), y0[i]);
        a1[i] = maybe_add(simd, simd.u64_add(a1[i], b1[i]), y1[i]);
    }
    for i in 0..4 {
        d0[i] = Ops::xor_rotr::<16>(simd, d0[i], a0[i]);
        d1[i] = Ops::xor_rotr::<16>(simd, d1[i], a1[i]);
    }
    for i in 0..4 {
        c0[i] = simd.u64_add(c0[i], d0[i]);
        c1[i] = simd.u64_add(c1[i], d1[i]);
    }
    for i in 0..4 {
        b0[i] = Ops::xor_rotr::<63>(simd, b0[i], c0[i]);
        b1[i] = Ops::xor_rotr::<63>(simd, b1[i], c1[i]);
    }

    for i in 0..4 {
        v0[groups[i][0]] = a0[i];
        v0[groups[i][1]] = b0[i];
        v0[groups[i][2]] = c0[i];
        v0[groups[i][3]] = d0[i];
        v1[groups[i][0]] = a1[i];
        v1[groups[i][1]] = b1[i];
        v1[groups[i][2]] = c1[i];
        v1[groups[i][3]] = d1[i];
    }
}

/// Runs all 12 BLAKE2b compression rounds on two interleaved states (`v0`, `v1`).
///
/// Unrolled across the 12 compile-time `SIGMA` schedules so message words
/// returning `None` fold away completely.
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline)]
fn compress_rounds2<S: Simd, Ops: Blake2bOps<S>>(
    simd: S,
    v0: &mut [S::U64; 16],
    v1: &mut [S::U64; 16],
    word0: impl Fn(usize) -> Option<S::U64>,
    word1: impl Fn(usize) -> Option<S::U64>,
) {
    macro_rules! round2 {
        ($($r:literal),*) => {$(
            {
                const S_R: [usize; 16] = SIGMA[$r];
                parallel_g2::<S, Ops>(
                    simd,
                    v0,
                    v1,
                    [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]],
                    [word0(S_R[0]), word0(S_R[2]), word0(S_R[4]), word0(S_R[6])],
                    [word0(S_R[1]), word0(S_R[3]), word0(S_R[5]), word0(S_R[7])],
                    [word1(S_R[0]), word1(S_R[2]), word1(S_R[4]), word1(S_R[6])],
                    [word1(S_R[1]), word1(S_R[3]), word1(S_R[5]), word1(S_R[7])],
                );
                parallel_g2::<S, Ops>(
                    simd,
                    v0,
                    v1,
                    [[0, 5, 10, 15], [1, 6, 11, 12], [2, 7, 8, 13], [3, 4, 9, 14]],
                    [word0(S_R[8]), word0(S_R[10]), word0(S_R[12]), word0(S_R[14])],
                    [word0(S_R[9]), word0(S_R[11]), word0(S_R[13]), word0(S_R[15])],
                    [word1(S_R[8]), word1(S_R[10]), word1(S_R[12]), word1(S_R[14])],
                    [word1(S_R[9]), word1(S_R[11]), word1(S_R[13]), word1(S_R[15])],
                );
            }
        )*};
    }
    round2!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
}

/// Runs all 12 BLAKE2b compression rounds on `v`.
///
/// Unrolled across the 12 compile-time `SIGMA` schedules so message words
/// returning `None` fold away completely.
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline)]
pub(crate) fn compress_rounds<S: Simd, Ops: Blake2bOps<S>>(
    simd: S,
    v: &mut [S::U64; 16],
    word: impl Fn(usize) -> Option<S::U64>,
) {
    macro_rules! round1 {
        ($($r:literal),*) => {$(
            round::<S, Ops>(simd, v, SIGMA[$r], &word);
        )*};
    }
    round1!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
}

/// Compresses one non-final prefix block into `h`.
pub(crate) fn compress_prefix_block(h: &mut [u64; 8], block: &[u8; BLOCKBYTES], count: u128) {
    let simd = EmulatedScalar;
    let m: [[u64; 1]; 16] = core::array::from_fn(|i| {
        simd.u64_splat(u64::from_le_bytes(
            block[8 * i..8 * i + 8].try_into().unwrap(),
        ))
    });
    let mut v = [simd.u64_splat(0); 16];
    for i in 0..8 {
        v[i] = simd.u64_splat(h[i]);
        v[8 + i] = simd.u64_splat(IV[i]);
    }
    // Truncating `count` extracts the low 64 bits of the 128-bit byte counter.
    v[12] = simd.u64_xor(v[12], simd.u64_splat(count as u64));
    v[13] = simd.u64_xor(v[13], simd.u64_splat((count >> 64) as u64));
    compress_rounds::<EmulatedScalar, PortableOps>(simd, &mut v, |i| Some(m[i]));
    for i in 0..8 {
        h[i] ^= v[i][0] ^ v[i + 8][0];
    }
}

/// The prefix state shared by every leaf of one solution.
#[derive(Clone, Copy)]
struct Midstate {
    h: [u64; 8],
    /// Message word 0 of the final block: prefix tail bytes 0..8.
    m0: u64,
    /// Message word 1 before inserting the index: prefix tail bytes 8..12.
    m1_low: u64,
    /// Total hashed bytes, including the index.
    count: u64,
}

impl Midstate {
    /// Returns `None` unless `input || nonce` has the length of a Zcash
    /// header and nonce, which leaves [`TAIL_BYTES`] in the final block and
    /// places the index in the high half of message word 1.
    fn new(p: &Params, input: &[u8], nonce: &[u8]) -> Option<Self> {
        if input.len().checked_add(nonce.len())? != HEADER_BYTES + NONCE_BYTES {
            return None;
        }
        let count = (HEADER_BYTES + NONCE_BYTES + 4) as u64;

        let mut h = IV;
        h[0] ^= 0x0101_0000 | u64::from(p.hash_output());
        h[6] ^= u64::from_le_bytes(crate::BLAKE2B_PERSONALIZATION_PREFIX);
        h[7] ^= u64::from(p.n) | u64::from(p.k) << 32;

        let mut block = [0u8; BLOCKBYTES];
        let mut filled = 0;
        let mut compressed = 0u128;
        for mut part in [input, nonce] {
            while !part.is_empty() {
                // Keep the tail in `block`: BLAKE2b compresses a block as
                // non-final only once more input follows it.
                if filled == BLOCKBYTES {
                    compressed += BLOCKBYTES as u128;
                    compress_prefix_block(&mut h, &block, compressed);
                    filled = 0;
                }
                let take = part.len().min(BLOCKBYTES - filled);
                block[filled..filled + take].copy_from_slice(&part[..take]);
                filled += take;
                part = &part[take..];
            }
        }
        debug_assert_eq!(filled, TAIL_BYTES);

        Some(Self {
            h,
            m0: u64::from_le_bytes(block[..8].try_into().unwrap()),
            m1_low: u64::from(u32::from_le_bytes(block[8..12].try_into().unwrap())),
            count,
        })
    }

    /// Hashes all block indices in `blocks` into `out` using `simd` and `Ops`,
    /// zeroing digest bytes past `hash_len`.
    #[inline(always)]
    fn hash_batch<S: Simd, Ops: Blake2bOps<S>>(
        &self,
        simd: S,
        hash_len: usize,
        blocks: &[u32],
        out: &mut [Digest],
    ) {
        debug_assert_eq!(blocks.len(), out.len());
        let lanes = S::U64_LANES;
        debug_assert!(lanes <= MAX_U64_LANES);

        let m0 = simd.u64_splat(self.m0);
        let words_needed = hash_len.div_ceil(8);
        let iv4_count = IV[4] ^ self.count;
        let iv6_final = !IV[6];

        let mut lane_words = [0u64; MAX_U64_LANES];
        let mut offset = 0;

        // For 128-bit backends (2 `u64` lanes), interleave two independent
        // vectors per iteration (4 hashes) to hide `vadd`/`xar` latency without
        // holding `init_v` live across all 12 rounds (which would spill NEON
        // registers).
        if S::U64_LANES == 2 {
            let mut lane_words1 = [0u64; MAX_U64_LANES];
            while offset + 4 <= blocks.len() {
                let b = &blocks[offset..offset + 4];
                lane_words[0] = self.m1_low | (u64::from(b[0]) << 32);
                lane_words[1] = self.m1_low | (u64::from(b[1]) << 32);
                lane_words1[0] = self.m1_low | (u64::from(b[2]) << 32);
                lane_words1[1] = self.m1_low | (u64::from(b[3]) << 32);
                let m1_0 = simd.u64_load(&lane_words[..2]);
                let m1_1 = simd.u64_load(&lane_words1[..2]);

                let zero = simd.u64_splat(0);
                let mut v0 = [zero; 16];
                let mut v1 = [zero; 16];
                for i in 0..8 {
                    let hi = simd.u64_splat(self.h[i]);
                    let ivi = simd.u64_splat(IV[i]);
                    v0[i] = hi;
                    v1[i] = hi;
                    v0[8 + i] = ivi;
                    v1[8 + i] = ivi;
                }
                let c12 = simd.u64_splat(iv4_count);
                let c14 = simd.u64_splat(iv6_final);
                v0[12] = c12;
                v1[12] = c12;
                v0[14] = c14;
                v1[14] = c14;

                compress_rounds2::<S, Ops>(
                    simd,
                    &mut v0,
                    &mut v1,
                    |i| match i {
                        0 => Some(m0),
                        1 => Some(m1_0),
                        _ => None,
                    },
                    |i| match i {
                        0 => Some(m0),
                        1 => Some(m1_1),
                        _ => None,
                    },
                );

                let chunk_out = &mut out[offset..offset + 4];
                for i in 0..words_needed {
                    let h_word = simd.u64_splat(self.h[i]);
                    let out0 = Ops::xor3(simd, h_word, v0[i], v0[i + 8]);
                    let out1 = Ops::xor3(simd, h_word, v1[i], v1[i + 8]);
                    simd.u64_store(out0, &mut lane_words[..2]);
                    simd.u64_store(out1, &mut lane_words1[..2]);
                    chunk_out[0][8 * i..8 * i + 8].copy_from_slice(&lane_words[0].to_le_bytes());
                    chunk_out[1][8 * i..8 * i + 8].copy_from_slice(&lane_words[1].to_le_bytes());
                    chunk_out[2][8 * i..8 * i + 8].copy_from_slice(&lane_words1[0].to_le_bytes());
                    chunk_out[3][8 * i..8 * i + 8].copy_from_slice(&lane_words1[1].to_le_bytes());
                }
                offset += 4;
            }
        }

        for (chunk_blocks, chunk_out) in blocks[offset..]
            .chunks(lanes)
            .zip(out[offset..].chunks_mut(lanes))
        {
            let chunk_len = chunk_blocks.len();
            if chunk_len < lanes {
                lane_words[chunk_len..lanes].fill(0);
            }
            for (word, &block) in lane_words[..chunk_len].iter_mut().zip(chunk_blocks) {
                *word = self.m1_low | (u64::from(block) << 32);
            }
            let m1 = simd.u64_load(&lane_words[..lanes]);

            let mut v = [simd.u64_splat(0); 16];
            for i in 0..8 {
                v[i] = simd.u64_splat(self.h[i]);
                v[8 + i] = simd.u64_splat(IV[i]);
            }
            v[12] = simd.u64_splat(iv4_count);
            // Final-block flag.
            v[14] = simd.u64_splat(iv6_final);
            compress_rounds::<S, Ops>(simd, &mut v, |i| match i {
                0 => Some(m0),
                1 => Some(m1),
                _ => None,
            });

            for i in 0..words_needed {
                let h_word = simd.u64_splat(self.h[i]);
                let out_word = Ops::xor3(simd, h_word, v[i], v[i + 8]);
                simd.u64_store(out_word, &mut lane_words[..lanes]);
                for (digest, &word) in chunk_out.iter_mut().zip(&lane_words[..chunk_len]) {
                    digest[8 * i..8 * i + 8].copy_from_slice(&word.to_le_bytes());
                }
            }
        }

        for digest in out.iter_mut() {
            digest[hash_len..].fill(0);
        }
    }
}

struct LeafHashBatchOp<'a> {
    midstate: &'a Midstate,
    hash_len: usize,
    blocks: &'a [u32],
    out: &'a mut [Digest],
}

impl<S: Simd> Operation<S> for LeafHashBatchOp<'_> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        self.midstate
            .hash_batch::<S, PortableOps>(simd, self.hash_len, self.blocks, self.out);
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        self.midstate
            .hash_batch::<S, X86V4COps>(simd, self.hash_len, self.blocks, self.out);
    }

    #[inline(always)]
    fn arm_v9(self, simd: S)
    where
        S: ArmV9,
    {
        self.midstate
            .hash_batch::<S, ArmV9Ops>(simd, self.hash_len, self.blocks, self.out);
    }
}

/// Dispatches verification leaf hashing.
///
/// On `x86_64`, verification intentionally caps dispatch at AVX2 (`NativeX86V3`)
/// so short 512-leaf block verifications never risk the frequency downclocking
/// that 512-bit AVX-512 instructions can trigger on some x86 CPUs.
#[inline]
fn dispatch_verify(op: LeafHashBatchOp<'_>) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        if let Some(token) = zakura_simd::native::NativeX86V3::new() {
            token.execute(op);
            return;
        }
        EmulatedScalar.execute(op);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        zakura_simd::dispatch(op);
    }
}

/// Hashes Equihash block indices under one Zcash `header || nonce` prefix.
pub(crate) struct LeafHasher {
    midstate: Midstate,
    hash_len: usize,
}

impl LeafHasher {
    /// Returns `None` unless `input || nonce` is a Zcash header and nonce.
    pub(crate) fn new(p: &Params, input: &[u8], nonce: &[u8]) -> Option<Self> {
        Some(Self {
            midstate: Midstate::new(p, input, nonce)?,
            hash_len: usize::from(p.hash_output()),
        })
    }

    /// Writes the digest of each block index in `blocks` to the matching
    /// entry of `out`.
    pub(crate) fn hash(&self, blocks: &[u32], out: &mut [Digest]) {
        assert_eq!(blocks.len(), out.len());
        dispatch_verify(LeafHashBatchOp {
            midstate: &self.midstate,
            hash_len: self.hash_len,
            blocks,
            out,
        });
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Dispatched,
    EmulatedScalar,
    EmulatedX86V3,
    EmulatedX86V4C,
    EmulatedNeon,
    EmulatedArmV9,
}

#[cfg(test)]
impl Kernel {
    /// Every backend exercised by cross-backend verification tests.
    pub(crate) fn supported() -> impl Iterator<Item = Kernel> {
        [
            Kernel::Dispatched,
            Kernel::EmulatedScalar,
            Kernel::EmulatedX86V3,
            Kernel::EmulatedX86V4C,
            Kernel::EmulatedNeon,
            Kernel::EmulatedArmV9,
        ]
        .into_iter()
    }
}

#[cfg(test)]
pub(crate) struct KernelLeafHasher {
    midstate: Midstate,
    hash_len: usize,
    kernel: Kernel,
}

#[cfg(test)]
impl KernelLeafHasher {
    pub(crate) fn hash(&self, blocks: &[u32], out: &mut [Digest]) {
        assert_eq!(blocks.len(), out.len());
        let op = LeafHashBatchOp {
            midstate: &self.midstate,
            hash_len: self.hash_len,
            blocks,
            out,
        };
        match self.kernel {
            Kernel::Dispatched => dispatch_verify(op),
            Kernel::EmulatedScalar => EmulatedScalar.execute(op),
            Kernel::EmulatedX86V3 => zakura_simd::EmulatedX86V3.execute(op),
            Kernel::EmulatedX86V4C => zakura_simd::EmulatedX86V4C.execute(op),
            Kernel::EmulatedNeon => zakura_simd::EmulatedNeon.execute(op),
            Kernel::EmulatedArmV9 => zakura_simd::EmulatedArmV9.execute(op),
        }
    }
}

#[cfg(test)]
impl LeafHasher {
    pub(crate) fn with_kernel(
        p: &Params,
        input: &[u8],
        nonce: &[u8],
        kernel: Kernel,
    ) -> Option<KernelLeafHasher> {
        Some(KernelLeafHasher {
            midstate: Midstate::new(p, input, nonce)?,
            hash_len: usize::from(p.hash_output()),
            kernel,
        })
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;
    use zakura_simd::{ArmV9, Operation, Simd, X86V4C, check_consistent, check_dispatch};

    use super::{
        ArmV9Ops, Digest, HEADER_BYTES, Kernel, LeafHasher, Midstate, NONCE_BYTES, PortableOps,
        X86V4COps,
    };
    use crate::params::Params;
    use crate::verify::initialise_state;

    #[derive(Clone, Copy)]
    struct LeafHashCheckOp<'a> {
        midstate: Midstate,
        hash_len: usize,
        blocks: &'a [u32],
    }

    impl<S: Simd> Operation<S> for LeafHashCheckOp<'_> {
        type Output = Vec<Digest>;

        fn portable(self, simd: S) -> Vec<Digest> {
            let mut out = vec![[0xa5; 64]; self.blocks.len()];
            self.midstate
                .hash_batch::<S, PortableOps>(simd, self.hash_len, self.blocks, &mut out);
            out
        }

        fn x86_v4c(self, simd: S) -> Vec<Digest>
        where
            S: X86V4C,
        {
            let mut out = vec![[0xa5; 64]; self.blocks.len()];
            self.midstate
                .hash_batch::<S, X86V4COps>(simd, self.hash_len, self.blocks, &mut out);
            out
        }

        fn arm_v9(self, simd: S) -> Vec<Digest>
        where
            S: ArmV9,
        {
            let mut out = vec![[0xa5; 64]; self.blocks.len()];
            self.midstate
                .hash_batch::<S, ArmV9Ops>(simd, self.hash_len, self.blocks, &mut out);
            out
        }
    }

    fn reference(p: &Params, input: &[u8], nonce: &[u8], block: u32) -> Digest {
        let mut state = initialise_state(p.n, p.k, p.hash_output());
        state.update(input);
        state.update(nonce);
        state.update(&block.to_le_bytes());
        let mut digest = [0; 64];
        let hash = state.finalize();
        digest[..hash.as_bytes().len()].copy_from_slice(hash.as_bytes());
        digest
    }

    #[test]
    fn all_simd_backends_consistent_and_match_blake2b_simd() {
        // Cover empty, sub-lane tails (1..8), and multi-batch odd lengths.
        let all_blocks: Vec<u32> = (0..67u32)
            .map(|i| i.wrapping_mul(0x9e37_79b9))
            .chain([0, 1, u32::MAX, u32::MAX - 1])
            .collect();
        let prefix: Vec<u8> = (0..HEADER_BYTES + NONCE_BYTES)
            .map(|i| (i * 31 + 7) as u8)
            .collect();
        // Zcash mainnet and regtest, plus other valid parameters.
        for (n, k) in [(200, 9), (48, 5), (96, 5), (144, 5), (96, 3)] {
            let p = Params::new(n, k).unwrap();
            let hash_len = usize::from(p.hash_output());
            // Only the combined prefix length is fixed.
            for split in [HEADER_BYTES, 0, 128, HEADER_BYTES + NONCE_BYTES] {
                let (input, nonce) = prefix.split_at(split);
                let midstate = Midstate::new(&p, input, nonce).unwrap();
                let expected: Vec<Digest> = all_blocks
                    .iter()
                    .map(|&block| reference(&p, input, nonce, block))
                    .collect();

                for len in [0, 1, 2, 3, 4, 5, 7, 8, 9, all_blocks.len()] {
                    let blocks = &all_blocks[..len];
                    let op = LeafHashCheckOp {
                        midstate,
                        hash_len,
                        blocks,
                    };
                    check_consistent(|| op);
                    let dispatched = check_dispatch(op);
                    assert_eq!(
                        dispatched,
                        expected[..len],
                        "({n}, {k}) split {split} len {len}"
                    );

                    let hasher = LeafHasher::new(&p, input, nonce).unwrap();
                    let mut verify_out = vec![[0xa5; 64]; len];
                    hasher.hash(blocks, &mut verify_out);
                    assert_eq!(
                        verify_out,
                        expected[..len],
                        "verify dispatch ({n}, {k}) split {split} len {len}"
                    );
                }
            }
        }
    }

    #[test]
    fn kernels_match_blake2b_simd() {
        // An odd count leaves a tail after every lane width.
        let blocks: Vec<u32> = (0..67u32)
            .map(|i| i.wrapping_mul(0x9e37_79b9))
            .chain([0, 1, u32::MAX, u32::MAX - 1])
            .collect();
        let prefix: Vec<u8> = (0..HEADER_BYTES + NONCE_BYTES)
            .map(|i| (i * 31 + 7) as u8)
            .collect();
        for (n, k) in [(200, 9), (48, 5), (96, 5), (144, 5), (96, 3)] {
            let p = Params::new(n, k).unwrap();
            for split in [HEADER_BYTES, 0, 128, HEADER_BYTES + NONCE_BYTES] {
                let (input, nonce) = prefix.split_at(split);
                for kernel in Kernel::supported() {
                    let hasher = LeafHasher::with_kernel(&p, input, nonce, kernel).unwrap();
                    let mut out = vec![[0xa5; 64]; blocks.len()];
                    hasher.hash(&blocks, &mut out);
                    for (block, digest) in blocks.iter().zip(&out) {
                        assert_eq!(
                            digest[..],
                            reference(&p, input, nonce, *block)[..],
                            "{kernel:?} ({n}, {k}) split {split} block {block}",
                        );
                    }
                }
            }
        }
    }

    /// Compares every kernel with `blake2b_simd` on every block index a
    /// Zcash solution can reach: indices have `collision_bit_length + 1`
    /// bits, and each block covers `indices_per_hash_output` of them.
    ///
    /// Run with `cargo test --release -p zakura-equihash -- --ignored`.
    #[test]
    #[ignore = "exhaustive; about 2^20 hashes per kernel"]
    fn kernels_match_blake2b_simd_on_every_reachable_block() {
        let prefix: Vec<u8> = (0..HEADER_BYTES + NONCE_BYTES)
            .map(|i| (i * 131 + 89) as u8)
            .collect();
        let (input, nonce) = prefix.split_at(HEADER_BYTES);
        for (n, k) in [(200, 9), (48, 5)] {
            let p = Params::new(n, k).unwrap();
            let max_index = (1u32 << (p.collision_bit_length() + 1)) - 1;
            let blocks: Vec<u32> = (0..=max_index / p.indices_per_hash_output()).collect();
            let expected: Vec<Digest> = blocks
                .iter()
                .map(|block| reference(&p, input, nonce, *block))
                .collect();
            for kernel in Kernel::supported() {
                let hasher = LeafHasher::with_kernel(&p, input, nonce, kernel).unwrap();
                let mut out = vec![[0; 64]; blocks.len()];
                hasher.hash(&blocks, &mut out);
                for (block, (digest, expected)) in out.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        digest[..],
                        expected[..],
                        "{kernel:?} ({n}, {k}) block {block}"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_other_prefix_lengths() {
        let p = Params::new(200, 9).unwrap();
        for len in [0, 12, 107, 139, 141, 268] {
            assert!(LeafHasher::new(&p, &vec![0; len], &[]).is_none(), "{len}");
        }
        assert!(LeafHasher::new(&p, &[0; HEADER_BYTES], &[0; NONCE_BYTES]).is_some());
    }
}
