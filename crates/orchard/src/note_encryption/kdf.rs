//! Multi-lane single-block BLAKE2b-256 batch KDF for Orchard note encryption.
//!
//! Computes `BLAKE2b-256("Zcash_OrchardKDF", dhsecret || epk)` for `S::U64_LANES`
//! independent 64-byte inputs in lockstep using `zakura_simd`, with scalar
//! remainder handling via [`EmulatedScalar`].

use alloc::vec::Vec;
use zakura_simd::{ArmV9, EmulatedScalar, Operation, Simd, X86V4C};
use zeroize::Zeroize;

use super::SymmetricKey;

const KDF_ORCHARD_PERSONALIZATION: &[u8; 16] = b"Zcash_OrchardKDF";

const IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

/// Precomputed BLAKE2b-256 initial chaining state `IV ^ P` for 32-byte digest,
/// fanout = 1, depth = 1, and personalization `"Zcash_OrchardKDF"`.
const INIT_STATE: [u64; 8] = initial_state(KDF_ORCHARD_PERSONALIZATION);

/// Maximum `S::U64_LANES` handled via stack-allocated transpose buffers
/// (covers `EmulatedScalar` = 1, `Neon`/`ArmV9` = 2, `X86V3` = 4, `X86V4C` = 8).
const MAX_LANES: usize = 8;

/// BLAKE2b 64-byte input length counter (`t0 = 64`, `t1 = 0`).
const INPUT_LEN_BYTES: u64 = 64;

const SIGMA: [[usize; 16]; 12] = [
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

const fn initial_state(personal: &[u8; 16]) -> [u64; 8] {
    let p6 = u64::from_le_bytes([
        personal[0],
        personal[1],
        personal[2],
        personal[3],
        personal[4],
        personal[5],
        personal[6],
        personal[7],
    ]);
    let p7 = u64::from_le_bytes([
        personal[8],
        personal[9],
        personal[10],
        personal[11],
        personal[12],
        personal[13],
        personal[14],
        personal[15],
    ]);
    [
        // Parameter block word 0: digest_length = 32, key_length = 0, fanout = 1, depth = 1.
        IV[0] ^ 0x0101_0020,
        IV[1],
        IV[2],
        IV[3],
        IV[4],
        IV[5],
        IV[6] ^ p6,
        IV[7] ^ p7,
    ]
}

/// Computes `rotr64(a ^ b, R)` using ARMv9 `XAR` when available and native
/// `u64_rotate_right` (AVX-512 `vprorq` on `X86V4C`) otherwise.
struct XorRotr<S: Simd, const R: u32>(S::U64, S::U64);

impl<S: Simd, const R: u32> Operation<S> for XorRotr<S, R> {
    type Output = S::U64;

    #[inline(always)]
    fn portable(self, simd: S) -> S::U64 {
        simd.u64_xor_rotate_right::<R>(self.0, self.1)
    }

    #[inline(always)]
    fn arm_v9(self, simd: S) -> S::U64
    where
        S: ArmV9,
    {
        simd.u64_xor_rotate_right::<R>(self.0, self.1)
    }
}

/// Computes `a ^ b ^ c` using `EOR3` on `ArmV9` and `VPTERNLOGQ` on `X86V4C`.
struct Xor3<S: Simd>(S::U64, S::U64, S::U64);

impl<S: Simd> Operation<S> for Xor3<S> {
    type Output = S::U64;

    #[inline(always)]
    fn portable(self, simd: S) -> S::U64 {
        simd.u64_eor3(self.0, self.1, self.2)
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S) -> S::U64
    where
        S: X86V4C,
    {
        simd.u64_ternary::<0x96>(self.0, self.1, self.2)
    }

    #[inline(always)]
    fn arm_v9(self, simd: S) -> S::U64
    where
        S: ArmV9,
    {
        simd.u64_eor3(self.0, self.1, self.2)
    }
}

#[inline(always)]
fn read_u64_le(bytes: &[u8; 32], word: usize) -> u64 {
    let off = word * 8;
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

/// Returns `Some(m[idx])` for non-zero message words (`0..8`) and `None` for
/// the zero-padded upper half (`8..16`) of a 64-byte single-block input.
#[inline(always)]
fn msg_word<T: Copy>(m: &[T; 8], idx: usize) -> Option<T> {
    if idx < 8 { Some(m[idx]) } else { None }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline)]
fn g<S: Simd>(
    simd: S,
    v: &mut [S::U64; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    x: Option<S::U64>,
    y: Option<S::U64>,
) {
    let mut va = simd.u64_add(v[a], v[b]);
    if let Some(mx) = x {
        va = simd.u64_add(va, mx);
    }
    let vd = simd.execute(XorRotr::<S, 32>(v[d], va));
    let vc = simd.u64_add(v[c], vd);
    let vb = simd.execute(XorRotr::<S, 24>(v[b], vc));

    let mut va = simd.u64_add(va, vb);
    if let Some(my) = y {
        va = simd.u64_add(va, my);
    }
    let vd = simd.execute(XorRotr::<S, 16>(vd, va));
    let vc = simd.u64_add(vc, vd);
    let vb = simd.execute(XorRotr::<S, 63>(vb, vc));

    v[a] = va;
    v[b] = vb;
    v[c] = vc;
    v[d] = vd;
}

#[cfg_attr(not(debug_assertions), inline(always))]
#[cfg_attr(debug_assertions, inline)]
fn round<S: Simd, const R: usize>(simd: S, v: &mut [S::U64; 16], m: &[S::U64; 8]) {
    let s = SIGMA[R];
    // Column step
    g(simd, v, 0, 4, 8, 12, msg_word(m, s[0]), msg_word(m, s[1]));
    g(simd, v, 1, 5, 9, 13, msg_word(m, s[2]), msg_word(m, s[3]));
    g(simd, v, 2, 6, 10, 14, msg_word(m, s[4]), msg_word(m, s[5]));
    g(simd, v, 3, 7, 11, 15, msg_word(m, s[6]), msg_word(m, s[7]));
    // Diagonal step
    g(simd, v, 0, 5, 10, 15, msg_word(m, s[8]), msg_word(m, s[9]));
    g(
        simd,
        v,
        1,
        6,
        11,
        12,
        msg_word(m, s[10]),
        msg_word(m, s[11]),
    );
    g(simd, v, 2, 7, 8, 13, msg_word(m, s[12]), msg_word(m, s[13]));
    g(simd, v, 3, 4, 9, 14, msg_word(m, s[14]), msg_word(m, s[15]));
}

/// Hashes exactly `S::U64_LANES` independent `(dhsecret, epk)` pairs in lockstep
/// and appends the resulting 32-byte symmetric keys to `out`.
#[inline(always)]
fn compress_lanes<S: Simd>(simd: S, chunk: &[([u8; 32], &[u8; 32])], out: &mut Vec<SymmetricKey>) {
    let lanes = S::U64_LANES;
    debug_assert_eq!(chunk.len(), lanes);
    debug_assert!(lanes <= MAX_LANES);

    let mut buf = [0u64; MAX_LANES];
    let mut m = [simd.u64_splat(0); 8];

    for (word, slot) in m[0..4].iter_mut().enumerate() {
        for (lane, (dhsecret, _)) in chunk.iter().enumerate() {
            buf[lane] = read_u64_le(dhsecret, word);
        }
        *slot = simd.u64_load(&buf[..lanes]);
    }
    for (word, slot) in m[4..8].iter_mut().enumerate() {
        for (lane, (_, epk)) in chunk.iter().enumerate() {
            buf[lane] = read_u64_le(epk, word);
        }
        *slot = simd.u64_load(&buf[..lanes]);
    }

    let h0 = simd.u64_splat(INIT_STATE[0]);
    let h1 = simd.u64_splat(INIT_STATE[1]);
    let h2 = simd.u64_splat(INIT_STATE[2]);
    let h3 = simd.u64_splat(INIT_STATE[3]);

    let mut v = [
        h0,
        h1,
        h2,
        h3,
        simd.u64_splat(INIT_STATE[4]),
        simd.u64_splat(INIT_STATE[5]),
        simd.u64_splat(INIT_STATE[6]),
        simd.u64_splat(INIT_STATE[7]),
        simd.u64_splat(IV[0]),
        simd.u64_splat(IV[1]),
        simd.u64_splat(IV[2]),
        simd.u64_splat(IV[3]),
        simd.u64_splat(IV[4] ^ INPUT_LEN_BYTES),
        simd.u64_splat(IV[5]),
        simd.u64_splat(!IV[6]),
        simd.u64_splat(IV[7]),
    ];

    round::<S, 0>(simd, &mut v, &m);
    round::<S, 1>(simd, &mut v, &m);
    round::<S, 2>(simd, &mut v, &m);
    round::<S, 3>(simd, &mut v, &m);
    round::<S, 4>(simd, &mut v, &m);
    round::<S, 5>(simd, &mut v, &m);
    round::<S, 6>(simd, &mut v, &m);
    round::<S, 7>(simd, &mut v, &m);
    round::<S, 8>(simd, &mut v, &m);
    round::<S, 9>(simd, &mut v, &m);
    round::<S, 10>(simd, &mut v, &m);
    round::<S, 11>(simd, &mut v, &m);

    let out0 = simd.execute(Xor3::<S>(h0, v[0], v[8]));
    let out1 = simd.execute(Xor3::<S>(h1, v[1], v[9]));
    let out2 = simd.execute(Xor3::<S>(h2, v[2], v[10]));
    let out3 = simd.execute(Xor3::<S>(h3, v[3], v[11]));

    let mut w0 = [0u64; MAX_LANES];
    let mut w1 = [0u64; MAX_LANES];
    let mut w2 = [0u64; MAX_LANES];
    let mut w3 = [0u64; MAX_LANES];
    simd.u64_store(out0, &mut w0[..lanes]);
    simd.u64_store(out1, &mut w1[..lanes]);
    simd.u64_store(out2, &mut w2[..lanes]);
    simd.u64_store(out3, &mut w3[..lanes]);

    for lane in 0..lanes {
        let mut key = [0u8; 32];
        key[0..8].copy_from_slice(&w0[lane].to_le_bytes());
        key[8..16].copy_from_slice(&w1[lane].to_le_bytes());
        key[16..24].copy_from_slice(&w2[lane].to_le_bytes());
        key[24..32].copy_from_slice(&w3[lane].to_le_bytes());
        out.push(SymmetricKey::from(key));
        key.zeroize();
    }

    buf.zeroize();
    w0.zeroize();
    w1.zeroize();
    w2.zeroize();
    w3.zeroize();
}

/// SIMD operation that evaluates `KDF_Orchard` across a batch of `(dhsecret, epk)` pairs.
#[derive(Clone, Copy)]
pub(super) struct BatchKdf<'a, 'b> {
    pub(super) inputs: &'a [([u8; 32], &'b [u8; 32])],
}

impl<S: Simd> Operation<S> for BatchKdf<'_, '_> {
    type Output = Vec<SymmetricKey>;

    #[inline(always)]
    fn portable(self, simd: S) -> Vec<SymmetricKey> {
        let mut out = Vec::with_capacity(self.inputs.len());
        let lanes = S::U64_LANES;
        if lanes <= MAX_LANES {
            let chunks = self.inputs.chunks_exact(lanes);
            let remainder = chunks.remainder();
            for chunk in chunks {
                compress_lanes(simd, chunk, &mut out);
            }
            for item in remainder {
                compress_lanes(EmulatedScalar, core::slice::from_ref(item), &mut out);
            }
        } else {
            for item in self.inputs {
                compress_lanes(EmulatedScalar, core::slice::from_ref(item), &mut out);
            }
        }
        out
    }
}

/// Evaluates `KDF_Orchard` over all `(dhsecret, epk)` pairs using the best SIMD
/// backend available on the current CPU.
pub(super) fn kdf_batch(inputs: &[([u8; 32], &[u8; 32])]) -> Vec<SymmetricKey> {
    if inputs.is_empty() {
        return Vec::new();
    }
    zakura_simd::dispatch(BatchKdf { inputs })
}
