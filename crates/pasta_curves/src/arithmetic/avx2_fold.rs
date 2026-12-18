//! Multi-lane SIMD deferred multiply-accumulate for the Pasta fields.
//!
//! Accumulates weighted sums `sum_k t_k s_k` per row using
//! [`super::simd_field`] (`zakura_simd`), automatically dispatching to
//! portable radix-2^29 17-column accumulators (`Field29`) across NEON, AVX2,
//! and Scalar, and 5x52-bit AVX-512IFMA 10-column accumulators (`Field52`) on
//! `X86V4C` with zero `unsafe`.

use alloc::vec::Vec;

use zakura_simd::{Operation, Simd, X86V4C};

use super::simd_field::{COLS29, COLS52, Field29, Field52, MAX_LANES};

/// Terms between carry passes in the radix-2^29 accumulator.
const CARRY_EVERY: u32 = 6;
/// The most terms one [`reduce`] accepts (`(T / 4 + 1) p < 64 p` in radix-2^29
/// and `(T / 2 + 1) p < 126 p` in radix-2^52 before halving).
#[allow(dead_code)]
pub(crate) const MAX_TERMS: u32 = 248;

/// Backend-specific column storage for [`Lanes`].
///
/// Each chunk holds `lanes_per_chunk` consecutive rows in limb-major order
/// (`cols * lanes_per_chunk` `u64`s).
#[derive(Clone, Default)]
enum Storage {
    #[default]
    Empty,
    /// Portable radix-2^29: 17 columns per chunk of `lanes_per_chunk` rows.
    Radix29 {
        lanes_per_chunk: usize,
        data: Vec<u64>,
    },
    /// `X86V4C` 5x52-bit IFMA: 10 columns per chunk of 8 rows.
    Radix52 { data: Vec<u64> },
}

/// Deferred multiply-accumulate lanes for a run of rows.
#[derive(Clone, Default)]
pub(crate) struct Lanes {
    storage: Storage,
    len: usize,
    /// Terms since the last carry pass (radix-2^29).
    pending: u32,
    /// Terms since the last (re)initialization.
    terms: u32,
}

#[allow(dead_code)]
impl Lanes {
    /// Resizes to `len` rows and forgets the previous fold's term counts.
    pub(crate) fn resize(&mut self, len: usize) {
        self.len = len;
        self.pending = 0;
        self.terms = 0;
    }

    /// Number of rows.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Terms accumulated since initialization.
    pub(crate) fn terms(&self) -> u32 {
        self.terms
    }
}

/// Updates term counters; returns whether this term ends a radix-2^29 carry period.
fn begin_term(lanes: &mut Lanes, init: bool) -> bool {
    if init {
        lanes.terms = 1;
        lanes.pending = 1;
        return false;
    }
    assert!(
        lanes.terms < MAX_TERMS,
        "a deferred sum exceeded its term limit"
    );
    lanes.terms += 1;
    lanes.pending += 1;
    if lanes.pending == CARRY_EVERY {
        lanes.pending = 0;
        true
    } else {
        false
    }
}

#[inline(always)]
fn ensure_storage29(storage: &mut Storage, len: usize, w: usize, init: bool) -> &mut [u64] {
    let chunks = len.div_ceil(w);
    let words = chunks * COLS29 * w;
    let needs_replace = !matches!(
        storage,
        Storage::Radix29 {
            lanes_per_chunk,
            ..
        } if *lanes_per_chunk == w
    );
    if needs_replace {
        *storage = Storage::Radix29 {
            lanes_per_chunk: w,
            data: alloc::vec![0u64; words],
        };
    }
    match storage {
        Storage::Radix29 { data, .. } => {
            if init || data.len() != words {
                data.resize(words, 0);
            }
            data
        }
        _ => unreachable!(),
    }
}

#[inline(always)]
fn ensure_storage52(storage: &mut Storage, len: usize, w: usize, init: bool) -> &mut [u64] {
    let chunks = len.div_ceil(w);
    let words = chunks * COLS52 * w;
    if !matches!(storage, Storage::Radix52 { .. }) {
        *storage = Storage::Radix52 {
            data: alloc::vec![0u64; words],
        };
    }
    match storage {
        Storage::Radix52 { data } => {
            if init || data.len() != words {
                data.resize(words, 0);
            }
            data
        }
        _ => unreachable!(),
    }
}

struct AccumulatePowerOp<'a> {
    lanes: &'a mut Lanes,
    terms: &'a [[u64; 4]],
    power32: [u64; 4],
    init: bool,
}

impl<S: Simd> Operation<S> for AccumulatePowerOp<'_> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let w = S::U64_LANES;
        let len = self.lanes.len;
        let after_carry = begin_term(self.lanes, self.init);
        let data = ensure_storage29(&mut self.lanes.storage, len, w, self.init);
        let s = Field29::splat_limbs(simd, &self.power32);
        let zero = simd.u64_splat(0);
        let stride = COLS29 * w;

        for (chunk_idx, t_slice) in self.terms.chunks(w).enumerate() {
            let t = Field29::load_lanes(simd, t_slice);
            let slot = &mut data[chunk_idx * stride..(chunk_idx + 1) * stride];
            let mut cols = [zero; COLS29];
            if !self.init {
                for c in 0..COLS29 {
                    cols[c] = simd.u64_load(&slot[c * w..(c + 1) * w]);
                }
            }
            t.mac_cols(simd, s, &mut cols);
            if !self.init && after_carry {
                Field29::carry_cols(simd, &mut cols);
            }
            for c in 0..COLS29 {
                simd.u64_store(cols[c], &mut slot[c * w..(c + 1) * w]);
            }
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let len = self.lanes.len;
        let _ = begin_term(self.lanes, self.init);
        let data = ensure_storage52(&mut self.lanes.storage, len, w, self.init);
        let s = Field52::splat_limbs(simd, &self.power32);
        let zero = simd.u64_splat(0);
        let stride = COLS52 * w;

        for (chunk_idx, t_slice) in self.terms.chunks(w).enumerate() {
            let t = Field52::load_lanes(simd, t_slice);
            let slot = &mut data[chunk_idx * stride..(chunk_idx + 1) * stride];
            let mut cols = [zero; COLS52];
            if !self.init {
                for c in 0..COLS52 {
                    cols[c] = simd.u64_load(&slot[c * w..(c + 1) * w]);
                }
            }
            t.mac_cols(simd, s, &mut cols);
            for c in 0..COLS52 {
                simd.u64_store(cols[c], &mut slot[c * w..(c + 1) * w]);
            }
        }
    }
}

struct AccumulateProductsOp<'a> {
    lanes: &'a mut Lanes,
    terms: &'a [[u64; 4]],
    factors: &'a [[u64; 4]],
    init: bool,
}

impl<S: Simd> Operation<S> for AccumulateProductsOp<'_> {
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let w = S::U64_LANES;
        let len = self.lanes.len;
        let after_carry = begin_term(self.lanes, self.init);
        let data = ensure_storage29(&mut self.lanes.storage, len, w, self.init);
        let zero = simd.u64_splat(0);
        let stride = COLS29 * w;

        for (chunk_idx, (t_slice, f_slice)) in
            self.terms.chunks(w).zip(self.factors.chunks(w)).enumerate()
        {
            let t = Field29::load_lanes(simd, t_slice);
            let f = Field29::load_lanes(simd, f_slice).shl5(simd);
            let slot = &mut data[chunk_idx * stride..(chunk_idx + 1) * stride];
            let mut cols = [zero; COLS29];
            if !self.init {
                for c in 0..COLS29 {
                    cols[c] = simd.u64_load(&slot[c * w..(c + 1) * w]);
                }
            }
            t.mac_cols(simd, f, &mut cols);
            if !self.init && after_carry {
                Field29::carry_cols(simd, &mut cols);
            }
            for c in 0..COLS29 {
                simd.u64_store(cols[c], &mut slot[c * w..(c + 1) * w]);
            }
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let len = self.lanes.len;
        let _ = begin_term(self.lanes, self.init);
        let data = ensure_storage52(&mut self.lanes.storage, len, w, self.init);
        let zero = simd.u64_splat(0);
        let stride = COLS52 * w;

        for (chunk_idx, (t_slice, f_slice)) in
            self.terms.chunks(w).zip(self.factors.chunks(w)).enumerate()
        {
            let t = Field52::load_lanes(simd, t_slice);
            // Canonical `f < p` shifted by 5 is `< 32p < 2^260`, so every
            // 52-bit limb fits `u64_madd52lo`/`u64_madd52hi` without truncation.
            let f = Field52::load_lanes(simd, f_slice).shl5(simd);
            let slot = &mut data[chunk_idx * stride..(chunk_idx + 1) * stride];
            let mut cols = [zero; COLS52];
            if !self.init {
                for c in 0..COLS52 {
                    cols[c] = simd.u64_load(&slot[c * w..(c + 1) * w]);
                }
            }
            t.mac_cols(simd, f, &mut cols);
            for c in 0..COLS52 {
                simd.u64_store(cols[c], &mut slot[c * w..(c + 1) * w]);
            }
        }
    }
}

struct ReduceOp<'a, const P0: u64, const P1: u64, const P2: u64, const P3: u64> {
    lanes: &'a Lanes,
    out: &'a mut [[u64; 4]],
}

impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64> Operation<S>
    for ReduceOp<'_, P0, P1, P2, P3>
{
    type Output = ();

    #[inline(always)]
    fn portable(self, simd: S) {
        let w = S::U64_LANES;
        let stride = COLS29 * w;
        let zero = simd.u64_splat(0);
        let Storage::Radix29 {
            lanes_per_chunk,
            data,
        } = &self.lanes.storage
        else {
            for slot in self.out.iter_mut() {
                *slot = [0; 4];
            }
            return;
        };
        assert_eq!(*lanes_per_chunk, w);
        for (chunk_idx, out_chunk) in self.out.chunks_mut(w).enumerate() {
            let slot = &data[chunk_idx * stride..(chunk_idx + 1) * stride];
            let mut cols = [zero; COLS29];
            for c in 0..COLS29 {
                cols[c] = simd.u64_load(&slot[c * w..(c + 1) * w]);
            }
            let v = Field29::reduce_cols::<P0, P1, P2, P3>(simd, cols)
                .canonical::<P0, P1, P2, P3>(simd);
            let mut buf = [[0u64; 4]; MAX_LANES];
            v.store_lanes(simd, &mut buf[..out_chunk.len()]);
            out_chunk.copy_from_slice(&buf[..out_chunk.len()]);
        }
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S)
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let stride = COLS52 * w;
        let zero = simd.u64_splat(0);
        let Storage::Radix52 { data } = &self.lanes.storage else {
            for slot in self.out.iter_mut() {
                *slot = [0; 4];
            }
            return;
        };
        for (chunk_idx, out_chunk) in self.out.chunks_mut(w).enumerate() {
            let slot = &data[chunk_idx * stride..(chunk_idx + 1) * stride];
            let mut cols = [zero; COLS52];
            for c in 0..COLS52 {
                cols[c] = simd.u64_load(&slot[c * w..(c + 1) * w]);
            }
            // Terms were scaled by 32 = 2^5, while `reduce_cols` divides by
            // `2^260 = 16 * 2^256`, leaving `2 * sum`. One `halve_canonical`
            // recovers the exact scalar Montgomery sum in `[0, p)`.
            let v = Field52::reduce_cols::<P0, P1, P2, P3>(simd, cols)
                .canonical::<P0, P1, P2, P3>(simd)
                .halve_canonical::<P0, P1, P2, P3>(simd);
            let mut buf = [[0u64; 4]; MAX_LANES];
            v.store_lanes(simd, &mut buf[..out_chunk.len()]);
            out_chunk.copy_from_slice(&buf[..out_chunk.len()]);
        }
    }
}

/// Accumulates `terms[i] * power32` into row `i`, where `power32` is the
/// canonical Montgomery form of 32 times the power. `init` starts a new sum.
#[allow(dead_code)]
pub(crate) fn accumulate_power(
    lanes: &mut Lanes,
    terms: &[[u64; 4]],
    power32: [u64; 4],
    init: bool,
) {
    assert_eq!(terms.len(), lanes.len);
    zakura_simd::dispatch(AccumulatePowerOp {
        lanes,
        terms,
        power32,
        init,
    });
}

/// Accumulates `terms[i] * factors[i]` into row `i` (both canonical
/// Montgomery limbs). `init` starts a new sum.
#[allow(dead_code)]
pub(crate) fn accumulate_products(
    lanes: &mut Lanes,
    terms: &[[u64; 4]],
    factors: &[[u64; 4]],
    init: bool,
) {
    assert_eq!(terms.len(), lanes.len);
    assert_eq!(factors.len(), lanes.len);
    zakura_simd::dispatch(AccumulateProductsOp {
        lanes,
        terms,
        factors,
        init,
    });
}

/// Writes each row's canonical sum to `out`.
#[allow(dead_code)]
pub(crate) fn reduce<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    lanes: &Lanes,
    out: &mut [[u64; 4]],
) {
    assert_eq!(out.len(), lanes.len);
    zakura_simd::dispatch(ReduceOp::<P0, P1, P2, P3> { lanes, out });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fp, Fq};
    use ff::Field;
    use rand::SeedableRng;
    use rand_xorshift::XorShiftRng;
    use zakura_simd::{check_consistent, check_dispatch};

    use super::super::simd_field::{PALLAS_MODULUS, VESTA_MODULUS};

    macro_rules! fold_tests {
        ($name:ident, $field:ident, $p:expr) => {
            #[test]
            fn $name() {
                const P: [u64; 4] = $p;
                let mut rng = XorShiftRng::from_seed([0x6b; 16]);
                let thirty_two = <$field>::from(32);

                for (rows, num_power, num_prod) in [
                    (1usize, 1usize, 0usize),
                    (3, 2, 3),
                    (8, 7, 5),
                    (17, 12, 12),
                    (9, 124, 124), // 248 == MAX_TERMS
                ] {
                    let power_terms: Vec<Vec<[u64; 4]>> = (0..num_power)
                        .map(|t| {
                            (0..rows)
                                .map(|r| {
                                    if (t + r) % 11 == 0 {
                                        (-<$field>::ONE).0
                                    } else {
                                        <$field>::random(&mut rng).0
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    let powers: Vec<$field> = (0..num_power)
                        .map(|t| {
                            if t == 0 {
                                -<$field>::ONE
                            } else {
                                <$field>::random(&mut rng)
                            }
                        })
                        .collect();
                    let powers32: Vec<[u64; 4]> = powers.iter().map(|p| (*p * thirty_two).0).collect();

                    let prod_terms: Vec<Vec<[u64; 4]>> = (0..num_prod)
                        .map(|_| {
                            (0..rows)
                                .map(|r| {
                                    if r % 9 == 0 {
                                        (-<$field>::ONE).0
                                    } else {
                                        <$field>::random(&mut rng).0
                                    }
                                })
                                .collect()
                        })
                        .collect();
                    let prod_factors: Vec<Vec<[u64; 4]>> = (0..num_prod)
                        .map(|_| {
                            (0..rows)
                                .map(|r| {
                                    if r % 7 == 0 {
                                        (-<$field>::ONE).0
                                    } else {
                                        <$field>::random(&mut rng).0
                                    }
                                })
                                .collect()
                        })
                        .collect();

                    let mut expected = alloc::vec![<$field>::ZERO; rows];
                    for (ts, p) in power_terms.iter().zip(&powers) {
                        for (acc, t) in expected.iter_mut().zip(ts) {
                            *acc += $field(*t) * p;
                        }
                    }
                    for (ts, fs) in prod_terms.iter().zip(&prod_factors) {
                        for ((acc, t), f) in expected.iter_mut().zip(ts).zip(fs) {
                            *acc += $field(*t) * $field(*f);
                        }
                    }
                    let expected_limbs: Vec<[u64; 4]> = expected.iter().map(|v| v.0).collect();

                    #[derive(Clone, Copy)]
                    struct FoldRun<'a> {
                        rows: usize,
                        power_terms: &'a [Vec<[u64; 4]>],
                        powers32: &'a [[u64; 4]],
                        prod_terms: &'a [Vec<[u64; 4]>],
                        prod_factors: &'a [Vec<[u64; 4]>],
                    }

                    impl<S: Simd> Operation<S> for FoldRun<'_> {
                        type Output = Vec<[u64; 4]>;
                        fn portable(self, simd: S) -> Vec<[u64; 4]> {
                            let mut lanes = Lanes::default();
                            lanes.resize(self.rows);
                            let mut first = true;
                            for (ts, &p32) in self.power_terms.iter().zip(self.powers32) {
                                simd.execute(AccumulatePowerOp {
                                    lanes: &mut lanes,
                                    terms: ts,
                                    power32: p32,
                                    init: first,
                                });
                                first = false;
                            }
                            for (ts, fs) in self.prod_terms.iter().zip(self.prod_factors) {
                                simd.execute(AccumulateProductsOp {
                                    lanes: &mut lanes,
                                    terms: ts,
                                    factors: fs,
                                    init: first,
                                });
                                first = false;
                            }
                            let mut out = alloc::vec![[0u64; 4]; self.rows];
                            simd.execute(ReduceOp::<{ P[0] }, { P[1] }, { P[2] }, { P[3] }> {
                                lanes: &lanes,
                                out: &mut out,
                            });
                            out
                        }
                    }

                    let op = FoldRun {
                        rows,
                        power_terms: &power_terms,
                        powers32: &powers32,
                        prod_terms: &prod_terms,
                        prod_factors: &prod_factors,
                    };
                    check_consistent(|| op);
                    let got = check_dispatch(op);
                    assert_eq!(
                        got, expected_limbs,
                        "fold mismatch rows={rows} power={num_power} prod={num_prod}"
                    );
                }
            }
        };
    }

    fold_tests!(
        fp_fold_matches_scalar_across_all_backends,
        Fp,
        PALLAS_MODULUS
    );
    fold_tests!(
        fq_fold_matches_scalar_across_all_backends,
        Fq,
        VESTA_MODULUS
    );
}
