//! Cross-backend consistency and scalar-equivalence tests for `simd_field`.
//!
//! Exercises `EmulatedScalar` (1 lane), `EmulatedNeon` (2 lanes),
//! `EmulatedArmV9` (2 lanes), `EmulatedX86V3` (4 lanes, AVX2),
//! `EmulatedX86V4C` (8 lanes, 5x52-bit AVX-512IFMA), and the host's native
//! backend via [`zakura_simd::check_dispatch`] and [`zakura_simd::check_consistent`].

use core::marker::PhantomData;
use std::{vec, vec::Vec};

use zakura_simd::{Operation, Simd, check_consistent, check_dispatch};

use crate::field::{
    PallasBase, PallasScalar, PastaField, PrimeModulus,
    pasta::test_support::{CORPUS_SEED, xorshift64},
};

use super::kernels::{
    AffineLadderDoubleOp, AffineLadderFusedPass1Op, AffineLadderFusedPass2Op, ButterflySliceOp,
    CHORD_MAX_LANES, ChordLevelOp, ChordOperands, ChordStorage, FoldWeightedOp, PowSqrtOp,
    SqrtChain, SqrtPowersOp, chord_inverse_scale,
};
use super::{Limbs, MAX_LANES, load_words, mul_mont_vec, sqr_mont_vec, store_words};

fn sample_loose_limbs<M: PrimeModulus>(seed: &mut u64, count: usize) -> Vec<Limbs> {
    let p = M::MODULUS;
    let two_p = M::TWICE_MODULUS;
    let sub_one = |x: Limbs| -> Limbs {
        let mut out = x;
        let mut borrow = 1u64;
        for limb in out.iter_mut() {
            let (v, b) = limb.overflowing_sub(borrow);
            *limb = v;
            borrow = u64::from(b);
        }
        out
    };
    let add_one = |x: Limbs| -> Limbs {
        let mut out = x;
        let mut carry = 1u64;
        for limb in out.iter_mut() {
            let (v, c) = limb.overflowing_add(carry);
            *limb = v;
            carry = u64::from(c);
        }
        out
    };
    let mut values = vec![
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        M::R,
        sub_one(p),
        p,
        add_one(p),
        sub_one(two_p),
        [u64::MAX, u64::MAX, u64::MAX, (1u64 << 62) - 1],
    ];
    while values.len() < count {
        let mut l = core::array::from_fn(|_| xorshift64(seed));
        l[3] &= (1u64 << 63) - 1;
        // Clamp below 2p by clearing bit 62 if >= 2p.
        let ge_two_p = (0..4)
            .rev()
            .find(|&i| l[i] != two_p[i])
            .is_none_or(|i| l[i] > two_p[i]);
        if ge_two_p {
            l[3] &= (1u64 << 62) - 1;
        }
        values.push(l);
    }
    values.truncate(count);
    values
}

/// Slice wrapper exercising the register-level leaf `mul_mont_vec` `Operation`.
#[derive(Clone, Copy)]
struct LeafMulSlice<'a, M: PrimeModulus> {
    a: &'a [Limbs],
    b: &'a [Limbs],
    marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus> Operation<S> for LeafMulSlice<'_, M> {
    type Output = Vec<Limbs>;

    #[inline(always)]
    fn portable(self, simd: S) -> Vec<Limbs> {
        let w = S::U64_LANES;
        let mut out = vec![[0u64; 4]; self.a.len()];
        let mut offset = 0;
        while offset < self.a.len() {
            let take = (self.a.len() - offset).min(w);
            let va = load_words(simd, &self.a[offset..offset + take]);
            let vb = load_words(simd, &self.b[offset..offset + take]);
            let vr = simd.execute(mul_mont_vec::<M, S>(va, vb));
            store_words(simd, vr, &mut out[offset..offset + take]);
            offset += take;
        }
        out
    }
}

/// Slice wrapper exercising the register-level leaf `sqr_mont_vec` `Operation`.
#[derive(Clone, Copy)]
struct LeafSqrSlice<'a, M: PrimeModulus> {
    a: &'a [Limbs],
    marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus> Operation<S> for LeafSqrSlice<'_, M> {
    type Output = Vec<Limbs>;

    #[inline(always)]
    fn portable(self, simd: S) -> Vec<Limbs> {
        let w = S::U64_LANES;
        let mut out = vec![[0u64; 4]; self.a.len()];
        let mut offset = 0;
        while offset < self.a.len() {
            let take = (self.a.len() - offset).min(w);
            let va = load_words(simd, &self.a[offset..offset + take]);
            let vr = simd.execute(sqr_mont_vec::<M, S>(va));
            store_words(simd, vr, &mut out[offset..offset + take]);
            offset += take;
        }
        out
    }
}

fn check_leaf_mul_and_sqr<M: PrimeModulus>() {
    let mut seed = CORPUS_SEED ^ 0x55aa_1234_5678_9abc;
    let a = sample_loose_limbs::<M>(&mut seed, 41);
    let b = sample_loose_limbs::<M>(&mut seed, 41);

    for len in [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 41] {
        let got_mul = check_dispatch(LeafMulSlice::<M> {
            a: &a[..len],
            b: &b[..len],
            marker: PhantomData,
        });
        let got_sqr = check_dispatch(LeafSqrSlice::<M> {
            a: &a[..len],
            marker: PhantomData,
        });
        for i in 0..len {
            let fa = PastaField::<M>::from_montgomery_limbs(a[i]);
            let fb = PastaField::<M>::from_montgomery_limbs(b[i]);
            let exp_mul = fa.mul(&fb).reduce().montgomery_limbs();
            let exp_sqr = fa.square().reduce().montgomery_limbs();
            assert_eq!(got_mul[i], exp_mul, "leaf mul mismatch at len={len}, i={i}");
            assert_eq!(got_sqr[i], exp_sqr, "leaf sqr mismatch at len={len}, i={i}");
        }
    }
}

#[test]
fn leaf_mul_and_sqr_match_scalar_across_all_backends() {
    check_leaf_mul_and_sqr::<PallasBase>();
    check_leaf_mul_and_sqr::<PallasScalar>();
}

/// Simple addition chain `x -> x^37` to verify `PowSqrtOp` across all backends.
#[derive(Clone, Copy)]
struct ToyChain;

impl<M: PrimeModulus> SqrtChain<M> for ToyChain {
    #[inline(always)]
    fn eval<T: bento::addchain::AdditionChain>(self, base: T) -> T {
        // 37 = 32 + 4 + 1 = ((1 * 2^3 + 1) * 2^2 + 1)
        let x9 = base.double_n_add(3, &base);
        x9.double_n_add(2, &base)
    }
}

fn check_pow_chain<M: PrimeModulus, const L: usize>() {
    let mut seed = CORPUS_SEED ^ (L as u64).wrapping_mul(0x9e37_79b9);
    let samples = sample_loose_limbs::<M>(&mut seed, L.max(16));
    let values: [Limbs; L] = core::array::from_fn(|i| samples[i]);
    let got = check_dispatch(PowSqrtOp::<M, ToyChain, L> {
        values,
        chain: ToyChain,
        marker: PhantomData,
    });
    for i in 0..L {
        let f = PastaField::<M>::from_montgomery_limbs(values[i]);
        let expected = f.pow_u64(37).reduce().montgomery_limbs();
        assert_eq!(got[i], expected, "pow chain mismatch at L={L}, i={i}");
    }
}

#[test]
fn pow_chain_matches_scalar_across_all_backends() {
    check_pow_chain::<PallasBase, 1>();
    check_pow_chain::<PallasBase, 2>();
    check_pow_chain::<PallasBase, 4>();
    check_pow_chain::<PallasBase, 7>();
    check_pow_chain::<PallasBase, 8>();
    check_pow_chain::<PallasBase, 16>();
    check_pow_chain::<PallasScalar, 1>();
    check_pow_chain::<PallasScalar, 4>();
    check_pow_chain::<PallasScalar, 8>();
}

fn check_sqrt_powers<M: PrimeModulus, const L: usize>() {
    let mut seed = CORPUS_SEED ^ 0x4242_1337 ^ (L as u64);
    let samples = sample_loose_limbs::<M>(&mut seed, L.max(16));
    let values: [Limbs; L] = core::array::from_fn(|i| samples[i]);
    let got = check_dispatch(SqrtPowersOp::<M, ToyChain, L> {
        values,
        digit_bits: 8,
        chain: ToyChain,
        marker: PhantomData,
    });
    for i in 0..L {
        let a = PastaField::<M>::from_montgomery_limbs(values[i]);
        let w = a.pow_u64(37);
        let x = a.mul(&w);
        let x3 = x.mul(&w);
        let x2 = (0..8).fold(x3, |v, _| v.square());
        let x1 = (0..8).fold(x2, |v, _| v.square());
        let x0 = (0..8).fold(x1, |v, _| v.square());
        assert_eq!(got[i].0, x.reduce().montgomery_limbs());
        assert_eq!(got[i].1[0], x0.reduce().montgomery_limbs());
        assert_eq!(got[i].1[1], x1.reduce().montgomery_limbs());
        assert_eq!(got[i].1[2], x2.reduce().montgomery_limbs());
        assert_eq!(got[i].1[3], x3.reduce().montgomery_limbs());
    }
}

#[test]
fn sqrt_powers_match_scalar_across_all_backends() {
    check_sqrt_powers::<PallasBase, 4>();
    check_sqrt_powers::<PallasBase, 8>();
    check_sqrt_powers::<PallasScalar, 4>();
    check_sqrt_powers::<PallasScalar, 8>();
}

struct VecChordStorage<M: PrimeModulus> {
    ops: Vec<ChordOperands>,
    scratch: Vec<Limbs>,
    out: Vec<(Limbs, Limbs)>,
    marker: PhantomData<M>,
}

impl<M: PrimeModulus> ChordStorage for VecChordStorage<M> {
    fn operands(&self, pair: usize) -> ChordOperands {
        self.ops[pair]
    }
    fn emit(&mut self, pair: usize, x: Limbs, y: Limbs) {
        self.out[pair] = (x, y);
    }
    fn scratch(&self, pair: usize) -> Limbs {
        self.scratch[pair]
    }
    fn set_scratch(&mut self, pair: usize, value: Limbs) {
        self.scratch[pair] = value;
    }
    fn invert(&mut self, lanes: &mut [Limbs]) -> bool {
        let count = lanes.len();
        assert!(count <= CHORD_MAX_LANES);
        let mut values = [PastaField::<M>::ONE; CHORD_MAX_LANES];
        let mut prefixes = [PastaField::<M>::ONE; CHORD_MAX_LANES];
        let mut product = PastaField::ONE;
        for i in 0..count {
            let v = PastaField::<M>::from_montgomery_limbs(lanes[i]);
            values[i] = v;
            prefixes[i] = product;
            product = product.mul(&v);
        }
        let Some(mut inv) = product.invert() else {
            return false;
        };
        let scale = PastaField::<M>::from_montgomery_limbs(chord_inverse_scale::<M>());
        for i in (0..count).rev() {
            lanes[i] = inv
                .mul(&prefixes[i])
                .mul(&scale)
                .reduce()
                .montgomery_limbs();
            inv = inv.mul(&values[i]);
        }
        true
    }
}

#[derive(Clone, Copy)]
struct ChordTestOp<'a, M: PrimeModulus> {
    ops: &'a [ChordOperands],
    marker: PhantomData<M>,
}

impl<S: Simd, M: PrimeModulus> Operation<S> for ChordTestOp<'_, M> {
    type Output = Option<Vec<(Limbs, Limbs)>>;

    #[inline(always)]
    fn portable(self, simd: S) -> Option<Vec<(Limbs, Limbs)>> {
        let n = self.ops.len();
        let mut storage = VecChordStorage::<M> {
            ops: self.ops.to_vec(),
            scratch: vec![[0; 4]; n],
            out: vec![([0; 4], [0; 4]); n],
            marker: PhantomData,
        };
        let ok = simd.execute(ChordLevelOp::<M, _> {
            pairs: n,
            storage: &mut storage,
            marker: PhantomData,
        });
        ok.then_some(storage.out)
    }
}

fn check_chord_level<M: PrimeModulus>() {
    let mut seed = CORPUS_SEED ^ 0xdead_beef_cafe_babe;
    let raw = sample_loose_limbs::<M>(&mut seed, 200);
    let canon: Vec<PastaField<M>> = raw
        .into_iter()
        .map(|l| {
            PastaField::<M>::from_montgomery_limbs(l)
                .reduce()
                .into_loose()
        })
        .collect();

    for n in [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33] {
        let mut ops = Vec::with_capacity(n);
        let mut expected = Vec::with_capacity(n);
        for i in 0..n {
            let lx = canon[(4 * i) % canon.len()];
            let ly = canon[(4 * i + 1) % canon.len()];
            let mut rx = canon[(4 * i + 2) % canon.len()];
            let ry = canon[(4 * i + 3) % canon.len()];
            if lx.reduce() == rx.reduce() {
                rx = rx.add(&PastaField::<M>::ONE).reduce().into_loose();
            }
            let slope = ry.sub(&ly).mul(&rx.sub(&lx).invert().unwrap());
            let x3 = slope.square().sub(&lx.add(&rx)).reduce();
            let y3 = slope.mul(&lx.sub(&x3)).sub(&ly).reduce();
            ops.push([
                lx.montgomery_limbs(),
                ly.montgomery_limbs(),
                rx.montgomery_limbs(),
                ry.montgomery_limbs(),
            ]);
            expected.push((x3.montgomery_limbs(), y3.montgomery_limbs()));
        }
        let got = check_dispatch(ChordTestOp::<M> {
            ops: &ops,
            marker: PhantomData,
        });
        assert_eq!(got, Some(expected), "chord_level mismatch for n={n}");

        // Equal x-coordinate in any pair must return None across all backends.
        if n > 0 {
            let mut bad = ops.clone();
            bad[n - 1][2] = bad[n - 1][0];
            let got_bad = check_dispatch(ChordTestOp::<M> {
                ops: &bad,
                marker: PhantomData,
            });
            assert_eq!(got_bad, None, "exceptional chord_level must return None");
        }
    }
}

#[test]
fn chord_level_matches_scalar_across_all_backends() {
    check_chord_level::<PallasBase>();
    check_chord_level::<PallasScalar>();
}

#[derive(Clone, Copy)]
struct ButterflyTestOp<'a, M: PrimeModulus, const DIF: bool> {
    left: &'a [PastaField<M>],
    right: &'a [PastaField<M>],
    twiddles: &'a [PastaField<M>],
}

impl<S: Simd, M: PrimeModulus, const DIF: bool> Operation<S> for ButterflyTestOp<'_, M, DIF> {
    type Output = (Vec<Limbs>, Vec<Limbs>);

    #[inline(always)]
    fn portable(self, simd: S) -> (Vec<Limbs>, Vec<Limbs>) {
        let mut left = self.left.to_vec();
        let mut right = self.right.to_vec();
        simd.execute(ButterflySliceOp::<M, DIF> {
            left: &mut left,
            right: &mut right,
            twiddles: self.twiddles,
        });
        (
            left.into_iter().map(|v| v.montgomery_limbs()).collect(),
            right.into_iter().map(|v| v.montgomery_limbs()).collect(),
        )
    }
}

fn check_butterflies<M: PrimeModulus>() {
    let mut seed = CORPUS_SEED ^ 0x1122_3344_5566_7788;
    let l_raw = sample_loose_limbs::<M>(&mut seed, 33);
    let r_raw = sample_loose_limbs::<M>(&mut seed, 33);
    let t_raw = sample_loose_limbs::<M>(&mut seed, 33);
    let left: Vec<_> = l_raw
        .into_iter()
        .map(PastaField::<M>::from_montgomery_limbs)
        .collect();
    let right: Vec<_> = r_raw
        .into_iter()
        .map(PastaField::<M>::from_montgomery_limbs)
        .collect();
    let twiddles: Vec<_> = t_raw
        .into_iter()
        .map(PastaField::<M>::from_montgomery_limbs)
        .collect();

    for len in [1, 2, 3, 4, 7, 8, 9, 16, 17, 33] {
        // DIT
        let (gl, gr) = check_dispatch(ButterflyTestOp::<M, false> {
            left: &left[..len],
            right: &right[..len],
            twiddles: &twiddles[..len],
        });
        // DIF
        let (dl, dr) = check_dispatch(ButterflyTestOp::<M, true> {
            left: &left[..len],
            right: &right[..len],
            twiddles: &twiddles[..len],
        });
        for i in 0..len {
            let prod = right[i].mul(&twiddles[i]);
            let exp_l = left[i].add(&prod).reduce().montgomery_limbs();
            let exp_r = left[i].sub(&prod).reduce().montgomery_limbs();
            assert_eq!(gl[i], exp_l, "DIT left mismatch len={len} i={i}");
            assert_eq!(gr[i], exp_r, "DIT right mismatch len={len} i={i}");

            let exp_dl = left[i].add(&right[i]).reduce().montgomery_limbs();
            let exp_dr = left[i]
                .sub(&right[i])
                .mul(&twiddles[i])
                .reduce()
                .montgomery_limbs();
            assert_eq!(dl[i], exp_dl, "DIF left mismatch len={len} i={i}");
            assert_eq!(dr[i], exp_dr, "DIF right mismatch len={len} i={i}");
        }
    }
}

#[test]
fn butterflies_match_scalar_across_all_backends() {
    check_butterflies::<PallasBase>();
    check_butterflies::<PallasScalar>();
}

fn check_fold<M: PrimeModulus>() {
    let mut seed = CORPUS_SEED ^ 0xabcd_ef01_2345_6789;
    let raw = sample_loose_limbs::<M>(&mut seed, 64);
    let pool: Vec<_> = raw
        .into_iter()
        .map(PastaField::<M>::from_montgomery_limbs)
        .collect();

    // Exercise ragged inputs, zero/one/loose weights, and > 200 terms (multi-flush).
    for (num_inputs, max_len) in [(3, 9), (8, 17), (250, 9)] {
        let mut storage: Vec<Vec<PastaField<M>>> = Vec::with_capacity(num_inputs);
        let mut weights: Vec<PastaField<M>> = Vec::with_capacity(num_inputs);
        for i in 0..num_inputs {
            let len = if i == 0 {
                max_len
            } else {
                (i * 5 + 3) % (max_len + 1)
            };
            let row: Vec<_> = (0..len)
                .map(|j| pool[(i * 7 + j * 3) % pool.len()])
                .collect();
            storage.push(row);
            weights.push(match i % 5 {
                0 => PastaField::ZERO,
                1 => PastaField::ONE,
                _ => pool[(i * 11 + 5) % pool.len()],
            });
        }
        let slices: Vec<&[PastaField<M>]> = storage.iter().map(Vec::as_slice).collect();

        // Expected via scalar arithmetic.
        let mut expected = vec![PastaField::<M>::ZERO; max_len];
        for (row, weight) in slices.iter().zip(&weights) {
            for (dst, val) in expected.iter_mut().zip(*row) {
                *dst = dst.add(&val.mul(weight));
            }
        }
        let expected_limbs: Vec<Limbs> = expected
            .into_iter()
            .map(|v| v.reduce().montgomery_limbs())
            .collect();

        let make_op = || {
            #[derive(Clone, Copy)]
            struct FoldRun<'a, M: PrimeModulus> {
                inputs: &'a [&'a [PastaField<M>]],
                weights: &'a [PastaField<M>],
                extent: usize,
            }
            impl<S: Simd, M: PrimeModulus> Operation<S> for FoldRun<'_, M> {
                type Output = Vec<Limbs>;
                fn portable(self, simd: S) -> Vec<Limbs> {
                    let mut out = vec![PastaField::<M>::ZERO; self.extent];
                    simd.execute(FoldWeightedOp {
                        inputs: self.inputs,
                        weights: self.weights,
                        output: &mut out,
                    });
                    out.into_iter().map(|v| v.montgomery_limbs()).collect()
                }
            }
            FoldRun {
                inputs: &slices,
                weights: &weights,
                extent: max_len,
            }
        };
        check_consistent(make_op);
        let got = check_dispatch(make_op());
        assert_eq!(
            got, expected_limbs,
            "fold mismatch for {num_inputs}x{max_len}"
        );
    }
    let _ = MAX_LANES;
}

#[test]
fn fold_weighted_matches_scalar_across_all_backends() {
    check_fold::<PallasBase>();
    check_fold::<PallasScalar>();
}

fn check_affine_ladder_ops<M: PrimeModulus>() {
    let mut seed = CORPUS_SEED ^ 0x9988_7766_5544_3322;
    let n = 17;
    let raw = sample_loose_limbs::<M>(&mut seed, 5 * n);
    let pxs: Vec<Limbs> = raw[0..n].to_vec();
    let pys: Vec<Limbs> = raw[n..2 * n].to_vec();
    let dxs: Vec<Limbs> = raw[2 * n..3 * n].to_vec();
    let dys: Vec<Limbs> = raw[3 * n..4 * n].to_vec();
    let invs: Vec<Limbs> = raw[4 * n..4 * n + n]
        .iter()
        .map(|l| PastaField::<M>::from_montgomery_limbs(*l).montgomery_limbs())
        .collect();

    // Test doubling op across all 5 emulated + native backends.
    #[derive(Clone, Copy)]
    struct DoubleRun<'a, M: PrimeModulus> {
        xs: &'a [Limbs],
        ys: &'a [Limbs],
        invs: &'a [Limbs],
        marker: PhantomData<M>,
    }
    impl<S: Simd, M: PrimeModulus> Operation<S> for DoubleRun<'_, M> {
        type Output = (Vec<Limbs>, Vec<Limbs>);
        fn portable(self, simd: S) -> (Vec<Limbs>, Vec<Limbs>) {
            let mut xs = self.xs.to_vec();
            let mut ys = self.ys.to_vec();
            simd.execute(AffineLadderDoubleOp::<M> {
                xs: &mut xs,
                ys: &mut ys,
                invs: self.invs,
                marker: PhantomData,
            });
            (xs, ys)
        }
    }
    let (got_x, got_y) = check_dispatch(DoubleRun::<M> {
        xs: &pxs,
        ys: &pys,
        invs: &invs,
        marker: PhantomData,
    });
    for i in 0..n {
        let x = PastaField::<M>::from_montgomery_limbs(pxs[i]);
        let y = PastaField::<M>::from_montgomery_limbs(pys[i]);
        let d = PastaField::<M>::from_montgomery_limbs(invs[i]);
        let xx = x.square();
        let slope = xx.double().add(&xx).mul(&d);
        let nx = slope.square().sub(&x.double());
        let ny = slope.mul(&x.sub(&nx)).sub(&y);
        assert_eq!(got_x[i], nx.reduce().montgomery_limbs());
        assert_eq!(got_y[i], ny.reduce().montgomery_limbs());
    }

    // Test fused 2P + D pass 1 & pass 2 across all 5 emulated + native backends.
    #[derive(Clone, Copy)]
    struct FusedRun<'a, M: PrimeModulus> {
        pxs: &'a [Limbs],
        pys: &'a [Limbs],
        dxs: &'a [Limbs],
        dys: &'a [Limbs],
        invs: &'a [Limbs],
        marker: PhantomData<M>,
    }
    impl<S: Simd, M: PrimeModulus> Operation<S> for FusedRun<'_, M> {
        type Output = (Vec<Limbs>, Vec<Limbs>, Vec<Limbs>);
        fn portable(self, simd: S) -> (Vec<Limbs>, Vec<Limbs>, Vec<Limbs>) {
            let n = self.pxs.len();
            let mut hs = vec![[0; 4]; n];
            let mut rs = vec![[0; 4]; n];
            let mut h2s = vec![[0; 4]; n];
            let mut denoms = vec![[0; 4]; n];
            simd.execute(AffineLadderFusedPass1Op::<M> {
                pxs: self.pxs,
                pys: self.pys,
                dxs: self.dxs,
                dys: self.dys,
                hs: &mut hs,
                rs: &mut rs,
                h2s: &mut h2s,
                denoms: &mut denoms,
                marker: PhantomData,
            });
            let mut xs = self.dxs.to_vec();
            let mut ys = self.pys.to_vec();
            simd.execute(AffineLadderFusedPass2Op::<M> {
                xs: &mut xs,
                ys: &mut ys,
                hs: &hs,
                rs: &rs,
                h2s: &h2s,
                invs: self.invs,
                marker: PhantomData,
            });
            (denoms, xs, ys)
        }
    }
    let (got_den, got_fx, got_fy) = check_dispatch(FusedRun::<M> {
        pxs: &pxs,
        pys: &pys,
        dxs: &dxs,
        dys: &dys,
        invs: &invs,
        marker: PhantomData,
    });
    for i in 0..n {
        let px = PastaField::<M>::from_montgomery_limbs(pxs[i]);
        let py = PastaField::<M>::from_montgomery_limbs(pys[i]);
        let dx = PastaField::<M>::from_montgomery_limbs(dxs[i]);
        let dy = PastaField::<M>::from_montgomery_limbs(dys[i]);
        let inv = PastaField::<M>::from_montgomery_limbs(invs[i]);
        let h = dx.sub(&px);
        let r = dy.sub(&py);
        let h2 = h.square();
        let denom = h2.mul(&px.double().add(&dx)).sub(&r.square());
        let a = py.mul(&inv);
        let b = a.mul(&h);
        let c = b.mul(&h2);
        let lambda = c.sub(&r);
        let nx = dx.add(&b.mul(&lambda).double().double());
        let ny = py.neg().sub(
            &PastaField::<M>::ONE
                .add(&a.mul(&lambda).double().double())
                .mul(&lambda.add(&c)),
        );
        assert_eq!(got_den[i], denom.reduce().montgomery_limbs());
        assert_eq!(got_fx[i], nx.reduce().montgomery_limbs());
        assert_eq!(got_fy[i], ny.reduce().montgomery_limbs());
    }
}

#[test]
fn affine_ladder_ops_match_scalar_across_all_backends() {
    check_affine_ladder_ops::<PallasBase>();
    check_affine_ladder_ops::<PallasScalar>();
}
