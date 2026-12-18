//! Multi-lane SIMD arithmetic for the square-root exponentiation chain.
//!
//! [`crate::pallas::Affine::batch_from_bytes`] spends nearly all of its time in
//! one square root per point, a chain of about 250 squarings. This module runs
//! multiple chains in parallel using [`super::simd_field`] (`zakura_simd`),
//! automatically dispatching to portable radix-2^29 vectors (`Field29`) across
//! NEON, AVX2, and Scalar, and 5x52-bit AVX-512IFMA (`Field52`) on `X86V4C`
//! with zero `unsafe`.

use zakura_simd::{Operation, Simd, X86V4C};

use super::fields::SqrtTableHelpers;
use super::simd_field::{self, Field29, Field52, L29, scale_pow2_mod};

/// Little-endian 256-bit integers, four per vector group, `G` groups.
#[allow(dead_code)]
pub(crate) type Lanes<const G: usize> = [[[u64; 4]; 4]; G];

/// Dispatched `Operation` evaluating the square-root exponentiation chain over
/// `G` groups of four lanes (`4 * G` total elements).
#[derive(Clone, Copy)]
struct SqrtChainGroupsOp<
    'a,
    const P0: u64,
    const P1: u64,
    const P2: u64,
    const P3: u64,
    const G: usize,
> {
    u: &'a Lanes<G>,
    c_in: &'a [u64; 4],
    c_out: &'a [u64; 4],
    steps: &'a [(u32, u32)],
    final_squarings: u32,
}

impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64, const G: usize>
    Operation<S> for SqrtChainGroupsOp<'_, P0, P1, P2, P3, G>
{
    type Output = [Lanes<G>; 5];

    #[inline(always)]
    fn portable(self, simd: S) -> [Lanes<G>; 5] {
        let w = S::U64_LANES;
        let total = 4 * G;
        let c_in = Field29::splat_limbs(simd, self.c_in);
        let c_out = Field29::splat_limbs(simd, self.c_out);
        let mut out = [[[[0u64; 4]; 4]; G]; 5];

        let load_chunk = |start: usize, take: usize| -> Field29<S> {
            let mut buf = [[0u64; 4]; simd_field::MAX_LANES];
            for (i, slot) in buf[..take].iter_mut().enumerate() {
                let idx = start + i;
                *slot = self.u[idx / 4][idx % 4];
            }
            Field29::load_lanes(simd, &buf[..take]).mul::<P0, P1, P2, P3>(simd, c_in)
        };

        let store_chunk = |slot: &mut Lanes<G>, start: usize, take: usize, val: Field29<S>| {
            let mut buf = [[0u64; 4]; simd_field::MAX_LANES];
            val.mul::<P0, P1, P2, P3>(simd, c_out)
                .canonical::<P0, P1, P2, P3>(simd)
                .store_lanes(simd, &mut buf[..take]);
            for (i, &val) in buf[..take].iter().enumerate() {
                let idx = start + i;
                slot[idx / 4][idx % 4] = val;
            }
        };

        #[inline(always)]
        fn run<
            S: Simd,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const K: usize,
        >(
            simd: S,
            x: [Field29<S>; K],
            steps: &[(u32, u32)],
            final_squarings: u32,
        ) -> [[Field29<S>; K]; 5] {
            let sqr_n = |mut t: [Field29<S>; K], n: u32| {
                for _ in 0..n {
                    for v in t.iter_mut() {
                        *v = v.sqr::<P0, P1, P2, P3>(simd);
                    }
                }
                t
            };
            let mul_k = |mut a: [Field29<S>; K], b: [Field29<S>; K]| {
                for (a, b) in a.iter_mut().zip(b) {
                    *a = a.mul::<P0, P1, P2, P3>(simd, b);
                }
                a
            };
            let x2 = sqr_n(x, 1);
            let x3 = mul_k(x2, x);
            let x7 = mul_k(sqr_n(x3, 1), x);
            let x9 = mul_k(x7, x2);
            let x11 = mul_k(x9, x2);
            let x13 = mul_k(x11, x2);
            let mut acc = x;
            for &(n, e) in steps {
                let by = match e {
                    1 => x,
                    3 => x3,
                    7 => x7,
                    9 => x9,
                    11 => x11,
                    13 => x13,
                    _ => unreachable!("addition-chain step multiplies by an unsupported power"),
                };
                acc = mul_k(sqr_n(acc, n), by);
            }
            let v = sqr_n(acc, final_squarings);
            let uv = mul_k(x, v);
            let x3 = mul_k(uv, v);
            let x2 = sqr_n(x3, 8);
            let x1 = sqr_n(x2, 8);
            let x0 = sqr_n(x1, 8);
            [uv, x0, x1, x2, x3]
        }

        let mut offset = 0;
        while offset + 2 * w <= total {
            let v0 = load_chunk(offset, w);
            let v1 = load_chunk(offset + w, w);
            let res = run::<S, P0, P1, P2, P3, 2>(simd, [v0, v1], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                store_chunk(slot, offset, w, vals[0]);
                store_chunk(slot, offset + w, w, vals[1]);
            }
            offset += 2 * w;
        }
        while offset < total {
            let take = (total - offset).min(w);
            let v0 = load_chunk(offset, take);
            let res = run::<S, P0, P1, P2, P3, 1>(simd, [v0], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                store_chunk(slot, offset, take, vals[0]);
            }
            offset += take;
        }
        out
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S) -> [Lanes<G>; 5]
    where
        S: X86V4C,
    {
        let w = S::U64_LANES;
        let total = 4 * G;
        let c_in52 = Field52::splat_limbs(simd, &scale_pow2_mod(*self.c_out, &[P0, P1, P2, P3], 8));
        let c_out = Field52::splat_limbs(simd, self.c_out);
        let mut out = [[[[0u64; 4]; 4]; G]; 5];

        let load_chunk = |start: usize, take: usize| -> Field52<S> {
            let mut buf = [[0u64; 4]; simd_field::MAX_LANES];
            for (i, slot) in buf[..take].iter_mut().enumerate() {
                let idx = start + i;
                *slot = self.u[idx / 4][idx % 4];
            }
            Field52::load_lanes(simd, &buf[..take]).mul::<P0, P1, P2, P3>(simd, c_in52)
        };

        let store_chunk = |slot: &mut Lanes<G>, start: usize, take: usize, val: Field52<S>| {
            let mut buf = [[0u64; 4]; simd_field::MAX_LANES];
            val.mul::<P0, P1, P2, P3>(simd, c_out)
                .canonical::<P0, P1, P2, P3>(simd)
                .store_lanes(simd, &mut buf[..take]);
            for (i, &val) in buf[..take].iter().enumerate() {
                let idx = start + i;
                slot[idx / 4][idx % 4] = val;
            }
        };

        #[inline(always)]
        fn run<
            S: X86V4C,
            const P0: u64,
            const P1: u64,
            const P2: u64,
            const P3: u64,
            const K: usize,
        >(
            simd: S,
            x: [Field52<S>; K],
            steps: &[(u32, u32)],
            final_squarings: u32,
        ) -> [[Field52<S>; K]; 5] {
            let sqr_n = |mut t: [Field52<S>; K], n: u32| {
                for _ in 0..n {
                    for v in t.iter_mut() {
                        *v = v.sqr::<P0, P1, P2, P3>(simd);
                    }
                }
                t
            };
            let mul_k = |mut a: [Field52<S>; K], b: [Field52<S>; K]| {
                for (a, b) in a.iter_mut().zip(b) {
                    *a = a.mul::<P0, P1, P2, P3>(simd, b);
                }
                a
            };
            let x2 = sqr_n(x, 1);
            let x3 = mul_k(x2, x);
            let x7 = mul_k(sqr_n(x3, 1), x);
            let x9 = mul_k(x7, x2);
            let x11 = mul_k(x9, x2);
            let x13 = mul_k(x11, x2);
            let mut acc = x;
            for &(n, e) in steps {
                let by = match e {
                    1 => x,
                    3 => x3,
                    7 => x7,
                    9 => x9,
                    11 => x11,
                    13 => x13,
                    _ => unreachable!("addition-chain step multiplies by an unsupported power"),
                };
                acc = mul_k(sqr_n(acc, n), by);
            }
            let v = sqr_n(acc, final_squarings);
            let uv = mul_k(x, v);
            let x3 = mul_k(uv, v);
            let x2 = sqr_n(x3, 8);
            let x1 = sqr_n(x2, 8);
            let x0 = sqr_n(x1, 8);
            [uv, x0, x1, x2, x3]
        }

        let mut offset = 0;
        while offset + 2 * w <= total {
            let v0 = load_chunk(offset, w);
            let v1 = load_chunk(offset + w, w);
            let res = run::<S, P0, P1, P2, P3, 2>(simd, [v0, v1], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                store_chunk(slot, offset, w, vals[0]);
                store_chunk(slot, offset + w, w, vals[1]);
            }
            offset += 2 * w;
        }
        while offset < total {
            let take = (total - offset).min(w);
            let v0 = load_chunk(offset, take);
            let res = run::<S, P0, P1, P2, P3, 1>(simd, [v0], self.steps, self.final_squarings);
            for (slot, vals) in out.iter_mut().zip(res) {
                store_chunk(slot, offset, take, vals[0]);
            }
            offset += take;
        }
        out
    }
}

/// The square-root exponentiation of `4G` field elements, returning canonical
/// Montgomery limbs `[uv, x0, x1, x2, x3]`.
#[allow(dead_code)]
#[inline]
pub(crate) fn sqrt_chain<
    const P0: u64,
    const P1: u64,
    const P2: u64,
    const P3: u64,
    const G: usize,
>(
    u: &Lanes<G>,
    c_in: &[u64; 4],
    c_out: &[u64; 4],
    steps: &[(u32, u32)],
    final_squarings: u32,
) -> [Lanes<G>; 5] {
    zakura_simd::dispatch(SqrtChainGroupsOp::<P0, P1, P2, P3, G> {
        u,
        c_in,
        c_out,
        steps,
        final_squarings,
    })
}

/// A Pasta field whose square-root exponentiation can run in [`sqrt_chain`].
#[allow(dead_code)]
pub(crate) trait Avx2Chain: SqrtTableHelpers {
    /// Canonical Montgomery limbs (`a * 2^256 mod p`).
    fn limbs(&self) -> [u64; 4];
    /// Builds an element from Montgomery limbs below `2p`.
    fn from_limbs_lazy(limbs: [u64; 4]) -> Self;
    /// [`sqrt_chain`] for this field's modulus and addition chain.
    fn sqrt_chain<const G: usize>(u: &Lanes<G>) -> [Lanes<G>; 5];
}

/// Converts a Pasta modulus to radix 2^29.
#[allow(dead_code)]
pub(super) const fn pasta_limbs29(p: &[u64; 4]) -> [u64; L29] {
    simd_field::pasta_limbs29(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fp, Fq};
    use ff::Field;
    use std::{vec, vec::Vec};
    use zakura_simd::check_dispatch;

    use super::super::simd_field::{
        BITS29, L29, PALLAS_MODULUS, VESTA_MODULUS, montgomery_r, scale_pow2_mod,
    };

    fn add(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let mut out = [0; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let t = a[i] as u128 + b[i] as u128 + carry;
            out[i] = t as u64;
            carry = t >> 64;
        }
        assert_eq!(carry, 0);
        out
    }

    fn sub(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
        let mut out = [0; 4];
        let mut borrow = 0i128;
        for i in 0..4 {
            let t = a[i] as i128 - b[i] as i128 - borrow;
            out[i] = t as u64;
            borrow = (t < 0) as i128;
        }
        assert_eq!(borrow, 0);
        out
    }

    fn lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
        (0..4)
            .rev()
            .find(|&i| a[i] != b[i])
            .is_some_and(|i| a[i] < b[i])
    }

    fn pow2(k: usize) -> [u64; 4] {
        let mut out = [0; 4];
        out[k / 64] = 1 << (k % 64);
        out
    }

    fn edge_values(p: &[u64; 4]) -> Vec<[u64; 4]> {
        let one = [1, 0, 0, 0];
        let two_p = add(p, p);
        let mut v = vec![
            [0; 4],
            one,
            sub(p, &one),
            *p,
            add(p, &one),
            sub(&two_p, &one),
            sub(&two_p, &[2, 0, 0, 0]),
        ];
        let low_ones = sub(&pow2(232), &one);
        for top in [0u64, 1, (1 << 22) - 1, 1 << 22, (1 << 23) - 1] {
            let x = add(&low_ones, &[0, 0, 0, top << 40]);
            if lt(&x, &two_p) {
                v.push(x);
            }
        }
        for k in (0..255).step_by(17) {
            if lt(&pow2(k), p) {
                v.push(sub(&two_p, &add(&pow2(k), &one)));
                v.push(sub(p, &pow2(k)));
            }
        }
        v
    }

    #[derive(Clone, Copy)]
    struct EdgeMul29<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
        [[u64; 4]; 4],
        [[u64; 4]; 4],
    );

    impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64> Operation<S>
        for EdgeMul29<P0, P1, P2, P3>
    {
        type Output = [[u64; 4]; 4];

        fn portable(self, simd: S) -> [[u64; 4]; 4] {
            let w = S::U64_LANES;
            let mut out = [[0u64; 4]; 4];
            let mut offset = 0;
            while offset < 4 {
                let take = (4 - offset).min(w);
                let a = Field29::load_lanes(simd, &self.0[offset..offset + take]);
                let b = Field29::load_lanes(simd, &self.1[offset..offset + take]);
                let p = a.mul::<P0, P1, P2, P3>(simd, b);
                // Verify output limbs are in bounds via canonicalization.
                p.canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut out[offset..offset + take]);
                offset += take;
            }
            out
        }
    }

    #[derive(Clone, Copy)]
    struct EdgeSqr29<const P0: u64, const P1: u64, const P2: u64, const P3: u64>([[u64; 4]; 4]);

    impl<S: Simd, const P0: u64, const P1: u64, const P2: u64, const P3: u64> Operation<S>
        for EdgeSqr29<P0, P1, P2, P3>
    {
        type Output = [[u64; 4]; 4];

        fn portable(self, simd: S) -> [[u64; 4]; 4] {
            let w = S::U64_LANES;
            let mut out = [[0u64; 4]; 4];
            let mut offset = 0;
            while offset < 4 {
                let take = (4 - offset).min(w);
                let a = Field29::load_lanes(simd, &self.0[offset..offset + take]);
                a.sqr::<P0, P1, P2, P3>(simd)
                    .canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut out[offset..offset + take]);
                offset += take;
            }
            out
        }
    }

    macro_rules! field_tests {
        ($name:ident, $field:ty, $p:expr) => {
            #[test]
            fn $name() {
                type F = $field;
                const P: [u64; 4] = $p;
                let int = |x: [u64; 4]| F::from_raw(x);
                let r_prime_inv = F::from(2)
                    .pow_vartime([L29 as u64 * BITS29 as u64])
                    .invert()
                    .unwrap();
                let r = montgomery_r(&P);

                let edges = edge_values(&P);
                for chunk_a in edges.chunks(4) {
                    let mut a = [[0u64; 4]; 4];
                    a[..chunk_a.len()].copy_from_slice(chunk_a);
                    let got_sqr =
                        check_dispatch(EdgeSqr29::<{ P[0] }, { P[1] }, { P[2] }, { P[3] }>(a));
                    for lane in 0..4 {
                        assert!(lt(&got_sqr[lane], &P));
                        let expected = int(a[lane]) * int(a[lane]) * r_prime_inv;
                        assert_eq!(int(got_sqr[lane]), expected, "sqr lane {lane}");
                    }
                    for chunk_b in edges.chunks(4) {
                        let mut b = [[0u64; 4]; 4];
                        b[..chunk_b.len()].copy_from_slice(chunk_b);
                        let got_mul =
                            check_dispatch(EdgeMul29::<{ P[0] }, { P[1] }, { P[2] }, { P[3] }>(
                                a, b,
                            ));
                        for lane in 0..4 {
                            assert!(lt(&got_mul[lane], &P));
                            let expected = int(a[lane]) * int(b[lane]) * r_prime_inv;
                            assert_eq!(int(got_mul[lane]), expected, "mul lane {lane}");
                        }
                    }
                }
                let _ = scale_pow2_mod(r, &P, 10);
            }
        };
    }

    field_tests!(fp_edge_values, Fp, PALLAS_MODULUS);
    field_tests!(fq_edge_values, Fq, VESTA_MODULUS);

    #[cfg(feature = "sqrt-table")]
    #[test]
    fn sqrt_chain_groups_match_scalar_across_all_backends() {
        use super::super::simd_field::{FP_SQRT_STEPS, FQ_SQRT_STEPS};
        use rand::SeedableRng;

        let mut rng = rand_xorshift::XorShiftRng::from_seed([0x21; 16]);
        let r_p = montgomery_r(&PALLAS_MODULUS);
        let c_in_p = scale_pow2_mod(r_p, &PALLAS_MODULUS, 10);
        let u_fp: Lanes<2> =
            core::array::from_fn(|_| core::array::from_fn(|_| Fp::random(&mut rng).0));
        let got = check_dispatch(SqrtChainGroupsOp::<
            { PALLAS_MODULUS[0] },
            { PALLAS_MODULUS[1] },
            { PALLAS_MODULUS[2] },
            { PALLAS_MODULUS[3] },
            2,
        > {
            u: &u_fp,
            c_in: &c_in_p,
            c_out: &r_p,
            steps: FP_SQRT_STEPS,
            final_squarings: 1,
        });
        for g in 0..2 {
            for l in 0..4 {
                let x = Fp(u_fp[g][l]);
                let v = x.pow_by_t_minus1_over2();
                let uv = x * v;
                let x3 = uv * v;
                assert_eq!(got[0][g][l], uv.0);
                assert_eq!(got[4][g][l], x3.0);
            }
        }

        let r_q = montgomery_r(&VESTA_MODULUS);
        let c_in_q = scale_pow2_mod(r_q, &VESTA_MODULUS, 10);
        let u_fq: Lanes<2> =
            core::array::from_fn(|_| core::array::from_fn(|_| Fq::random(&mut rng).0));
        let got = check_dispatch(SqrtChainGroupsOp::<
            { VESTA_MODULUS[0] },
            { VESTA_MODULUS[1] },
            { VESTA_MODULUS[2] },
            { VESTA_MODULUS[3] },
            2,
        > {
            u: &u_fq,
            c_in: &c_in_q,
            c_out: &r_q,
            steps: FQ_SQRT_STEPS,
            final_squarings: 4,
        });
        for g in 0..2 {
            for l in 0..4 {
                let x = Fq(u_fq[g][l]);
                let v = x.pow_by_t_minus1_over2();
                let uv = x * v;
                let x3 = uv * v;
                assert_eq!(got[0][g][l], uv.0);
                assert_eq!(got[4][g][l], x3.0);
            }
        }
    }
}
