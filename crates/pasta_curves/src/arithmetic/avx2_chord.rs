//! Multi-lane SIMD affine chord additions for fixed-base sums.
//!
//! Runs eight additions per chunk via [`super::simd_field`] (`zakura_simd`),
//! using portable radix-2^29 arithmetic (`Field29`) across NEON, AVX2, and
//! Scalar, and 5x52-bit AVX-512IFMA (`Field52`) on `X86V4C` with zero `unsafe`.

use alloc::vec::Vec;

use zakura_simd::{Operation, Simd, X86V4C};

use super::simd_field::{
    BITS29, Field29, Field52, L29, MASK29, MAX_LANES, kp29, kp52, montgomery_r, pasta_limbs29,
    pasta_limbs52, scale_pow2_mod,
};

/// Lanes per chunk (divisible by every `S::U64_LANES` in `{1, 2, 4, 8}`).
pub(crate) const LANES: usize = 8;

/// A canonical field element (Montgomery form, below `p`) in radix 2^29.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Limbs29(pub(crate) [u32; L29]);

/// An affine point with [`Limbs29`] coordinates.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Point29 {
    pub(crate) x: Limbs29,
    pub(crate) y: Limbs29,
}

impl Limbs29 {
    /// Converts canonical Montgomery limbs.
    #[inline]
    pub(crate) fn from_limbs(x: &[u64; 4]) -> Self {
        let mut out = [0u32; L29];
        for (i, limb) in out.iter_mut().enumerate() {
            let bit = i * BITS29 as usize;
            let (w, s) = (bit / 64, bit % 64);
            let mut v = x[w] >> s;
            if s + BITS29 as usize > 64 && w + 1 < 4 {
                v |= x[w + 1] << (64 - s);
            }
            *limb = (v & MASK29) as u32;
        }
        Limbs29(out)
    }

    /// The canonical Montgomery limbs.
    #[inline]
    pub(crate) fn to_limbs(self) -> [u64; 4] {
        let mut out = [0u64; 4];
        for (i, &limb) in self.0.iter().enumerate() {
            let bit = i * BITS29 as usize;
            let (w, s) = (bit / 64, bit % 64);
            let x = u64::from(limb);
            out[w] |= x << s;
            if s + BITS29 as usize > 64 && w + 1 < 4 {
                out[w + 1] |= x >> (64 - s);
            }
        }
        out
    }

    /// `p - self` for nonzero `self`, and zero for zero.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn neg(&self, p: &[u64; L29]) -> Self {
        if self.0.iter().all(|&l| l == 0) {
            return *self;
        }
        let mut out = [0u32; L29];
        let mut borrow = 0i64;
        for i in 0..L29 {
            let t = p[i] as i64 - i64::from(self.0[i]) + borrow;
            out[i] = (t & MASK29 as i64) as u32;
            borrow = t >> BITS29;
        }
        Limbs29(out)
    }
}

/// `p` in radix 2^29.
#[allow(dead_code)]
pub(crate) const fn modulus29(p: &[u64; 4]) -> [u64; L29] {
    pasta_limbs29(p)
}

/// Per-chunk buffers of [`chord_level`], reused across the levels of one
/// reduction.
#[derive(Default)]
pub struct ChordScratch {
    scaled: Vec<[[u64; 4]; LANES]>,
    denominators: Vec<[[u64; 4]; LANES]>,
}

impl core::fmt::Debug for ChordScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ChordScratch")
            .field("chunks", &self.scaled.capacity())
            .finish()
    }
}

/// A Pasta base field whose batched chord additions run via [`chord_level`].
#[allow(dead_code)]
pub(crate) trait Avx2ChordField: ff::Field {
    /// Canonical Montgomery limbs.
    fn chord_limbs(&self) -> [u64; 4];
    /// The element with canonical Montgomery limbs `limbs`.
    fn from_chord_limbs(limbs: [u64; 4]) -> Self;
    /// [`chord_level`] for this field.
    fn chord_level(
        n: usize,
        pair: impl Fn(usize) -> (usize, usize, usize),
        points: &[Point29],
        next: &mut [Point29],
        scratch: &mut ChordScratch,
    ) -> Option<()>;
    /// The modulus in radix 2^29.
    fn modulus29() -> [u64; L29];
}

/// Reduces `x < 2^260` modulo `p`.
#[inline]
fn reduce_wide(x: &[u64; 5], p: &[u64; 4]) -> [u64; 4] {
    let q = (x[4] << 2) | (x[3] >> 62);
    let mut out = [0u64; 4];
    let mut borrow = 0i128;
    let qp = [
        u128::from(q) * u128::from(p[0]),
        u128::from(q) * u128::from(p[1]),
        u128::from(q) * u128::from(p[2]),
        u128::from(q) * u128::from(p[3]),
    ];
    let mut carry = 0u128;
    let mut qpw = [0u64; 5];
    for i in 0..4 {
        let t = qp[i] + carry;
        qpw[i] = t as u64;
        carry = t >> 64;
    }
    qpw[4] = carry as u64;
    let mut word4 = 0i128;
    for i in 0..5 {
        let t = i128::from(x[i]) - i128::from(qpw[i]) + borrow;
        if i < 4 {
            out[i] = t as u64;
        } else {
            word4 = t;
        }
        borrow = t >> 64;
    }
    if word4 < 0 {
        let mut carry = 0u128;
        for i in 0..4 {
            let t = u128::from(out[i]) + u128::from(p[i]) + carry;
            out[i] = t as u64;
            carry = t >> 64;
        }
    }
    out
}

/// Replaces eight Montgomery values (below 2^256) with `32` times their
/// inverses, sharing one inversion; `None` if any is zero.
#[allow(dead_code)]
pub(crate) fn invert_lanes<F: Avx2ChordField>(
    lanes: &mut [[u64; 4]; LANES],
    modulus: &[u64; 4],
) -> Option<()> {
    let values: [F; LANES] = core::array::from_fn(|i| {
        F::from_chord_limbs(reduce_wide(
            &[lanes[i][0], lanes[i][1], lanes[i][2], lanes[i][3], 0],
            modulus,
        ))
    });
    let mut prefix = [F::ONE; LANES];
    let mut acc = F::ONE;
    for (prefix, value) in prefix.iter_mut().zip(&values) {
        *prefix = acc;
        acc *= value;
    }
    let mut inverse = Option::<F>::from(acc.invert())?;
    let scale = F::ONE.double().double().double().double().double();
    for i in (0..LANES).rev() {
        lanes[i] = (inverse * prefix[i] * scale).chord_limbs();
        inverse *= values[i];
    }
    Some(())
}

struct ChordLevelOp<'a, const P0: u64, const P1: u64, const P2: u64, const P3: u64, Pair, Inv> {
    n: usize,
    pair: Pair,
    points: &'a [Point29],
    next: &'a mut [Point29],
    scratch: &'a mut ChordScratch,
    one: [u64; 4],
    thirty_two: [u64; 4],
    invert: Inv,
}

impl<
    S: Simd,
    const P0: u64,
    const P1: u64,
    const P2: u64,
    const P3: u64,
    Pair: Fn(usize) -> (usize, usize, usize),
    Inv: FnOnce(&mut [[u64; 4]; LANES]) -> Option<()>,
> Operation<S> for ChordLevelOp<'_, P0, P1, P2, P3, Pair, Inv>
{
    type Output = Option<()>;

    #[inline(always)]
    fn portable(self, simd: S) -> Option<()> {
        let w = S::U64_LANES;
        let groups = LANES / w;
        let p = const { pasta_limbs29(&[P0, P1, P2, P3]) };
        let k2 = const { kp29(&pasta_limbs29(&[P0, P1, P2, P3]), 2) };
        let k3 = const { kp29(&pasta_limbs29(&[P0, P1, P2, P3]), 3) };
        let k5 = const { kp29(&pasta_limbs29(&[P0, P1, P2, P3]), 5) };
        let chunks = self.n.div_ceil(LANES);
        let pad_x = self.one;
        let zero = [0u64; 4];

        let mut lane_products = [Field29::splat_limbs(simd, &self.thirty_two); MAX_LANES];
        let ChordScratch {
            scaled,
            denominators,
        } = self.scratch;
        scaled.clear();
        denominators.clear();
        scaled.reserve(chunks);
        denominators.reserve(chunks);

        for chunk in 0..chunks {
            let base = chunk * LANES;
            let mut s_chunk = [[0u64; 4]; LANES];
            let mut d_chunk = [[0u64; 4]; LANES];
            for g in 0..groups {
                let first = base + g * w;
                let mut lxs = [pad_x; MAX_LANES];
                let mut lys = [zero; MAX_LANES];
                let mut rxs = [zero; MAX_LANES];
                let mut rys = [zero; MAX_LANES];
                for l in 0..w {
                    let i = first + l;
                    if i < self.n {
                        let (left, right, _) = (self.pair)(i);
                        lxs[l] = self.points[left].x.to_limbs();
                        lys[l] = self.points[left].y.to_limbs();
                        rxs[l] = self.points[right].x.to_limbs();
                        rys[l] = self.points[right].y.to_limbs();
                    }
                }
                let lx = Field29::load_lanes(simd, &lxs[..w]);
                let ly = Field29::load_lanes(simd, &lys[..w]);
                let rx = Field29::load_lanes(simd, &rxs[..w]);
                let ry = Field29::load_lanes(simd, &rys[..w]);
                let num32 = ry.sub(simd, ly, &k2).shl5(simd);
                let den = rx.sub(simd, lx, &k2);
                let den32 = den.shl5(simd);
                let s = num32
                    .mul::<P0, P1, P2, P3>(simd, lane_products[g])
                    .canonical::<P0, P1, P2, P3>(simd);
                lane_products[g] = lane_products[g].mul::<P0, P1, P2, P3>(simd, den32);
                s.store_lanes(simd, &mut s_chunk[g * w..(g + 1) * w]);
                den.canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut d_chunk[g * w..(g + 1) * w]);
            }
            scaled.push(s_chunk);
            denominators.push(d_chunk);
        }

        let mut inverses = [[0u64; 4]; LANES];
        for g in 0..groups {
            lane_products[g]
                .canonical::<P0, P1, P2, P3>(simd)
                .store_lanes(simd, &mut inverses[g * w..(g + 1) * w]);
        }
        (self.invert)(&mut inverses)?;

        let mut j = [Field29::splat(simd, [0; L29]); MAX_LANES];
        for g in 0..groups {
            j[g] = Field29::load_lanes(simd, &inverses[g * w..(g + 1) * w]);
        }

        for chunk in (0..chunks).rev() {
            let base = chunk * LANES;
            for g in 0..groups {
                let first = base + g * w;
                let s = Field29::load_lanes(simd, &scaled[chunk][g * w..(g + 1) * w]);
                let d32 =
                    Field29::load_lanes(simd, &denominators[chunk][g * w..(g + 1) * w]).shl5(simd);
                let slope = s.mul::<P0, P1, P2, P3>(simd, j[g]);
                j[g] = j[g].mul::<P0, P1, P2, P3>(simd, d32);
                let slope32 = slope.shl5(simd);

                let mut lxs = [pad_x; MAX_LANES];
                let mut lys = [zero; MAX_LANES];
                let mut rxs = [zero; MAX_LANES];
                for l in 0..w {
                    let i = first + l;
                    if i < self.n {
                        let (left, right, _) = (self.pair)(i);
                        lxs[l] = self.points[left].x.to_limbs();
                        lys[l] = self.points[left].y.to_limbs();
                        rxs[l] = self.points[right].x.to_limbs();
                    }
                }
                let lx = Field29::load_lanes(simd, &lxs[..w]);
                let ly = Field29::load_lanes(simd, &lys[..w]);
                let rx = Field29::load_lanes(simd, &rxs[..w]);
                let x_sum = lx.add(simd, rx);
                let x3 = slope
                    .mul::<P0, P1, P2, P3>(simd, slope32)
                    .sub(simd, x_sum, &k3);
                let y3 = slope32
                    .mul::<P0, P1, P2, P3>(simd, lx.sub(simd, x3, &k5))
                    .sub(simd, ly, &k2);
                let mut xs = [[0u64; 4]; MAX_LANES];
                let mut ys = [[0u64; 4]; MAX_LANES];
                x3.canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut xs[..w]);
                y3.canonical::<P0, P1, P2, P3>(simd)
                    .store_lanes(simd, &mut ys[..w]);
                for l in 0..w {
                    let i = first + l;
                    if i < self.n {
                        self.next[(self.pair)(i).2] = Point29 {
                            x: Limbs29::from_limbs(&xs[l]),
                            y: Limbs29::from_limbs(&ys[l]),
                        };
                    }
                }
            }
        }
        let _ = p;
        Some(())
    }

    #[inline(always)]
    fn x86_v4c(self, simd: S) -> Option<()>
    where
        S: X86V4C,
    {
        // `X86V4C` has `U64_LANES == 8 == LANES`: one single 8-lane vector per chunk!
        let p = const { pasta_limbs52(&[P0, P1, P2, P3]) };
        let k2 = const { kp52(&pasta_limbs52(&[P0, P1, P2, P3]), 2) };
        let k3 = const { kp52(&pasta_limbs52(&[P0, P1, P2, P3]), 3) };
        let k5 = const { kp52(&pasta_limbs52(&[P0, P1, P2, P3]), 5) };
        let sixteen =
            const { scale_pow2_mod(montgomery_r(&[P0, P1, P2, P3]), &[P0, P1, P2, P3], 4) };
        let chunks = self.n.div_ceil(LANES);
        let pad_x = self.one;
        let zero = [0u64; 4];

        let mut lane_product = Field52::splat_limbs(simd, &sixteen);
        let ChordScratch {
            scaled,
            denominators,
        } = self.scratch;
        scaled.clear();
        denominators.clear();
        scaled.reserve(chunks);
        denominators.reserve(chunks);

        for chunk in 0..chunks {
            let base = chunk * LANES;
            let mut lxs = [pad_x; LANES];
            let mut lys = [zero; LANES];
            let mut rxs = [zero; LANES];
            let mut rys = [zero; LANES];
            for l in 0..LANES {
                let i = base + l;
                if i < self.n {
                    let (left, right, _) = (self.pair)(i);
                    lxs[l] = self.points[left].x.to_limbs();
                    lys[l] = self.points[left].y.to_limbs();
                    rxs[l] = self.points[right].x.to_limbs();
                    rys[l] = self.points[right].y.to_limbs();
                }
            }
            let lx = Field52::load_lanes(simd, &lxs);
            let ly = Field52::load_lanes(simd, &lys);
            let rx = Field52::load_lanes(simd, &rxs);
            let ry = Field52::load_lanes(simd, &rys);
            let num16 = ry.sub(simd, ly, &k2).shl4(simd);
            let den = rx.sub(simd, lx, &k2);
            let den16 = den.shl4(simd);
            let s = num16
                .mul::<P0, P1, P2, P3>(simd, lane_product)
                .canonical::<P0, P1, P2, P3>(simd);
            lane_product = lane_product.mul::<P0, P1, P2, P3>(simd, den16);
            let mut s_chunk = [[0u64; 4]; LANES];
            let mut d_chunk = [[0u64; 4]; LANES];
            s.store_lanes(simd, &mut s_chunk);
            den.canonical::<P0, P1, P2, P3>(simd)
                .store_lanes(simd, &mut d_chunk);
            scaled.push(s_chunk);
            denominators.push(d_chunk);
        }

        // Double from scale 16 to scale 32 so `invert` (which multiplies by 32)
        // produces scale 1 inverses.
        let mut inverses = [[0u64; 4]; LANES];
        lane_product
            .add(simd, lane_product)
            .canonical::<P0, P1, P2, P3>(simd)
            .store_lanes(simd, &mut inverses);
        (self.invert)(&mut inverses)?;
        let mut j = Field52::load_lanes(simd, &inverses);

        for chunk in (0..chunks).rev() {
            let base = chunk * LANES;
            let s = Field52::load_lanes(simd, &scaled[chunk]);
            let d16 = Field52::load_lanes(simd, &denominators[chunk]).shl4(simd);
            let slope = s.mul::<P0, P1, P2, P3>(simd, j);
            j = j.mul::<P0, P1, P2, P3>(simd, d16);
            let slope16 = slope.shl4(simd);

            let mut lxs = [pad_x; LANES];
            let mut lys = [zero; LANES];
            let mut rxs = [zero; LANES];
            for l in 0..LANES {
                let i = base + l;
                if i < self.n {
                    let (left, right, _) = (self.pair)(i);
                    lxs[l] = self.points[left].x.to_limbs();
                    lys[l] = self.points[left].y.to_limbs();
                    rxs[l] = self.points[right].x.to_limbs();
                }
            }
            let lx = Field52::load_lanes(simd, &lxs);
            let ly = Field52::load_lanes(simd, &lys);
            let rx = Field52::load_lanes(simd, &rxs);
            let x_sum = lx.add(simd, rx);
            let x3 = slope
                .mul::<P0, P1, P2, P3>(simd, slope16)
                .sub(simd, x_sum, &k3);
            let y3 = slope16
                .mul::<P0, P1, P2, P3>(simd, lx.sub(simd, x3, &k5))
                .sub(simd, ly, &k2);
            let mut xs = [[0u64; 4]; LANES];
            let mut ys = [[0u64; 4]; LANES];
            x3.canonical::<P0, P1, P2, P3>(simd)
                .store_lanes(simd, &mut xs);
            y3.canonical::<P0, P1, P2, P3>(simd)
                .store_lanes(simd, &mut ys);
            for l in 0..LANES {
                let i = base + l;
                if i < self.n {
                    self.next[(self.pair)(i).2] = Point29 {
                        x: Limbs29::from_limbs(&xs[l]),
                        y: Limbs29::from_limbs(&ys[l]),
                    };
                }
            }
        }
        let _ = p;
        Some(())
    }
}

/// One level of chord additions over radix-2^29 points: for each `i < n`,
/// `pair(i) = (left, right, output)` and `next[output] = points[left] +
/// points[right]`. The x-coordinates of each pair must differ; otherwise
/// returns `None` without writing `next`.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn chord_level<const P0: u64, const P1: u64, const P2: u64, const P3: u64>(
    n: usize,
    pair: impl Fn(usize) -> (usize, usize, usize),
    points: &[Point29],
    next: &mut [Point29],
    scratch: &mut ChordScratch,
    one: &Limbs29,
    thirty_two: &Limbs29,
    invert: impl FnOnce(&mut [[u64; 4]; LANES]) -> Option<()>,
) -> Option<()> {
    zakura_simd::dispatch(ChordLevelOp::<P0, P1, P2, P3, _, _> {
        n,
        pair,
        points,
        next,
        scratch,
        one: one.to_limbs(),
        thirty_two: thirty_two.to_limbs(),
        invert,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fp, Fq};
    use ff::Field;
    use rand::SeedableRng;
    use zakura_simd::{check_consistent, check_dispatch};

    use super::super::simd_field::{PALLAS_MODULUS, VESTA_MODULUS};

    fn invert_fp(lanes: &mut [[u64; 4]; LANES]) -> Option<()> {
        let values: [Fp; LANES] = core::array::from_fn(|i| {
            Fp(reduce_wide(
                &[lanes[i][0], lanes[i][1], lanes[i][2], lanes[i][3], 0],
                &PALLAS_MODULUS,
            ))
        });
        let mut prefix = [Fp::ONE; LANES];
        let mut acc = Fp::ONE;
        for (prefix, value) in prefix.iter_mut().zip(&values) {
            *prefix = acc;
            acc *= value;
        }
        let mut inv = Option::<Fp>::from(acc.invert())?;
        let scale = Fp::from(32);
        for i in (0..LANES).rev() {
            lanes[i] = (inv * prefix[i] * scale).0;
            inv *= values[i];
        }
        Some(())
    }

    fn invert_fq(lanes: &mut [[u64; 4]; LANES]) -> Option<()> {
        let values: [Fq; LANES] = core::array::from_fn(|i| {
            Fq(reduce_wide(
                &[lanes[i][0], lanes[i][1], lanes[i][2], lanes[i][3], 0],
                &VESTA_MODULUS,
            ))
        });
        let mut prefix = [Fq::ONE; LANES];
        let mut acc = Fq::ONE;
        for (prefix, value) in prefix.iter_mut().zip(&values) {
            *prefix = acc;
            acc *= value;
        }
        let mut inv = Option::<Fq>::from(acc.invert())?;
        let scale = Fq::from(32);
        for i in (0..LANES).rev() {
            lanes[i] = (inv * prefix[i] * scale).0;
            inv *= values[i];
        }
        Some(())
    }

    macro_rules! chord_backend_tests {
        ($name:ident, $field:ty, $mod:expr, $invert:ident) => {
            #[test]
            fn $name() {
                const P: [u64; 4] = $mod;
                let mut rng = rand_xorshift::XorShiftRng::from_seed([0x41; 16]);
                let one = <$field>::ONE.0;
                let thirty_two = <$field>::from(32).0;
                for n in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33] {
                    let mut flat = Vec::with_capacity(2 * n);
                    let mut expected = Vec::with_capacity(n);
                    for i in 0..n {
                        let lx = if i == 0 {
                            <$field>::ZERO
                        } else {
                            <$field>::random(&mut rng)
                        };
                        let mut rx = if i == 1 {
                            -<$field>::ONE
                        } else {
                            <$field>::random(&mut rng)
                        };
                        if lx == rx {
                            rx += <$field>::ONE;
                        }
                        let ly = <$field>::random(&mut rng);
                        let ry = <$field>::random(&mut rng);
                        let slope = (ry - ly) * (rx - lx).invert().unwrap();
                        let x = slope.square() - lx - rx;
                        let y = slope * (lx - x) - ly;
                        expected.push(Point29 {
                            x: Limbs29::from_limbs(&x.0),
                            y: Limbs29::from_limbs(&y.0),
                        });
                        flat.push(Point29 {
                            x: Limbs29::from_limbs(&lx.0),
                            y: Limbs29::from_limbs(&ly.0),
                        });
                        flat.push(Point29 {
                            x: Limbs29::from_limbs(&rx.0),
                            y: Limbs29::from_limbs(&ry.0),
                        });
                    }

                    #[derive(Clone, Copy)]
                    struct Run<'a>(&'a [Point29], usize, [u64; 4], [u64; 4]);
                    impl<S: Simd> Operation<S> for Run<'_> {
                        type Output = Option<Vec<Point29>>;
                        fn portable(self, simd: S) -> Option<Vec<Point29>> {
                            let mut next = alloc::vec![Point29::default(); self.1];
                            let mut scratch = ChordScratch::default();
                            let ok = simd.execute(ChordLevelOp::<
                                { P[0] },
                                { P[1] },
                                { P[2] },
                                { P[3] },
                                _,
                                _,
                            > {
                                n: self.1,
                                pair: |i| (2 * i, 2 * i + 1, i),
                                points: self.0,
                                next: &mut next,
                                scratch: &mut scratch,
                                one: self.2,
                                thirty_two: self.3,
                                invert: $invert,
                            });
                            ok.map(|()| next)
                        }
                    }

                    let op = Run(&flat, n, one, thirty_two);
                    check_consistent(|| op);
                    let got = check_dispatch(op);
                    assert_eq!(got, Some(expected), "n={n}");

                    if n > 0 {
                        let mut bad = flat.clone();
                        bad[2 * (n - 1) + 1].x = bad[2 * (n - 1)].x;
                        let got_bad = check_dispatch(Run(&bad, n, one, thirty_two));
                        assert_eq!(got_bad, None, "exceptional pair must fail for n={n}");
                    }
                }
            }
        };
    }

    chord_backend_tests!(
        fp_chord_matches_scalar_across_all_backends,
        Fp,
        PALLAS_MODULUS,
        invert_fp
    );
    chord_backend_tests!(
        fq_chord_matches_scalar_across_all_backends,
        Fq,
        VESTA_MODULUS,
        invert_fq
    );
}
