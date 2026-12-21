//! Floating-point LTP coefficient search.
//!
//! Upstream c: `silk/float/find_LTP_FLP.c`

use crate::silk::{
    float::{
        corr_matrix_flp::{silk_corr_matrix_flp, silk_corr_vector_flp},
        energy_flp::silk_energy_flp,
    },
    tuning_parameters::LTP_CORR_INV_MAX,
};

const LTP_ORDER: usize = crate::silk::define::LTP_ORDER;

///
/// LTP analysis
///
/// ```text
/// xx[ MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER ]  /* O    Weight for LTP quantization
/// x_x[ MAX_NB_SUBFR * LTP_ORDER ]              /* O    Weight for LTP quantization
/// r_ptr[]                                     /* I    LPC residual
/// lag[ MAX_NB_SUBFR ]                         /* I    LTP lags
/// subfr_length                                /* I    Subframe length
/// nb_subfr                                    /* I    number of subframes
/// ```
/// Upstream c: silk/float/find_LTP_FLP.c:silk_find_ltp_flp
pub fn silk_find_ltp_flp(
    xx: &mut [f32],
    x_x: &mut [f32],
    r: &[f32],
    mut r_ptr: usize,
    lag: &[i32],
    subfr_length: usize,
) {
    let nb_subfr = lag.len();
    let xx = &mut xx[..nb_subfr * LTP_ORDER * LTP_ORDER];
    let x_x = &mut x_x[..nb_subfr * LTP_ORDER];

    for ((xx_ptr, x_x_ptr), &lag) in xx
        .chunks_exact_mut(LTP_ORDER * LTP_ORDER)
        .zip(x_x.chunks_exact_mut(LTP_ORDER))
        .zip(lag)
    {
        let r_frame = &r[r_ptr..][..subfr_length];
        let lag_frame = &r[r_ptr - lag as usize - LTP_ORDER / 2..][..subfr_length + LTP_ORDER - 1];

        silk_corr_matrix_flp(lag_frame, subfr_length, xx_ptr, LTP_ORDER);
        silk_corr_vector_flp(lag_frame, r_frame, x_x_ptr);

        let xx = silk_energy_flp(&r[r_ptr..][..subfr_length + LTP_ORDER]) as f32;
        let temp = 1.0
            / xx.max(
                LTP_CORR_INV_MAX * 0.5 * (xx_ptr[0] + xx_ptr[LTP_ORDER * LTP_ORDER - 1]) + 1.0,
            );
        xx_ptr.iter_mut().for_each(|v| *v *= temp);
        x_x_ptr.iter_mut().for_each(|v| *v *= temp);

        r_ptr += subfr_length;
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{
        Const, Dim, DimAdd, DimDiff, DimMul, DimProd, DimSub, DimSum, Dyn, Matrix, RawStorage, U1,
        VectorView,
        constraint::{DimEq, ShapeConstraint},
    };

    use super::{LTP_ORDER, silk_find_ltp_flp};
    use crate::{
        silk::{
            float::{energy_flp::silk_energy_flp, inner_product_flp::silk_inner_product2_flp},
            tuning_parameters::LTP_CORR_INV_MAX,
        },
        util::nalgebra::{MatrixViewRMut, make_viewr_mut_generic},
    };

    type LtpOrder = Const<{ LTP_ORDER }>;

    pub fn old_inner_product2_flp<D1, D2, S1, S2>(
        lhs: &Matrix<f32, D1, U1, S1>,
        rhs: &Matrix<f32, D2, U1, S2>,
    ) -> f64
    where
        D1: Dim,
        D2: Dim,
        S1: RawStorage<f32, D1, U1>,
        S2: RawStorage<f32, D2, U1>,
        ShapeConstraint: DimEq<D1, D2>,
    {
        assert_eq!(lhs.shape(), rhs.shape());

        // All this is inspired from the "unrolled version" discussed in:
        // https://blog.theincredibleholk.org/blog/2012/12/10/optimizing-dot-product/
        //
        // And this comment from bluss:
        // https://users.rust-lang.org/t/how-to-zip-two-slices-efficiently/2048/12
        let mut res = 0.0;

        // We have to define them outside of the loop (and not inside at first assignment)
        // otherwise vectorization won't kick in for some reason.
        let mut acc0;
        let mut acc1;
        let mut acc2;
        let mut acc3;
        let mut acc4;
        let mut acc5;
        let mut acc6;
        let mut acc7;

        for j in 0..lhs.ncols() {
            let mut _i = 0;

            acc0 = 0.0;
            acc1 = 0.0;
            acc2 = 0.0;
            acc3 = 0.0;
            acc4 = 0.0;
            acc5 = 0.0;
            acc6 = 0.0;
            acc7 = 0.0;

            while lhs.nrows() - _i >= 8 {
                acc0 += lhs[(_i, j)] as f64 * rhs[(_i, j)] as f64;
                acc1 += lhs[(_i + 1, j)] as f64 * rhs[(_i + 1, j)] as f64;
                acc2 += lhs[(_i + 2, j)] as f64 * rhs[(_i + 2, j)] as f64;
                acc3 += lhs[(_i + 3, j)] as f64 * rhs[(_i + 3, j)] as f64;
                acc4 += lhs[(_i + 4, j)] as f64 * rhs[(_i + 4, j)] as f64;
                acc5 += lhs[(_i + 5, j)] as f64 * rhs[(_i + 5, j)] as f64;
                acc6 += lhs[(_i + 6, j)] as f64 * rhs[(_i + 6, j)] as f64;
                acc7 += lhs[(_i + 7, j)] as f64 * rhs[(_i + 7, j)] as f64;
                _i += 8;
            }

            res += acc0 + acc4;
            res += acc1 + acc5;
            res += acc2 + acc6;
            res += acc3 + acc7;

            for k in _i..lhs.nrows() {
                res += lhs[(k, j)] as f64 * rhs[(k, j)] as f64;
            }
        }

        res
    }
    pub fn old_corr_vector_flp<Len, OrderDim>(
        x: &VectorView<f32, DimDiff<DimSum<Len, OrderDim>, U1>>,
        t: &VectorView<f32, Len>,
        // accept a row vector because it's more convenient
        xt: &mut MatrixViewRMut<f32, U1, OrderDim>,
    ) where
        Len: Dim,
        OrderDim: Dim,
        Len: DimAdd<OrderDim>,
        <Len as DimAdd<OrderDim>>::Output: DimSub<U1>,
    {
        let (x_len, _) = x.shape_generic();
        let (len, _) = t.shape_generic();
        let (_, order_dim) = xt.shape_generic();
        assert_eq!(x_len.value(), len.add(order_dim).sub(U1).value());

        for lag in 0..order_dim.value() {
            let ptr1 = x.generic_view::<Len, U1>((order_dim.value() - 1 - lag, 0), (len, U1));
            xt[lag] = old_inner_product2_flp(&ptr1, t) as f32;
        }
    }
    pub fn old_corr_matrix_flp<Dx, Len, OrderDim>(
        x: &VectorView<f32, Dx>,
        len: Len,
        xx: &mut MatrixViewRMut<f32, OrderDim, OrderDim, OrderDim, U1>,
    ) where
        Dx: Dim,
        Len: Dim,
        OrderDim: Dim,
    {
        let (order_dim, _) = xx.shape_generic();
        assert_eq!(x.shape().0, len.value() + order_dim.value() - 1);

        let window_at = |lag: usize| x.generic_view((order_dim.value() - 1 - lag, 0), (len, U1));
        let hvalue_at = |lag: usize| x[order_dim.value() - 1 - lag];
        let tvalue_at = |lag: usize| x[order_dim.value() + len.value() - 1 - lag];

        let order = order_dim.value();

        // calculate the diagonal by using a sliding window
        for lag in 0..order {
            // use a sliding window
            let mut energy = old_inner_product2_flp(&window_at(0), &window_at(lag));
            xx[(lag, 0)] = energy as f32;
            xx[(0, lag)] = energy as f32;

            for j in 1..(order - lag) {
                energy +=
                    // yes, this is how it's done in the c impl: the sliding window diff is calculated as an f32
                    (hvalue_at(j) * hvalue_at(lag + j) - tvalue_at(j) * tvalue_at(lag + j)) as f64;
                xx[(lag + j, j)] = energy as f32;
                xx[(j, lag + j)] = energy as f32;
            }
        }
    }
    pub fn old_find_ltp_flp<NbSubfr>(
        xx: &mut MatrixViewRMut<f32, DimProd<NbSubfr, LtpOrder>, LtpOrder>,
        x_x: &mut MatrixViewRMut<f32, NbSubfr, LtpOrder>,
        r: &[f32],
        mut r_ptr: usize,
        lag: &VectorView<i32, NbSubfr>,
        subfr_length: usize,
    ) where
        NbSubfr: Dim,
        NbSubfr: DimMul<LtpOrder>,
    {
        let (nb_subfr_x_order, _) = xx.shape_generic();
        let (nb_subfr, _) = x_x.shape_generic();

        assert_eq!(nb_subfr_x_order.value(), nb_subfr.value() * LTP_ORDER);
        assert_eq!(lag.shape().0, nb_subfr.value());

        for k in 0..nb_subfr.value() {
            let r_frame = VectorView::<f32, Dyn>::from_slice(&r[r_ptr..], subfr_length);
            let lag_frame = VectorView::<f32, Dyn>::from_slice(
                &r[r_ptr - lag[k] as usize - LTP_ORDER / 2..],
                subfr_length + LTP_ORDER - 1,
            );

            let mut xx_ptr = xx.fixed_view_mut::<{ LTP_ORDER }, { LTP_ORDER }>(k * LTP_ORDER, 0);
            let mut x_x_ptr = x_x.fixed_view_mut::<1, { LTP_ORDER }>(k, 0);

            old_corr_matrix_flp(&lag_frame, Dyn(subfr_length), &mut xx_ptr);
            old_corr_vector_flp(&lag_frame, &r_frame, &mut x_x_ptr);

            let xx = silk_energy_flp(&r[r_ptr..][..subfr_length + LTP_ORDER]) as f32;
            let temp =
                1.0 / xx.max(LTP_CORR_INV_MAX * 0.5 * (xx_ptr[(0, 0)] + xx_ptr[(4, 4)]) + 1.0);
            xx_ptr *= temp;
            x_x_ptr *= temp;

            r_ptr += subfr_length;
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }

        fn unit(&mut self) -> f32 {
            self.next_u32() as f32 / u32::MAX as f32
        }
    }

    #[test]
    fn inner_product_matches_the_nalgebra_implementation_bit_for_bit() {
        let mut rng = Rng(0x5eed_1234_abcd_0002);
        for len in 0..=200usize {
            for _ in 0..50 {
                let scale = 10f32.powf(-3.0 + 13.0 * rng.unit());
                let a: Vec<f32> = (0..len).map(|_| scale * (2.0 * rng.unit() - 1.0)).collect();
                let b: Vec<f32> = (0..len).map(|_| scale * (2.0 * rng.unit() - 1.0)).collect();
                let old = old_inner_product2_flp(
                    &VectorView::<f32, Dyn>::from_slice(&a, len),
                    &VectorView::<f32, Dyn>::from_slice(&b, len),
                );
                assert_eq!(
                    silk_inner_product2_flp(&a, &b).to_bits(),
                    old.to_bits(),
                    "len {len}"
                );
            }
        }
    }

    #[test]
    fn slices_match_the_nalgebra_implementation_bit_for_bit() {
        let mut rng = Rng(0x5eed_1234_abcd_0001);
        for case in 0..20_000 {
            let fs_khz = [8usize, 12, 16][case % 3];
            let nb_subfr = [2usize, 4][(case / 3) % 2];
            let subfr_length = 5 * fs_khz;
            let r_ptr = 20 * fs_khz;
            let scale = 10f32.powf(-3.0 + 13.0 * rng.unit());
            let r: Vec<f32> = (0..r_ptr + nb_subfr * subfr_length + LTP_ORDER)
                .map(|_| scale * (2.0 * rng.unit() - 1.0))
                .collect();
            let lag: Vec<i32> = (0..nb_subfr)
                .map(|_| (2 * fs_khz) as i32 + (rng.next_u32() % (16 * fs_khz as u32 + 1)) as i32)
                .collect();

            let mut xx_new = [0.0f32; 100];
            let mut x_x_new = [0.0f32; 20];
            silk_find_ltp_flp(&mut xx_new, &mut x_x_new, &r, r_ptr, &lag, subfr_length);

            let mut xx_old = [0.0f32; 100];
            let mut x_x_old = [0.0f32; 20];
            {
                let mut xx_mat = make_viewr_mut_generic(
                    &mut xx_old,
                    Dyn(nb_subfr * LTP_ORDER),
                    Const::<{ LTP_ORDER }>,
                );
                let mut x_x_mat =
                    make_viewr_mut_generic(&mut x_x_old, Dyn(nb_subfr), Const::<{ LTP_ORDER }>);
                let lag_view = VectorView::<i32, Dyn>::from_slice(&lag, nb_subfr);
                old_find_ltp_flp(
                    &mut xx_mat,
                    &mut x_x_mat,
                    &r,
                    r_ptr,
                    &lag_view,
                    subfr_length,
                );
            }

            assert_eq!(
                xx_new.map(f32::to_bits),
                xx_old.map(f32::to_bits),
                "xx case {case}"
            );
            assert_eq!(
                x_x_new.map(f32::to_bits),
                x_x_old.map(f32::to_bits),
                "x_x case {case}"
            );
        }
    }
}
