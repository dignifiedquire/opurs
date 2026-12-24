mod test_common;

use std::array;

use opurs::internals::{
    PredictionCoefs, noise_shape_quantizer_short_prediction,
    noise_shape_quantizer_short_prediction_scalar, select_arch,
};
use test_common::TestRng;

fn assert_tier_matches_scalar(samples: &[i32; 20], coefs: &[i16; 16]) {
    for order in [10, 16] {
        let coefs = &coefs[..order];
        assert_eq!(
            noise_shape_quantizer_short_prediction(
                samples,
                &PredictionCoefs::new(coefs),
                order,
                select_arch()
            ),
            noise_shape_quantizer_short_prediction_scalar(samples, coefs, order),
            "order {order}, samples {samples:?}, coefs {coefs:?}"
        );
    }
}

#[test]
fn short_prediction_rounds_each_product_like_the_scalar_code() {
    let mut rng = TestRng::from_iseed(1);
    for _ in 0..10_000 {
        let samples = array::from_fn(|_| rng.next_i32());
        let coefs = array::from_fn(|_| rng.next_i32() as i16);
        assert_tier_matches_scalar(&samples, &coefs);
    }
}

#[test]
fn short_prediction_wraps_at_the_extremes_like_the_scalar_code() {
    for sample in [i32::MIN, -1, i32::MAX] {
        for coef in [i16::MIN, -1, i16::MAX] {
            assert_tier_matches_scalar(&[sample; 20], &[coef; 16]);
        }
    }
}
