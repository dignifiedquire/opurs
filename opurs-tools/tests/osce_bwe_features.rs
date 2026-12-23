#![cfg(feature = "dnn")]

use opurs::internals::{
    OSCE_BWE_FEATURE_DIM, OSCE_BWE_MAX_INSTAFREQ_BIN, OsceBweState, osce_bwe_calculate_features,
    osce_bwe_reset,
};

const SAMPLES: usize = 320;
const SPEC_LEN: usize = 2 * OSCE_BWE_MAX_INSTAFREQ_BIN + 2;

fn rust_features(xq: &[i16]) -> (Vec<f32>, Vec<f32>) {
    let mut bwe = OsceBweState::default();
    osce_bwe_reset(&mut bwe);
    let mut features = vec![0.0f32; 2 * OSCE_BWE_FEATURE_DIM];
    osce_bwe_calculate_features(&mut bwe.features, &mut features, xq, xq.len());
    (features, bwe.features.last_spec.to_vec())
}

#[allow(unsafe_code, reason = "calls the C reference library")]
fn c_features(xq: &[i16]) -> (Vec<f32>, Vec<f32>) {
    let mut features = vec![0.0f32; 2 * OSCE_BWE_FEATURE_DIM];
    let mut last_spec = vec![0.0f32; SPEC_LEN];
    // SAFETY: `features` holds the 2 * OSCE_BWE_FEATURE_DIM floats and `last_spec` the
    // 2 * OSCE_BWE_MAX_INSTAFREQ_BIN + 2 floats the helper writes, and `xq` holds the
    // `xq.len()` samples it reads.
    unsafe {
        libopus_sys::osce_test_bwe_features(
            features.as_mut_ptr(),
            last_spec.as_mut_ptr(),
            xq.as_ptr(),
            i32::try_from(xq.len()).expect("fits i32"),
        );
    }
    (features, last_spec)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn bwe_features_of_near_silence_match_c() {
    let impulses = (0..SAMPLES).flat_map(|p| [1i16, -1, 3].map(|a| vec![(p, a)]));
    let cancelling_pairs = [(1, 9), (2, 316), (4, 65), (9, 92)].map(|(p, q)| vec![(p, 1), (q, -1)]);
    for samples in impulses.chain(cancelling_pairs) {
        let mut xq = [0i16; SAMPLES];
        for &(position, value) in &samples {
            xq[position] = value;
        }
        let (rust_features, rust_spec) = rust_features(&xq);
        let (c_features, c_spec) = c_features(&xq);
        assert_eq!(
            bits(&rust_features),
            bits(&c_features),
            "features, {samples:?}"
        );
        assert_eq!(bits(&rust_spec), bits(&c_spec), "last_spec, {samples:?}");
    }
}
