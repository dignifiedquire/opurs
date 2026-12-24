#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use opurs::internals::a2nlsf;
use test_common::TestRng;

unsafe extern "C" {
    fn silk_A2NLSF(nlsf: *mut i16, a_q16: *mut i32, d: i32);
}

/// Checks that opurs and C compute the same NLSFs of `a_q16` and expand it equally.
///
/// Returns the NLSFs and the expanded filter.
fn compare(a_q16: &[i32]) -> (Vec<i16>, Vec<i32>) {
    let (mut rust, mut c) = (vec![0i16; a_q16.len()], vec![0i16; a_q16.len()]);
    let (mut rust_a, mut c_a) = (a_q16.to_vec(), a_q16.to_vec());
    a2nlsf(&mut rust, &mut rust_a);
    // SAFETY: both pointers come from live vectors of the `d` values that C reads and writes, and
    // `d` is 10 or 16, the orders C supports.
    unsafe { silk_A2NLSF(c.as_mut_ptr(), c_a.as_mut_ptr(), a_q16.len() as i32) };
    assert_eq!(rust, c, "NLSFs of {a_q16:?}");
    assert_eq!(rust_a, c_a, "expanded filter of {a_q16:?}");
    (rust, rust_a)
}

/// The roots of an unstable filter are found only after its bandwidth is expanded, and the first
/// one can lie at 0.
#[test]
fn nlsfs_of_unstable_filters_match_c() {
    let mut rng = TestRng::new(7);
    for order in [10, 16] {
        let (mut expanded, mut at_zero) = (0, 0);
        for i in 0..20_000 {
            let scale = [0.05, 0.2, 0.5, 1.0, 2.0][i % 5];
            let a_q16: Vec<i32> = (0..order)
                .map(|_| (rng.next_f32() * scale * 65536.0) as i32)
                .collect();
            let (nlsf, a_expanded) = compare(&a_q16);
            expanded += usize::from(a_expanded != a_q16);
            at_zero += usize::from(nlsf[0] == 0);
        }
        assert!(expanded > 1000, "{expanded} filters of order {order}");
        assert!(at_zero > 1000, "{at_zero} filters of order {order}");
    }
}
