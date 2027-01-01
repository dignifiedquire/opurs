#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::iter;

use opurs::internals::frame_analysis::{div32_varq, inverse32_varq, lpc_fit, nlsf_stabilize};
use rand_core::Rng;
use test_common::TestRng;

unsafe extern "C" {
    fn opurs_silk_div32_varq(a32: i32, b32: i32, qres: i32) -> i32;
    fn opurs_silk_inverse32_varq(b32: i32, qres: i32) -> i32;
    fn silk_LPC_fit(a_qout: *mut i16, a_qin: *mut i32, qout: i32, qin: i32, d: i32);
    fn silk_NLSF_stabilize(nlsf_q15: *mut i16, ndelta_min_q15: *const i16, l: i32);
}

/// Returns 1, the largest value and values around powers of two, with both signs, and random
/// values of every size.
fn divisors(rng: &mut TestRng) -> Vec<i32> {
    let powers = [8, 15, 16, 24, 29, 30].map(|shift| 1 << shift);
    let mut values = vec![1, 2, 3, i32::MAX - 1, i32::MAX];
    values.extend(
        powers
            .iter()
            .flat_map(|power| [power - 1, *power, power + 1]),
    );
    values.extend((0..200).map(|i| (rng.next_u32() >> (1 + i % 31)).max(1).cast_signed()));
    values.iter().flat_map(|&value| [value, -value]).collect()
}

#[test]
fn quotients_match_c_beyond_the_range_of_the_result() {
    let mut rng = TestRng::from_iseed(1);
    let divisors = divisors(&mut rng);
    let mut saturated = 0;
    for &b32 in &divisors {
        for a32 in iter::once(0).chain(divisors.iter().copied()) {
            for qres in [0, 1, 13, 14, 16, 19, 21] {
                // SAFETY: the function takes plain integers.
                let expected = unsafe { opurs_silk_div32_varq(a32, b32, qres) };
                assert_eq!(
                    div32_varq(a32, b32, qres),
                    expected,
                    "({a32} << {qres}) / {b32}"
                );
                let quotient = (i64::from(a32) << qres) / i64::from(b32);
                saturated += usize::from(i32::try_from(quotient).is_err());
            }
        }
        for qres in 1..=61 {
            // SAFETY: the function takes plain integers.
            let expected = unsafe { opurs_silk_inverse32_varq(b32, qres) };
            assert_eq!(inverse32_varq(b32, qres), expected, "(1 << {qres}) / {b32}");
        }
    }
    assert!(saturated > 1000, "{saturated} quotients out of range");
}

#[test]
fn coefficients_that_stay_too_large_are_clipped_like_c() {
    const QOUT: i32 = 12;
    const QIN: i32 = 17;
    let mut rng = TestRng::from_iseed(2);
    let mut clipped = 0;
    for case in 0..20_000 {
        let order = [10, 16][case % 2];
        let shift = [1, 2, 4, 7, 10, 14][case / 2 % 6];
        let input: Vec<i32> = (0..order)
            .map(|_| match rng.next_u32() % 5 {
                0 => i32::MAX,
                1 => -i32::MAX,
                _ => rng.next_u32().cast_signed() >> shift,
            })
            .collect();
        let (mut rust_input, mut c_input) = (input.clone(), input.clone());
        let (mut rust, mut c) = (vec![0; order], vec![0; order]);
        lpc_fit(&mut rust, &mut rust_input, QOUT, QIN);
        // SAFETY: both pointers come from live vectors of the `order` values that C reads and
        // writes.
        unsafe {
            silk_LPC_fit(
                c.as_mut_ptr(),
                c_input.as_mut_ptr(),
                QOUT,
                QIN,
                order as i32,
            );
        }
        assert_eq!((&rust, &rust_input), (&c, &c_input), "{input:?}");
        // Only the clipping after ten rounds makes the input equal to the output.
        let is_equal = |(&out, &wide): (&i16, &i32)| wide == i32::from(out) << (QIN - QOUT);
        clipped += usize::from(rust.iter().zip(&rust_input).all(is_equal));
    }
    assert!(clipped > 1000, "{clipped} filters clipped");
}

#[test]
fn nlsfs_without_room_for_all_distances_are_stabilized_like_c() {
    let mut rng = TestRng::from_iseed(3);
    let mut impossible = 0;
    for case in 0..20_000 {
        let order = [10, 16][case % 2];
        // With the larger distances, the search fails, and the fallback takes over.
        let largest_distance = [300, 4000][case / 2 % 2];
        let distances: Vec<i16> = (0..=order)
            .map(|_| 1 + (rng.next_u32() % largest_distance) as i16)
            .collect();
        let sum: i32 = distances.iter().copied().map(i32::from).sum();
        impossible += usize::from(sum > 1 << 15);
        let range = [40, 2048, 32768][case / 4 % 3];
        let mut input: Vec<i16> = (0..order)
            .map(|_| (rng.next_u32() % range) as i16)
            .collect();
        if case / 12 % 2 == 0 {
            input.sort_unstable();
        }
        let (mut rust, mut c) = (input.clone(), input.clone());
        nlsf_stabilize(&mut rust, &distances);
        // SAFETY: `c` holds the `order` values that C reads and writes, and `distances` holds one
        // more.
        unsafe { silk_NLSF_stabilize(c.as_mut_ptr(), distances.as_ptr(), order) };
        assert_eq!(rust, c, "{input:?} with {distances:?}");
    }
    assert!(impossible > 1000, "{impossible} sets of distances");
}
