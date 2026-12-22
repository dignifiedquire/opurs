#![cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]

mod test_common;

use libopus_sys::op_pvq_search_sse2;
use opurs::internals::{op_pvq_search, opus_select_arch};
use rand_core::Rng;
use test_common::TestRng;

#[test]
#[allow(unsafe_code, reason = "calls the C reference library")]
fn pvq_sse2_matches_c() {
    let mut rng = TestRng::from_iseed(0xdead_beef);

    for n in 4..=64 {
        for _ in 0..250 {
            let k = 1 + (rng.next_u32() % 30) as i32;
            let mut x_c = vec![0.0f32; n];
            for v in &mut x_c {
                *v = rng.next_f32();
            }
            let mut x_r = x_c.clone();
            let mut iy_c = vec![0i32; n + 4];
            let mut iy_r = vec![0i32; n + 4];

            let yy_c =
                // SAFETY: the x86 targets the C reference is built for include SSE2. C reads `n`
                // values of `x_c`, and it rounds the `n` entries of `iy_c` it writes up to a
                // multiple of 4, which the 4 spare entries cover.
                unsafe { op_pvq_search_sse2(x_c.as_mut_ptr(), iy_c.as_mut_ptr(), k, n as i32, 2) };
            let yy_r = op_pvq_search(
                &mut x_r,
                &mut iy_r,
                k,
                n as i32,
                opus_select_arch().capped(2),
            );

            if yy_c.to_bits() != yy_r.to_bits() || iy_c[..n] != iy_r[..n] {
                panic!(
                    "mismatch n={n} k={k} yy_c={:#010x} yy_r={:#010x} first_iy_diff={:?}",
                    yy_c.to_bits(),
                    yy_r.to_bits(),
                    iy_c[..n]
                        .iter()
                        .zip(iy_r[..n].iter())
                        .position(|(a, b)| a != b)
                );
            }
        }
    }
}
