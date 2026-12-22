mod test_common;

use rand_core::Rng;
use test_common::TestRng;

#[test]
fn from_iseed_matches_upstream_fast_rand() {
    let mut rng = TestRng::from_iseed(0xC001_C0DE);
    let values: Vec<u32> = (0..6).map(|_| rng.next_u32()).collect();
    assert_eq!(
        values,
        [
            4027103585, 3369969993, 3366916026, 2526540959, 4175425537, 429820287
        ]
    );
}
