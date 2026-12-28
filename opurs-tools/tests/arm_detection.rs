//! Detection of NEON on 32-bit ARM. The CPU that runs this test needs NEON.
#![cfg(all(feature = "simd", target_arch = "arm"))]

use opurs_tools::parity;

#[test]
fn both_sides_select_neon() {
    assert_eq!(parity::selected_arch_levels(), (3, 3));
}
