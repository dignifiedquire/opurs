//! Selection of the NEON tier on 32-bit ARM.
#![cfg(target_arch = "arm")]

use opurs_tools::parity;

#[test]
fn both_sides_select_neon() {
    assert_eq!(parity::selected_arch_levels(), (3, 3));
}
