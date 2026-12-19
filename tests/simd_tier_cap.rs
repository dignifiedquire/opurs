#![cfg(feature = "tools")]

use opurs::tools::parity;

#[test]
fn both_sides_detect_the_same_tier() {
    parity::set_arch_cap(-1);
    let (rust, c) = parity::selected_arch_levels();
    assert_eq!(rust, c);
    assert_eq!(parity::arch_levels().last(), Some(&rust));
}

#[test]
fn arch_cap_selects_each_tier_on_both_sides() {
    for level in parity::arch_levels() {
        parity::set_arch_cap(level);
        assert_eq!(parity::selected_arch_levels(), (level, level));
    }
    parity::set_arch_cap(-1);
}
