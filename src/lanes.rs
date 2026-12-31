//! Arrays in slices, for the loads and stores of the x86 kernels.

use bytemuck::{Pod, cast_slice, cast_slice_mut};

/// Returns `v[i..i + N]` as an array.
// With `as_chunks`, tests in debug builds execute up to a third more instructions.
#[inline]
#[track_caller]
pub(crate) fn lanes<T: Pod, const N: usize>(v: &[T], i: usize) -> &[T; N] {
    &cast_slice(&v[i..i + N])[0]
}

/// Returns `v[i..i + N]` as a mutable array.
#[inline]
#[track_caller]
pub(crate) fn lanes_mut<T: Pod, const N: usize>(v: &mut [T], i: usize) -> &mut [T; N] {
    &mut cast_slice_mut(&mut v[i..i + N])[0]
}
