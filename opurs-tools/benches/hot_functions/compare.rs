//! The comparison every benchmark runs.

use std::{fmt::Debug, hint::black_box};

use criterion::{BenchmarkId, Criterion};

/// Times `rust` and `c` in the group `name`. Each is called with every input in turn and the
/// output of its last call.
///
/// # Panics
///
/// If the outputs of the two differ for any input.
pub(crate) fn compare<I, O: Clone + Debug>(
    criterion: &mut Criterion,
    name: &str,
    label: &str,
    inputs: &[I],
    output: O,
    mut rust: impl FnMut(&I, &mut O),
    mut c: impl FnMut(&I, &mut O),
) {
    let mut rust_output = output.clone();
    let mut c_output = output;
    for (i, input) in inputs.iter().enumerate() {
        rust(input, &mut rust_output);
        c(input, &mut c_output);
        // The debug format tells every float apart, down to the sign of zero.
        assert!(
            format!("{rust_output:?}") == format!("{c_output:?}"),
            "{name}/{label}: Rust and C return different output for input {i}, so their times do not \
             compare. C needs `-ffp-contract=off` to match."
        );
    }
    let mut group = criterion.benchmark_group(name);
    let mut next = inputs.iter().cycle();
    group.bench_function(BenchmarkId::new("rust", label), |b| {
        b.iter(|| call(&mut rust, next.next().unwrap(), &mut rust_output));
    });
    let mut next = inputs.iter().cycle();
    group.bench_function(BenchmarkId::new("c", label), |b| {
        b.iter(|| call(&mut c, next.next().unwrap(), &mut c_output));
    });
    group.finish();
}

// `scripts/compare_asm.sh` shows this function for Rust code inlined into its benchmark.
#[inline(never)]
fn call<I, O>(function: &mut impl FnMut(&I, &mut O), input: &I, output: &mut O) {
    function(black_box(input), black_box(output));
}
