//! Compares std with the `libm` crate, for every expression in which opurs calls a float function.

#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

use std::{
    f64::consts::{LN_2, LOG2_10, LOG2_E, PI},
    hint::black_box,
    process::ExitCode,
};

use clap::Parser;
use rayon::prelude::*;

/// Compares std with the `libm` crate for every `f32` argument.
#[derive(Parser)]
struct Args {
    /// Let the C runtime compute without FMA instructions, as on older CPUs.
    #[cfg(all(target_env = "msvc", target_arch = "x86_64"))]
    #[arg(long)]
    without_fma: bool,
}

impl Args {
    fn apply(&self) {
        #[cfg(all(target_env = "msvc", target_arch = "x86_64"))]
        #[allow(unsafe_code, reason = "calls the C runtime")]
        if self.without_fma {
            use std::ffi::c_int;

            unsafe extern "C" {
                fn _set_FMA3_enable(flag: c_int) -> c_int;
            }

            // SAFETY: the Universal C Runtime, which std links, exports the function with this
            // signature. It accepts any integer, and only selects the code of the math functions.
            // No other thread calls them at the same time, because `main` starts the first threads
            // after this call.
            unsafe { _set_FMA3_enable(0) };
        }
    }
}

/// The functions whose `f64` results depend on the library.
struct FloatFunctions {
    acos: fn(f64) -> f64,
    cos: fn(f64) -> f64,
    exp: fn(f64) -> f64,
    exp2: fn(f64) -> f64,
    log: fn(f64) -> f64,
    log10: fn(f64) -> f64,
    pow: fn(f64, f64) -> f64,
    sin: fn(f64) -> f64,
}

const STD: FloatFunctions = FloatFunctions {
    acos: f64::acos,
    cos: f64::cos,
    exp: f64::exp,
    exp2: f64::exp2,
    log: f64::ln,
    log10: f64::log10,
    pow: f64::powf,
    sin: f64::sin,
};

const LIBM: FloatFunctions = FloatFunctions {
    acos: libm::acos,
    cos: libm::cos,
    exp: libm::exp,
    exp2: |x| libm::pow(2.0, x),
    log: libm::log,
    log10: libm::log10,
    pow: libm::pow,
    sin: libm::sin,
};

/// `exp` with an error of 64 units in the last place.
const WRONG: FloatFunctions = FloatFunctions {
    exp: |x| {
        let y = x.exp();
        if y.is_normal() {
            f64::from_bits(y.to_bits() + 64)
        } else {
            y
        }
    },
    ..STD
};

/// The values of `compensation` in `dnn/freq.c`.
const COMPENSATION: [f32; 9] = [
    0.8, 1.0, 0.666667, 0.5, 0.333333, 0.25, 0.2, 0.166667, 0.173913,
];

type Expression<'a> = &'a (dyn Fn(&FloatFunctions, f64) -> f64 + Sync);

fn differs(expression: Expression<'_>, other: &FloatFunctions, x: f64) -> bool {
    let (a, b) = (expression(&STD, x) as f32, expression(other, x) as f32);
    a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())
}

/// Returns for how many `f32` arguments the `f32` result differs from that of std.
fn count_differences(expression: Expression<'_>, other: &FloatFunctions) -> usize {
    (0..=u32::MAX)
        .into_par_iter()
        .map(|bits| f64::from(f32::from_bits(bits)))
        .filter(|&x| !x.is_nan() && differs(expression, other, black_box(x)))
        .count()
}

fn octaves(pitch: f64) -> f64 {
    (1.0 / 60.0) * ((pitch + 1.5) * 60.0)
}

fn pitch_period(ratio: f64) -> f64 {
    (0.5 + 256.0 / ratio).floor().min(2f64.powi(32))
}

fn main() -> ExitCode {
    Args::parse().apply();

    let expressions: &[(&str, Expression<'_>)] = &[
        // CELT and Opus
        ("cos(PI / 2 * x)", &|m, x| (m.cos)(0.5 * PI * x)),
        ("log10(x)", &|m, x| (m.log10)(x)),
        ("log(x)", &|m, x| (m.log)(x)),
        ("LOG2_E * log(x)", &|m, x| LOG2_E * (m.log)(x)),
        ("exp(LN_2 * x)", &|m, x| (m.exp)(LN_2 * x)),
        ("acos(x)", &|m, x| (m.acos)(x)),
        // SILK
        ("LOG2_10 * log10(x)", &|m, x| LOG2_10 * (m.log10)(x)),
        ("1 / (1 + exp(x))", &|m, x| 1.0 / (1.0 + (m.exp)(x))),
        // The compiler can replace `pow(2, x)` by `exp2(x)`, in std builds and in C.
        ("pow(2, x)", &|m, x| (m.pow)(2.0, x)),
        ("pow(2, x) / 40", &|m, x| (m.pow)(2.0, x) / 40.0),
        ("pow(2, x) / 60", &|m, x| (m.pow)(2.0, x) / 60.0),
        ("pow(2, x) / 80", &|m, x| (m.pow)(2.0, x) / 80.0),
        ("exp2(x)", &|m, x| (m.exp2)(x)),
        ("exp2(x) / 40", &|m, x| (m.exp2)(x) / 40.0),
        ("exp2(x) / 60", &|m, x| (m.exp2)(x) / 60.0),
        ("exp2(x) / 80", &|m, x| (m.exp2)(x) / 80.0),
        // DNN
        ("exp(x)", &|m, x| (m.exp)(x)),
        ("log(x + 1e-9)", &|m, x| (m.log)(x + 1e-9)),
        ("0.3 * log(x)", &|m, x| f64::from(0.3f32) * (m.log)(x)),
        ("log10(0.01 + x)", &|m, x| (m.log10)(1e-2 + x)),
        ("sin(x)", &|m, x| (m.sin)(x)),
        ("log(1 + exp(x)) / log(1 + exp(5))", &|m, x| {
            (m.log)(1.0 + (m.exp)(x)) / (m.log)(1.0 + (m.exp)(5.0))
        }),
        // The model returns periods up to 257. Above 2^35 the libraries differ.
        ("pitch period with pow, up to 2^32", &|m, x| {
            pitch_period((m.pow)(2.0, octaves(x)))
        }),
        ("pitch period with exp2, up to 2^32", &|m, x| {
            pitch_period((m.exp2)(octaves(x)))
        }),
    ];

    println!("Arguments with a different result, out of all f32 values:");
    let mut equal = true;
    let mut print = |name: &str, count: usize| {
        println!("{count:6} {name}");
        equal &= count == 0;
    };
    for (name, expression) in expressions {
        print(name, count_differences(expression, &LIBM));
    }
    for factor in COMPENSATION {
        let expression = |m: &FloatFunctions, x| (m.pow)(10.0, x) * f64::from(factor);
        print(
            &format!("pow(10, x) * {factor}"),
            count_differences(&expression, &LIBM),
        );
    }

    // C multiplies the power by any `f32`, so the `f64` results have to be equal.
    let decay = (1..=16).filter(|&k| {
        let k = black_box(f64::from(k));
        (STD.pow)(0.995, k).to_bits() != (LIBM.pow)(0.995, k).to_bits()
    });
    print("pow(0.995, k)", decay.count());
    let window = (1..=1024).flat_map(|size| (0..size).map(move |i| (i, size)));
    let window = window.filter(|&(i, size)| {
        let angle = PI * (f64::from(i) + 0.5) / f64::from(size);
        differs(&|m, x| 0.5 + 0.5 * (m.cos)(x), &LIBM, black_box(angle))
    });
    print("0.5 + 0.5 * cos(PI * (i + 0.5) / size)", window.count());

    let found = count_differences(&|m, x| (m.exp)(x), &WRONG);
    println!("{found:6} exp(x) with an error of 64 units in the last place, for comparison");
    if equal && found > 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
