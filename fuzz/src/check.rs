//! Failure reports.

use std::fmt::Display;

use opurs_tools::parity::{Divergence, EncoderOp, Pcm};

/// Returns the value of `result`, and panics with `context` if opurs and C differ.
pub fn check<T>(context: impl Display, result: Result<T, Divergence>) -> T {
    result.unwrap_or_else(|divergence| panic!("{context} diverged: {divergence:?}"))
}

/// Describes `op` with the sample count of an encode in place of its samples.
#[must_use]
pub fn describe(op: &EncoderOp) -> String {
    match op {
        EncoderOp::Encode { pcm, max_bytes } => {
            let format = match pcm {
                Pcm::I16(_) => "i16",
                Pcm::I24(_) => "i24",
                Pcm::F32(_) => "f32",
            };
            format!(
                "Encode {{ {format}, samples: {}, max_bytes: {max_bytes} }}",
                pcm.len()
            )
        }
        op => format!("{op:?}"),
    }
}
