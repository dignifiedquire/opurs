//! Float functions that `core` does not have.

#[inline]
pub(crate) fn acos(x: f64) -> f64 {
    x.acos()
}

#[inline]
pub(crate) fn cos(x: f64) -> f64 {
    x.cos()
}

#[inline]
pub(crate) fn exp(x: f64) -> f64 {
    x.exp()
}

#[inline]
pub(crate) fn floor(x: f64) -> f64 {
    x.floor()
}

#[inline]
pub(crate) fn floorf(x: f32) -> f32 {
    x.floor()
}

#[inline]
pub(crate) fn log(x: f64) -> f64 {
    x.ln()
}

#[inline]
pub(crate) fn log10(x: f64) -> f64 {
    x.log10()
}

#[inline]
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

#[allow(dead_code, reason = "most builds round with an instruction of the CPU")]
#[inline]
pub(crate) fn roundevenf(x: f32) -> f32 {
    x.round_ties_even()
}

#[cfg_attr(
    not(feature = "osce"),
    allow(dead_code, reason = "only OSCE computes a sine")
)]
#[inline]
pub(crate) fn sin(x: f64) -> f64 {
    x.sin()
}

#[inline]
pub(crate) fn sqrt(x: f64) -> f64 {
    x.sqrt()
}
