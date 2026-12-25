//! Float functions that `core` does not have.

#[inline]
#[must_use]
pub(crate) fn acos(x: f64) -> f64 {
    x.acos()
}

#[inline]
#[must_use]
pub(crate) fn cos(x: f64) -> f64 {
    x.cos()
}

#[inline]
#[must_use]
pub(crate) fn exp(x: f64) -> f64 {
    x.exp()
}

#[inline]
#[must_use]
pub(crate) fn floor(x: f64) -> f64 {
    x.floor()
}

#[inline]
#[must_use]
pub(crate) fn floorf(x: f32) -> f32 {
    x.floor()
}

#[inline]
#[must_use]
pub(crate) fn log(x: f64) -> f64 {
    x.ln()
}

#[inline]
#[must_use]
pub(crate) fn log10(x: f64) -> f64 {
    x.log10()
}

#[inline]
#[must_use]
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

#[allow(dead_code, reason = "most builds round with an instruction of the CPU")]
#[inline]
#[must_use]
pub(crate) fn roundevenf(x: f32) -> f32 {
    x.round_ties_even()
}

#[cfg_attr(
    not(feature = "osce"),
    allow(dead_code, reason = "only OSCE computes a sine")
)]
#[inline]
#[must_use]
pub(crate) fn sin(x: f64) -> f64 {
    x.sin()
}

#[inline]
#[must_use]
pub(crate) fn sqrt(x: f64) -> f64 {
    x.sqrt()
}
