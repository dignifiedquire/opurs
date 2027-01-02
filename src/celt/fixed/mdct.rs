//! MDCT in fixed point.
// Upstream C: `celt/mdct.h`

use super::fft::FftState;

/// Tables of the MDCT in several lengths, indexed by how often they halve the longest one.
// Upstream C: celt/mdct.h:mdct_lookup
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Mdct<'a> {
    /// The length of the longest transform, twice the number of its coefficients.
    pub n: usize,
    pub maxshift: i32,
    pub kfft: [&'a FftState<'a>; 4],
    /// The twiddles of each length, in Q15.
    pub trig: &'a [&'a [i16]; 4],
}
