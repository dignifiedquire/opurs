//! FFT in fixed point.
// Upstream C: `celt/kiss_fft.h`

use num_complex::Complex;

/// Tables of a complex FFT with `nfft` points.
// Upstream C: celt/kiss_fft.h:kiss_fft_state
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FftState<'a> {
    pub nfft: usize,
    /// The factor `1 / nfft` with a shift left by `scale_shift` bits, in Q15.
    pub scale: i16,
    pub scale_shift: i32,
    /// How often `nfft` halves the length of the longest transform, or -1 for that transform.
    pub shift: i32,
    /// The radix of each stage, and the length of the transforms it combines. Ends at the length 1.
    pub factors: [(i32, i32); 8],
    /// The position of each input for a transform in place.
    pub bitrev: &'a [i16],
    /// The twiddles of the longest transform, in Q15.
    pub twiddles: &'a [Complex<i16>],
}
