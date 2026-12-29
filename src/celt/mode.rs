//! Codec mode configuration and static mode tables.
// Upstream C: `celt/modes.c`, `celt/modes.h`
// Upstream C: `celt/celt.c`

use core::ops::Range;

/// Coded bands of a frame.
// Loops copy the fields of `mode` they read into locals, or the compiler loads them for every band.
#[derive(Copy, Clone, Debug)]
pub struct BandRange<'a> {
    pub mode: &'a CustomMode,
    pub start: usize,
    /// First band after the coded ones.
    pub end: usize,
    /// Base-2 logarithm of the frame size in units of 2.5 ms.
    pub lm: i32,
    pub channels: usize,
}

/// Mode definition, with the sizes and tables of CELT.
///
/// The mode contains all the information necessary to create an encoder. Both
/// the encoder and decoder need to be initialized with exactly the same mode,
/// otherwise the output will be corrupted.
///
/// The widths of the bands count the bins of a 2.5 ms block, 200 Hz each.
// Upstream C: celt/modes.h:OpusCustomMode
#[derive(Copy, Clone, derive_more::Debug, PartialEq)]
pub struct CustomMode {
    pub(crate) fs: i32,
    /// Samples that two blocks have in common, 2.5 ms.
    pub overlap: usize,
    /// Number of bands in the tables, and distance of the channels in arrays of bands.
    pub(crate) nb_ebands: usize,
    /// Number of bands below half the sample rate.
    pub(crate) eff_ebands: i32,
    /// Two coefficients of the pre-emphasis, its gain, and the inverse of the gain.
    ///
    /// The "standard" pre-emphasis is defined as `A(z) = 1 - 0.85 * z^-1` at 48
    /// kHz. Other rates should approximate that. The filter at 96 kHz has
    /// nearly the same response up to 20 kHz.
    pub(crate) preemph: [f32; 4],
    /// Definition for each "pseudo-critical band", with the limits of the bands in bins.
    #[debug(skip)]
    pub(crate) ebands: &'static [i16],
    /// Base-2 logarithm of `nb_short_mdcts`.
    pub(crate) max_lm: usize,
    /// Short blocks in the longest frame.
    pub(crate) nb_short_mdcts: i32,
    /// Samples of a short block, 2.5 ms.
    pub short_mdct_size: usize,
    pub(crate) nb_alloc_vectors: i32,
    /// Number of bits in each band for several rates, from the lowest to the highest.
    ///
    /// The units are 1/32 bit per sample.
    #[debug(skip)]
    pub(crate) alloc_vectors: &'static [u8],
    /// Base-2 logarithm of the width of each band, in eighths and rounded up.
    #[debug(skip)]
    pub(crate) log_n: &'static [i16],
    /// Rising half of the window, with `overlap` values.
    #[debug(skip)]
    pub window: &'static [f32],
    #[debug(skip)]
    pub mdct: Mdct<'static>,
    #[debug(skip)]
    pub(crate) cache: PulseCache,
    /// Cache for the bands of [`Self::qext_mode`].
    #[cfg(feature = "qext")]
    #[debug(skip)]
    pub(crate) qext_cache: PulseCache,
}

impl CustomMode {
    /// Returns the bins between two band limits, for one channel and a frame of 2.5 ms.
    #[inline]
    #[must_use]
    pub(crate) fn bins(&self, bands: Range<usize>) -> i32 {
        i32::from(self.ebands[bands.end]) - i32::from(self.ebands[bands.start])
    }

    /// Returns the bins of a band, for one channel and a frame of 2.5 ms.
    #[inline]
    #[must_use]
    pub(crate) fn band_width(&self, band: usize) -> i32 {
        self.bins(band..band + 1)
    }

    /// Returns the positions of a band in the spectrum of a channel.
    #[inline]
    #[must_use]
    pub(crate) fn band_bins(&self, band: usize, lm: i32) -> Range<usize> {
        (self.ebands[band] as usize) << lm..(self.ebands[band + 1] as usize) << lm
    }

    /// Returns the static mode with frames of `frame_size` samples at `fs` Hz.
    ///
    /// # Errors
    ///
    /// Returns [`Error::BadArg`] if there is no such mode.
    // Upstream C: celt/modes.c:opus_custom_mode_create
    pub fn find(fs: i32, frame_size: i32) -> Result<&'static Self, Error> {
        for mode in STATIC_MODE_LIST {
            for j in 0..4 {
                if fs == mode.fs
                    && frame_size << j == mode.short_mdct_size as i32 * mode.nb_short_mdcts
                {
                    return Ok(mode);
                }
            }
        }
        Err(Error::BadArg)
    }

    /// Returns the rate of the mode in units of 48 kHz.
    #[cfg(feature = "qext")]
    #[inline]
    #[must_use]
    pub(crate) fn qext_scale(&self) -> usize {
        if self.fs == 96000 && (self.short_mdct_size == 240 || self.short_mdct_size == 180) {
            2
        } else {
            1
        }
    }

    /// Returns the distance between the taps of the pitch prefilter and postfilter.
    #[inline]
    #[must_use]
    pub(crate) fn tap_spacing(&self) -> TapSpacing {
        #[cfg(feature = "qext")]
        if self.qext_scale() == 2 {
            return TapSpacing::Double;
        }
        #[cfg(not(feature = "qext"))]
        let _ = self;
        TapSpacing::Single
    }

    /// Returns whether the header byte of a custom packet is an Opus TOC byte.
    #[inline]
    #[must_use]
    pub(crate) fn has_opus_header(&self) -> bool {
        #[cfg(feature = "qext")]
        {
            let _ = self;
            true
        }
        #[cfg(not(feature = "qext"))]
        {
            self.fs == 48000 && self.short_mdct_size == 120
        }
    }

    /// Returns a mode with the QEXT bands in place of the bands of `self`.
    ///
    /// It has no allocation vectors.
    // Upstream C: celt/modes.c:compute_qext_mode
    #[cfg(feature = "qext")]
    #[must_use]
    pub fn qext_mode(&self) -> Self {
        let mut qext = *self;
        if self.short_mdct_size as i32 * 48000 == 120 * self.fs {
            qext.ebands = &QEXT_EBANDS_240;
            qext.log_n = &QEXT_LOGN_240;
        } else {
            debug_assert_eq!(self.short_mdct_size as i32 * 48000, 90 * self.fs);
            qext.ebands = &QEXT_EBANDS_180;
            qext.log_n = &QEXT_LOGN_180;
        }
        qext.nb_ebands = NB_QEXT_BANDS;
        qext.eff_ebands = NB_QEXT_BANDS as i32;
        while qext.ebands[qext.eff_ebands as usize] > qext.short_mdct_size as i16 {
            qext.eff_ebands -= 1;
        }
        qext.nb_alloc_vectors = 0;
        qext.alloc_vectors = &[];
        qext.cache = self.qext_cache;
        qext
    }
}

#[cfg(feature = "__internals")]
impl CustomMode {
    #[doc(hidden)]
    #[must_use]
    pub fn fs(&self) -> i32 {
        self.fs
    }
}

/// Costs of the pulses in the bands of a mode.
// Upstream C: celt/modes.h:PulseCache
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct PulseCache {
    pub size: i32,
    /// Start of the row in `bits`, by `lm + 1` and band.
    ///
    /// An `lm` of -1 is for half a band in a frame of 2.5 ms, and has a start
    /// of -1 for the bands of a single bin.
    pub index: &'static [i16],
    /// Rows of the costs minus one, in eighths of a bit. Each row starts with its length.
    pub bits: &'static [u8],
    /// The result of [`compute_midpoints`] for `bits`.
    pub midpoints: &'static [u8],
    /// The maximum rate for each band at which we'll reliably use as many bits as we ask for.
    ///
    /// The values are in 1/32 bit per sample, minus 64, by frame size and
    /// channels.
    pub caps: &'static [u8],
}

/// The entries `bits2pulses` reads for a row of [`PulseCache::midpoints`].
pub(crate) const PULSE_SEARCH_LEN: usize = 64;

/// Returns the midpoints between neighboring costs in the rows of [`PulseCache::bits`].
///
/// Each row starts with its length, as in `bits`. `N` leaves room for a search in the last row.
#[must_use]
pub(crate) const fn compute_midpoints<const N: usize>(bits: &[u8]) -> [u8; N] {
    let mut midpoints = [0; N];
    let mut start = 0;
    while start < bits.len() {
        let len = bits[start] as usize;
        midpoints[start] = bits[start];
        // Costs are stored minus one, and no pulses cost nothing.
        let mut below = -1;
        let mut i = start + 1;
        while i <= start + len {
            let cost = bits[i] as i32;
            midpoints[i] = ((below + cost) / 2) as u8;
            below = cost;
            i += 1;
        }
        start += len + 1;
    }
    midpoints
}

/// The longest pitch period in samples at 48 kHz.
// Upstream C: celt/modes.h:MAX_PERIOD
pub(crate) const MAX_PERIOD: usize = 1024;

pub(crate) mod tables_48000;
#[cfg(feature = "qext")]
pub(crate) mod tables_96000;

#[cfg(not(feature = "qext"))]
pub(crate) use crate::celt::mode::tables_48000::STATIC_MODE_LIST;
// Upstream C: celt/static_modes_float.h:static_mode_list
#[cfg(feature = "qext")]
pub(crate) const STATIC_MODE_LIST: [&CustomMode; 2] = [
    &tables_48000::MODE48000_960_120,
    &tables_96000::MODE96000_1920_240,
];
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::NB_QEXT_BANDS;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_EBANDS_180;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_EBANDS_240;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_LOGN_180;
#[cfg(feature = "qext")]
use crate::celt::mode::tables_96000::QEXT_LOGN_240;
use crate::{
    celt::{comb_filter::TapSpacing, mdct::Mdct},
    error::Error,
};

/// Limits of the 21 bands in units of 200 Hz.
// Upstream C: celt/modes.c:eband5ms
const EBAND5MS: [i16; 22] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];
/// Bit allocation table in units of 1/32 bit per sample (0.1875 dB SNR).
///
/// It has 11 rows of 21 bands.
// Upstream C: celt/modes.c:band_allocation
const BAND_ALLOCATION: [u8; 231] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 90, 80, 75, 69, 63, 56, 49, 40,
    34, 29, 20, 18, 10, 0, 0, 0, 0, 0, 0, 0, 0, 110, 100, 90, 84, 78, 71, 65, 58, 51, 45, 39, 32,
    26, 20, 12, 0, 0, 0, 0, 0, 0, 118, 110, 103, 93, 86, 80, 75, 70, 65, 59, 53, 47, 40, 31, 23,
    15, 4, 0, 0, 0, 0, 126, 119, 112, 104, 95, 89, 83, 78, 72, 66, 60, 54, 47, 39, 32, 25, 17, 12,
    1, 0, 0, 134, 127, 120, 114, 103, 97, 91, 85, 78, 72, 66, 60, 54, 47, 41, 35, 29, 23, 16, 10,
    1, 144, 137, 130, 124, 113, 107, 101, 95, 88, 82, 76, 70, 64, 57, 51, 45, 39, 33, 26, 15, 1,
    152, 145, 138, 132, 123, 117, 111, 105, 98, 92, 86, 80, 74, 67, 61, 55, 49, 43, 36, 20, 1, 162,
    155, 148, 142, 133, 127, 121, 115, 108, 102, 96, 90, 84, 77, 71, 65, 59, 53, 46, 30, 1, 172,
    165, 158, 152, 143, 137, 131, 125, 118, 112, 106, 100, 94, 87, 81, 75, 69, 63, 56, 45, 20, 200,
    200, 200, 200, 200, 200, 200, 200, 198, 193, 188, 183, 178, 173, 168, 163, 158, 153, 148, 129,
    104,
];

/// Returns the samples of the mode for each one at `rate`, or 0 for a rate CELT cannot resample.
// Upstream C: celt/celt.c:resampling_factor
#[must_use]
pub(crate) fn resampling_factor(rate: u32) -> usize {
    match rate {
        #[cfg(feature = "qext")]
        96000 => 1,
        48000 => 1,
        24000 => 2,
        16000 => 3,
        12000 => 4,
        8000 => 6,
        _ => 0,
    }
}
