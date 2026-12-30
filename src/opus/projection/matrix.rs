//! Matrices mixing and demixing the channels of a projection codec.
// Upstream C: `src/mapping_matrix.c`

use alloc::vec::Vec;

use crate::{
    celt::float_cast::{float2int16, float2int24},
    error::Error,
};

/// The most rows or columns of a matrix.
const MAX_CHANNELS: usize = 255;

// Upstream C: src/mapping_matrix.c:MATRIX_INDEX
#[inline]
fn matrix_index(rows: usize, row: usize, col: usize) -> usize {
    rows * col + row
}

/// Maps the coded channels of a projection decoder to its output channels.
// Upstream C: include/opus_projection.h:OPUS_PROJECTION_GET_DEMIXING_MATRIX
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DemixingMatrix {
    bytes: Vec<u8>,
    gain: i16,
}

impl DemixingMatrix {
    /// Creates a demixing matrix from its coefficients and its gain.
    ///
    /// - `bytes`: The coefficients as little-endian `i16` values in Q15. They come in
    ///   columns, one for each coded channel, with a value for each output channel.
    /// - `gain`: The gain (in dB, S7.8 format), so 256 is 1 dB.
    #[must_use]
    pub fn new(bytes: &[u8], gain: i16) -> Self {
        Self {
            bytes: bytes.to_vec(),
            gain,
        }
    }

    /// Returns the coefficients of the demixing matrix, as [`DemixingMatrix::new`] takes them.
    ///
    /// The length is the size in bytes of the demixing matrix.
    #[doc(alias = "OPUS_PROJECTION_GET_DEMIXING_MATRIX")]
    #[doc(alias = "OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE")]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the gain (in dB, S7.8 format) of the demixing matrix.
    #[doc(alias = "OPUS_PROJECTION_GET_DEMIXING_MATRIX_GAIN")]
    #[must_use]
    pub fn gain(&self) -> i16 {
        self.gain
    }
}

/// A matrix turning `cols` input channels into `rows` output channels.
// Upstream C: src/mapping_matrix.h:MappingMatrix
#[derive(Clone, derive_more::Debug)]
pub struct MappingMatrix {
    rows: usize,
    cols: usize,
    /// In dB, in S7.8 format. The multiplications do not apply it.
    gain: i16,
    #[debug(skip)]
    data: Vec<i16>,
}

impl MappingMatrix {
    /// Returns whether a matrix of these dimensions is supported.
    ///
    /// A mapping matrix must only support up to 255 channels in or out.
    /// Additionally, the coefficients must be <= 65004 octets in order for the
    /// matrix to be stored in an Ogg header.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_get_size
    fn is_supported_size(rows: usize, cols: usize) -> bool {
        // An Ogg page holds 65025 bytes, and the rest of the Opus header takes 21 of them.
        rows <= MAX_CHANNELS && cols <= MAX_CHANNELS && 2 * rows * cols <= 65004
    }

    /// Creates a matrix from its Q15 coefficients, column by column, and its gain in Q8 dB.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_init
    pub fn new(rows: usize, cols: usize, gain: i16, data: &[i16]) -> Result<Self, Error> {
        if !Self::is_supported_size(rows, cols) {
            return Err(Error::BadArg);
        }
        if data.len() != rows * cols {
            return Err(Error::BadArg);
        }
        Ok(Self {
            rows,
            cols,
            gain,
            data: data.to_vec(),
        })
    }

    /// Returns the transposed matrix.
    ///
    /// The gain is stored as given, so the result is the inverse of the matrix
    /// only if the matrix is orthogonal and unscaled (gain 0).
    // Upstream C: src/mapping_matrix.c:mapping_matrix_init_transposed
    #[must_use]
    pub fn transpose(&self) -> Self {
        let data = (0..self.rows)
            .flat_map(|row| self.data.iter().skip(row).step_by(self.rows))
            .copied()
            .collect();
        Self {
            rows: self.cols,
            cols: self.rows,
            gain: self.gain,
            data,
        }
    }

    /// Creates a matrix from little-endian coefficients, in the order of [`new`](Self::new).
    // Upstream C: src/opus_projection_decoder.c:opus_projection_decoder_init
    pub fn from_bytes_le(rows: usize, cols: usize, gain: i16, data: &[u8]) -> Result<Self, Error> {
        if !data.len().is_multiple_of(2) {
            return Err(Error::BadArg);
        }
        let mut values = Vec::with_capacity(data.len() / 2);
        for chunk in data.chunks_exact(2) {
            values.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Self::new(rows, cols, gain, &values)
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub fn gain(&self) -> i16 {
        self.gain
    }

    // Upstream C: src/mapping_matrix.c:mapping_matrix_get_data
    #[must_use]
    pub fn data(&self) -> &[i16] {
        &self.data
    }

    fn validate_multiply_dims(
        &self,
        input_rows: usize,
        output_rows: usize,
        frame_size: usize,
        output_row: usize,
    ) -> Result<(), Error> {
        if input_rows == 0 || output_rows == 0 || frame_size == 0 {
            return Err(Error::BadArg);
        }
        if input_rows > self.cols || output_rows > self.rows || output_row >= self.rows {
            return Err(Error::BadArg);
        }
        Ok(())
    }

    /// Writes row `output_row` of the mixed `input` into every `output_rows`-th value of `output`.
    ///
    /// `input` is interleaved and has `input_rows` channels.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_multiply_channel_in_float
    pub fn multiply_channel_in_float(
        &self,
        input: &[f32],
        input_rows: usize,
        output: &mut [f32],
        output_row: usize,
        output_rows: usize,
        frame_size: usize,
    ) -> Result<(), Error> {
        self.validate_multiply_dims(input_rows, output_rows, frame_size, output_row)?;
        if input.len() < input_rows * frame_size
            || output.len() <= output_rows.saturating_mul(frame_size.saturating_sub(1))
        {
            return Err(Error::BadArg);
        }

        let mut coeffs = [0f32; MAX_CHANNELS];
        for (coeff, &x) in coeffs
            .iter_mut()
            .zip(self.data[output_row..].iter().step_by(self.rows))
        {
            *coeff = f32::from(x);
        }
        let coeffs = &coeffs[..input_rows];
        let output = output.iter_mut().step_by(output_rows).take(frame_size);
        for (out, input) in output.zip(input.chunks_exact(input_rows)) {
            let mut tmp = 0f32;
            for (&coeff, &x) in coeffs.iter().zip(input) {
                tmp += coeff * x;
            }
            *out = (1.0 / 32768.0) * tmp;
        }
        Ok(())
    }

    /// Adds the share of column `input_row` to each channel of `output`.
    ///
    /// `input` holds the samples of that column in every `input_rows`-th value. `output` is
    /// interleaved and has `output_rows` channels.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_multiply_channel_out_float
    pub fn multiply_channel_out_float(
        &self,
        input: &[f32],
        input_row: usize,
        input_rows: usize,
        output: &mut [f32],
        output_rows: usize,
        frame_size: usize,
    ) -> Result<(), Error> {
        if input_row >= self.cols {
            return Err(Error::BadArg);
        }
        self.validate_multiply_dims(input_rows, output_rows, frame_size, 0)?;
        if input.len() <= input_rows.saturating_mul(frame_size.saturating_sub(1))
            || output.len() < output_rows * frame_size
        {
            return Err(Error::BadArg);
        }

        let mut coeffs = [0f32; MAX_CHANNELS];
        for (coeff, &x) in coeffs
            .iter_mut()
            .zip(&self.data[matrix_index(self.rows, 0, input_row)..])
        {
            *coeff = (1.0 / 32768.0) * f32::from(x);
        }
        let coeffs = &coeffs[..output_rows];
        let input = input.iter().step_by(input_rows).take(frame_size);
        for (output, &x) in output.chunks_exact_mut(output_rows).zip(input) {
            for (out, &coeff) in output.iter_mut().zip(coeffs) {
                *out += coeff * x;
            }
        }
        Ok(())
    }

    /// Mixes `i16` input as [`multiply_channel_in_float`](Self::multiply_channel_in_float) does.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_multiply_channel_in_short
    pub fn multiply_channel_in_short(
        &self,
        input: &[i16],
        input_rows: usize,
        output: &mut [f32],
        output_row: usize,
        output_rows: usize,
        frame_size: usize,
    ) -> Result<(), Error> {
        self.validate_multiply_dims(input_rows, output_rows, frame_size, output_row)?;
        if input.len() < input_rows * frame_size
            || output.len() <= output_rows.saturating_mul(frame_size.saturating_sub(1))
        {
            return Err(Error::BadArg);
        }

        let mut coeffs = [0f32; MAX_CHANNELS];
        for (coeff, &x) in coeffs
            .iter_mut()
            .zip(self.data[output_row..].iter().step_by(self.rows))
        {
            *coeff = f32::from(x);
        }
        let coeffs = &coeffs[..input_rows];
        let output = output.iter_mut().step_by(output_rows).take(frame_size);
        for (out, input) in output.zip(input.chunks_exact(input_rows)) {
            let mut tmp = 0f32;
            for (&coeff, &x) in coeffs.iter().zip(input) {
                tmp += coeff * f32::from(x);
            }
            *out = (1.0 / (32768.0 * 32768.0)) * tmp;
        }
        Ok(())
    }

    /// Adds shares as [`multiply_channel_out_float`](Self::multiply_channel_out_float) does.
    ///
    /// Each share is rounded, and the sums wrap.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_multiply_channel_out_short
    pub fn multiply_channel_out_short(
        &self,
        input: &[f32],
        input_row: usize,
        input_rows: usize,
        output: &mut [i16],
        output_rows: usize,
        frame_size: usize,
    ) -> Result<(), Error> {
        if input_row >= self.cols {
            return Err(Error::BadArg);
        }
        self.validate_multiply_dims(input_rows, output_rows, frame_size, 0)?;
        if input.len() <= input_rows.saturating_mul(frame_size.saturating_sub(1))
            || output.len() < output_rows * frame_size
        {
            return Err(Error::BadArg);
        }

        let coeffs = &self.data[matrix_index(self.rows, 0, input_row)..][..output_rows];
        let input = input.iter().step_by(input_rows).take(frame_size);
        for (output, &x) in output.chunks_exact_mut(output_rows).zip(input) {
            let x = i32::from(float2int16(x));
            for (out, &coeff) in output.iter_mut().zip(coeffs) {
                let tmp = i32::from(coeff) * x;
                *out = out.wrapping_add(((tmp + 16384) >> 15) as i16);
            }
        }
        Ok(())
    }

    /// Mixes 24-bit input as [`multiply_channel_in_float`](Self::multiply_channel_in_float) does.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_multiply_channel_in_int24
    pub fn multiply_channel_in_int24(
        &self,
        input: &[i32],
        input_rows: usize,
        output: &mut [f32],
        output_row: usize,
        output_rows: usize,
        frame_size: usize,
    ) -> Result<(), Error> {
        self.validate_multiply_dims(input_rows, output_rows, frame_size, output_row)?;
        if input.len() < input_rows * frame_size
            || output.len() <= output_rows.saturating_mul(frame_size.saturating_sub(1))
        {
            return Err(Error::BadArg);
        }

        let mut coeffs = [0f32; MAX_CHANNELS];
        for (coeff, &x) in coeffs
            .iter_mut()
            .zip(self.data[output_row..].iter().step_by(self.rows))
        {
            *coeff = f32::from(x);
        }
        let coeffs = &coeffs[..input_rows];
        let output = output.iter_mut().step_by(output_rows).take(frame_size);
        for (out, input) in output.zip(input.chunks_exact(input_rows)) {
            let mut tmp = 0f32;
            for (&coeff, &x) in coeffs.iter().zip(input) {
                tmp += coeff * x as f32;
            }
            *out = (1.0 / (32768.0 * 32768.0 * 256.0)) * tmp;
        }
        Ok(())
    }

    /// Adds shares as [`multiply_channel_out_short`](Self::multiply_channel_out_short) does.
    // Upstream C: src/mapping_matrix.c:mapping_matrix_multiply_channel_out_int24
    pub fn multiply_channel_out_int24(
        &self,
        input: &[f32],
        input_row: usize,
        input_rows: usize,
        output: &mut [i32],
        output_rows: usize,
        frame_size: usize,
    ) -> Result<(), Error> {
        if input_row >= self.cols {
            return Err(Error::BadArg);
        }
        self.validate_multiply_dims(input_rows, output_rows, frame_size, 0)?;
        if input.len() <= input_rows.saturating_mul(frame_size.saturating_sub(1))
            || output.len() < output_rows * frame_size
        {
            return Err(Error::BadArg);
        }

        let mut coeffs = [0i64; MAX_CHANNELS];
        for (coeff, &x) in coeffs
            .iter_mut()
            .zip(&self.data[matrix_index(self.rows, 0, input_row)..])
        {
            *coeff = i64::from(x);
        }
        let coeffs = &coeffs[..output_rows];
        let input = input.iter().step_by(input_rows).take(frame_size);
        for (output, &x) in output.chunks_exact_mut(output_rows).zip(input) {
            let x = i64::from(float2int24(x));
            for (out, &coeff) in output.iter_mut().zip(coeffs) {
                let tmp = coeff * x;
                *out = out.wrapping_add(((tmp + 16384) >> 15) as i32);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIMPLE_MATRIX_ROWS: usize = 4;
    const SIMPLE_MATRIX_COLS: usize = 3;
    const SIMPLE_MATRIX_DATA: [i16; 12] = [0, 32767, 0, 0, 32767, 0, 0, 0, 0, 0, 0, 32767];
    const SIMPLE_MATRIX_FRAME_SIZE: usize = 10;
    const SIMPLE_INPUT: [i16; 30] = [
        32767, 0, -32768, 29491, -3277, -29491, 26214, -6554, -26214, 22938, -9830, -22938, 19661,
        -13107, -19661, 16384, -16384, -16384, 13107, -19661, -13107, 9830, -22938, -9830, 6554,
        -26214, -6554, 3277, -29491, -3277,
    ];
    const SIMPLE_EXPECTED: [i16; 40] = [
        0, 32767, 0, -32768, -3277, 29491, 0, -29491, -6554, 26214, 0, -26214, -9830, 22938, 0,
        -22938, -13107, 19661, 0, -19661, -16384, 16384, 0, -16384, -19661, 13107, 0, -13107,
        -22938, 9830, 0, -9830, -26214, 6554, 0, -6554, -29491, 3277, 0, -3277,
    ];

    #[test]
    fn mapping_matrix_get_size_limits() {
        assert!(MappingMatrix::is_supported_size(4, 3));
        assert!(MappingMatrix::is_supported_size(0, 3));
        assert!(MappingMatrix::is_supported_size(3, 0));
        assert!(!MappingMatrix::is_supported_size(256, 3));
        assert!(!MappingMatrix::is_supported_size(3, 256));
        // 181*181*2 > 65004
        assert!(!MappingMatrix::is_supported_size(181, 181));
    }

    #[test]
    fn mapping_matrix_simple_in_short_matches_upstream_expected() {
        let matrix = MappingMatrix::new(
            SIMPLE_MATRIX_ROWS,
            SIMPLE_MATRIX_COLS,
            0,
            &SIMPLE_MATRIX_DATA,
        )
        .expect("matrix create");
        let mut out = [0f32; SIMPLE_MATRIX_ROWS * SIMPLE_MATRIX_FRAME_SIZE];
        for row in 0..SIMPLE_MATRIX_ROWS {
            matrix
                .multiply_channel_in_short(
                    &SIMPLE_INPUT,
                    SIMPLE_MATRIX_COLS,
                    &mut out[row..],
                    row,
                    SIMPLE_MATRIX_ROWS,
                    SIMPLE_MATRIX_FRAME_SIZE,
                )
                .expect("in_short");
        }

        let got = out.iter().map(|x| float2int16(*x)).collect::<Vec<_>>();
        for (index, (&g, &e)) in got.iter().zip(SIMPLE_EXPECTED.iter()).enumerate() {
            assert!(
                (i32::from(g) - i32::from(e)).abs() <= 1,
                "in_short mismatch at index {index}: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn mapping_matrix_simple_out_short_matches_upstream_expected() {
        let matrix = MappingMatrix::new(
            SIMPLE_MATRIX_ROWS,
            SIMPLE_MATRIX_COLS,
            0,
            &SIMPLE_MATRIX_DATA,
        )
        .expect("matrix create");
        let input_res = SIMPLE_INPUT
            .iter()
            .map(|&x| f32::from(x) / 32768.0)
            .collect::<Vec<_>>();
        let mut out = [0i16; SIMPLE_MATRIX_ROWS * SIMPLE_MATRIX_FRAME_SIZE];
        for col in 0..SIMPLE_MATRIX_COLS {
            matrix
                .multiply_channel_out_short(
                    &input_res[col..],
                    col,
                    SIMPLE_MATRIX_COLS,
                    &mut out,
                    SIMPLE_MATRIX_ROWS,
                    SIMPLE_MATRIX_FRAME_SIZE,
                )
                .expect("out_short");
        }

        for (index, (&g, &e)) in out.iter().zip(SIMPLE_EXPECTED.iter()).enumerate() {
            assert!(
                (i32::from(g) - i32::from(e)).abs() <= 1,
                "out_short mismatch at index {index}: got {g}, expected {e}"
            );
        }
    }

    #[test]
    fn mapping_matrix_simple_float_paths_match_upstream_expected() {
        let matrix = MappingMatrix::new(
            SIMPLE_MATRIX_ROWS,
            SIMPLE_MATRIX_COLS,
            0,
            &SIMPLE_MATRIX_DATA,
        )
        .expect("matrix create");
        let input_res = SIMPLE_INPUT
            .iter()
            .map(|&x| f32::from(x) / 32768.0)
            .collect::<Vec<_>>();

        let mut out_in = [0f32; SIMPLE_MATRIX_ROWS * SIMPLE_MATRIX_FRAME_SIZE];
        for row in 0..SIMPLE_MATRIX_ROWS {
            matrix
                .multiply_channel_in_float(
                    &input_res,
                    SIMPLE_MATRIX_COLS,
                    &mut out_in[row..],
                    row,
                    SIMPLE_MATRIX_ROWS,
                    SIMPLE_MATRIX_FRAME_SIZE,
                )
                .expect("in_float");
        }
        let got_in = out_in.iter().map(|x| float2int16(*x)).collect::<Vec<_>>();
        for (index, (&g, &e)) in got_in.iter().zip(SIMPLE_EXPECTED.iter()).enumerate() {
            assert!(
                (i32::from(g) - i32::from(e)).abs() <= 1,
                "in_float mismatch at index {index}: got {g}, expected {e}"
            );
        }

        let mut out_out = [0f32; SIMPLE_MATRIX_ROWS * SIMPLE_MATRIX_FRAME_SIZE];
        for col in 0..SIMPLE_MATRIX_COLS {
            matrix
                .multiply_channel_out_float(
                    &input_res[col..],
                    col,
                    SIMPLE_MATRIX_COLS,
                    &mut out_out,
                    SIMPLE_MATRIX_ROWS,
                    SIMPLE_MATRIX_FRAME_SIZE,
                )
                .expect("out_float");
        }
        let got_out = out_out.iter().map(|x| float2int16(*x)).collect::<Vec<_>>();
        for (index, (&g, &e)) in got_out.iter().zip(SIMPLE_EXPECTED.iter()).enumerate() {
            assert!(
                (i32::from(g) - i32::from(e)).abs() <= 1,
                "out_float mismatch at index {index}: got {g}, expected {e}"
            );
        }
    }
}
