//! DRED encoder: extracts features, encodes them to RDOVAE latents and writes the DRED data.
// Upstream C: `dnn/dred_encoder.c`, `dnn/dred_encoder.h`

use alloc::{sync::Arc, vec, vec::Vec};

use super::{
    config::*,
    quantizer::compute_quantizer,
    rdovae_enc::{RdovaeEnc, RdovaeEncState},
    stats::*,
};
use crate::{
    arch::Arch,
    celt::{
        float_cast::float2int16,
        math::VERY_SMALL,
        range_coder::{RangeCoder, RangeCoderSnapshot},
    },
    dnn::{features::FeatureExtractor, layers::*, pitchdnn::PitchDnn, weights::WeightArray},
    float,
};

const RESAMPLING_ORDER: usize = 8;
#[cfg(feature = "qext")]
const MAX_DOWNMIX_BUFFER: usize = 1920 * 2;
#[cfg(not(feature = "qext"))]
const MAX_DOWNMIX_BUFFER: usize = 960 * 2;

/// Full DRED encoder state.
// Upstream C: dnn/dred_encoder.h:DREDEnc
#[derive(Clone, derive_more::Debug)]
pub struct DredEncoder {
    #[debug(skip)]
    pub model: Arc<RdovaeEnc>,
    pub lpcnet_enc_state: FeatureExtractor,
    pub rdovae_enc: RdovaeEncState,
    pub loaded: bool,
    pub fs: u32,
    pub channels: usize,

    // Fields that get reset (DREDENC_RESET_START)
    #[debug(skip)]
    pub input_buffer: Vec<f32>,
    pub input_buffer_fill: usize,
    pub dred_offset: i32,
    pub latent_offset: usize,
    pub last_extra_dred_offset: usize,
    #[debug(skip)]
    pub latents_buffer: Vec<f32>,
    pub latents_buffer_fill: usize,
    #[debug(skip)]
    pub state_buffer: Vec<f32>,
    #[debug(skip)]
    pub resample_mem: Vec<f32>,
}

impl DredEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            model: Arc::default(),
            lpcnet_enc_state: FeatureExtractor::new(),
            rdovae_enc: RdovaeEncState::new(),
            loaded: false,
            fs: 48000,
            channels: 1,
            input_buffer: vec![0.0; 2 * DRED_DFRAME_SIZE],
            input_buffer_fill: 0,
            dred_offset: 0,
            latent_offset: 0,
            last_extra_dred_offset: 0,
            latents_buffer: vec![0.0; DRED_MAX_FRAMES * DRED_LATENT_DIM],
            latents_buffer_fill: 0,
            state_buffer: vec![0.0; DRED_MAX_FRAMES * DRED_STATE_DIM],
            resample_mem: vec![0.0; RESAMPLING_ORDER + 1],
        }
    }

    /// Replaces the RDOVAE encoder and PitchDNN models, and keeps the encoder state.
    ///
    /// Keeps the models too if `arrays` lacks one of them.
    // Upstream C: dnn/dred_encoder.c:dred_encoder_load_model
    pub fn load_model(&mut self, arrays: &[WeightArray]) -> bool {
        let (Some(model), Some(pitchdnn)) = (
            RdovaeEnc::from_weights(arrays),
            PitchDnn::from_weights(arrays),
        ) else {
            return false;
        };
        self.model = Arc::new(model);
        self.lpcnet_enc_state.pitchdnn.model = Arc::new(pitchdnn);
        self.loaded = true;
        true
    }

    /// Installs the shared built-in models, as [`Self::load_model`] does for parsed arrays.
    #[cfg(feature = "builtin-weights")]
    pub fn load_builtin(&mut self) -> bool {
        let (Some(model), Some(pitchdnn)) = (RdovaeEnc::builtin(), PitchDnn::builtin()) else {
            return false;
        };
        self.model = model;
        self.lpcnet_enc_state.pitchdnn.model = pitchdnn;
        self.loaded = true;
        true
    }

    /// Clears the encoder state, and keeps the models.
    ///
    /// Upstream replaces PitchDNN by its built-in model, or clears it in a `USE_WEIGHTS_FILE` build.
    // Upstream C: dnn/dred_encoder.c:dred_encoder_reset
    pub fn reset(&mut self) {
        self.input_buffer.fill(0.0);
        self.input_buffer_fill = DRED_SILK_ENCODER_DELAY;
        self.dred_offset = 0;
        self.latent_offset = 0;
        self.last_extra_dred_offset = 0;
        self.latents_buffer.fill(0.0);
        self.latents_buffer_fill = 0;
        self.state_buffer.fill(0.0);
        self.resample_mem.fill(0.0);
        self.lpcnet_enc_state.reset();
        self.rdovae_enc = RdovaeEncState::new();
    }

    /// Initializes the encoder for the given sample rate and channels.
    // Upstream C: dnn/dred_encoder.c:dred_encoder_init
    pub fn init(&mut self, fs: u32, channels: usize) {
        self.fs = fs;
        self.channels = channels;
        self.loaded = false;
        #[cfg(feature = "builtin-weights")]
        self.load_builtin();
        self.reset();
    }

    /// Extracts the features of two frames, and encodes them into a latent vector.
    // Upstream C: dnn/dred_encoder.c:dred_process_frame
    fn process_frame(&mut self, arch: Arch) {
        debug_assert!(self.loaded, "libopus: assert(enc->loaded) called");
        let mut feature_buffer = [0.0f32; 2 * 36];
        let mut input_buffer = [0.0f32; 2 * DRED_NUM_FEATURES];

        // Shift latents and state buffers
        self.latents_buffer
            .copy_within(..((DRED_MAX_FRAMES - 1) * DRED_LATENT_DIM), DRED_LATENT_DIM);
        self.state_buffer
            .copy_within(..((DRED_MAX_FRAMES - 1) * DRED_STATE_DIM), DRED_STATE_DIM);

        // Calculate LPCNet features for two frames
        self.lpcnet_enc_state.extract(
            &self.input_buffer[..DRED_FRAME_SIZE],
            &mut feature_buffer,
            arch,
        );
        self.lpcnet_enc_state.extract(
            &self.input_buffer[DRED_FRAME_SIZE..2 * DRED_FRAME_SIZE],
            &mut feature_buffer[36..],
            arch,
        );

        // Prepare input (discard LPC coefficients, keep first 20 features)
        input_buffer[..DRED_NUM_FEATURES].copy_from_slice(&feature_buffer[..DRED_NUM_FEATURES]);
        input_buffer[DRED_NUM_FEATURES..2 * DRED_NUM_FEATURES]
            .copy_from_slice(&feature_buffer[36..36 + DRED_NUM_FEATURES]);

        // Run RDOVAE encoder
        self.rdovae_enc.encode_dframe(
            &self.model,
            &mut self.latents_buffer[..DRED_LATENT_DIM],
            &mut self.state_buffer[..DRED_STATE_DIM],
            &input_buffer,
            arch,
        );
        self.latents_buffer_fill = (self.latents_buffer_fill + 1).min(DRED_NUM_REDUNDANCY_FRAMES);
    }

    /// Computes latents from PCM audio.
    // Upstream C: dnn/dred_encoder.c:dred_compute_latents
    pub fn compute_latents(
        &mut self,
        pcm: &[f32],
        frame_size: usize,
        extra_delay: usize,
        arch: Arch,
    ) {
        debug_assert!(self.loaded, "libopus: assert(enc->loaded) called");
        let frame_size16k = frame_size * 16000 / self.fs as usize;
        let curr_offset16k =
            40 + (extra_delay * 16000 / self.fs as usize) as i32 - self.input_buffer_fill as i32;
        self.dred_offset = float::floorf((curr_offset16k as f32 + 20.0) / 40.0) as i32;
        self.latent_offset = 0;

        let mut remaining16k = frame_size16k;
        let mut pcm_offset = 0;
        while remaining16k > 0 {
            let process_size16k = remaining16k.min(2 * DRED_FRAME_SIZE);
            let process_size = process_size16k * self.fs as usize / 16000;
            let fill = self.input_buffer_fill;
            convert_to_16k(
                self.fs,
                self.channels,
                &mut self.resample_mem,
                &pcm[pcm_offset..],
                process_size,
                &mut self.input_buffer[fill..],
                process_size16k,
            );
            self.input_buffer_fill += process_size16k;
            if self.input_buffer_fill >= 2 * DRED_FRAME_SIZE {
                self.process_frame(arch);
                self.input_buffer_fill -= 2 * DRED_FRAME_SIZE;
                let fill = self.input_buffer_fill;
                self.input_buffer
                    .copy_within(2 * DRED_FRAME_SIZE..2 * DRED_FRAME_SIZE + fill, 0);
                // The ideal offset is 15 ms, 6 units of 2.5 ms, because it is the look-ahead of the
                // vocoder.
                if self.dred_offset < 6 {
                    self.dred_offset += 8;
                } else {
                    self.latent_offset += 1;
                }
            }
            pcm_offset += process_size * self.channels;
            remaining16k -= process_size16k;
        }
    }

    /// Encodes the DRED data into `buf`, and returns the number of bytes written.
    ///
    /// Returns 0 if it has not been able to code one chunk, or if no chunk has
    /// voice. A single chunk of voice before skipped silence is not coded either.
    // Upstream C: dnn/dred_encoder.c:dred_encode_silk_frame
    pub fn encode_payload(
        &mut self,
        buf: &mut [u8],
        max_chunks: usize,
        max_bytes: usize,
        q0: usize,
        dq: usize,
        qmax: usize,
        activity_mem: &[u8],
        arch: Arch,
    ) -> usize {
        let mut latent_offset = self.latent_offset;
        let mut extra_dred_offset = 0;
        let mut delayed_dred = false;

        // When speech resumes, the packet itself holds the new audio, so DRED starts as
        // many latents back as the last call skipped.
        if activity_mem[0] != 0 && self.last_extra_dred_offset > 0 {
            latent_offset = self.last_extra_dred_offset;
            delayed_dred = true;
            self.last_extra_dred_offset = 0;
        }
        while latent_offset + 1 < self.latents_buffer_fill
            && !is_voice_active(activity_mem, latent_offset)
        {
            latent_offset += 1;
            extra_dred_offset += 1;
        }
        if !delayed_dred {
            self.last_extra_dred_offset = extra_dred_offset;
        }

        // Entropy coding
        let mut ec_encoder = RangeCoder::new_encoder(&mut buf[..max_bytes]);
        ec_encoder.encode_uint(q0 as u32, 16);
        ec_encoder.encode_uint(dq as u32, 8);
        let total_offset = 16 - (self.dred_offset - extra_dred_offset as i32 * 8);
        debug_assert!(total_offset >= 0);
        if total_offset > 31 {
            ec_encoder.encode_uint(1, 2);
            ec_encoder.encode_uint((total_offset >> 5) as u32, 256);
            ec_encoder.encode_uint((total_offset & 31) as u32, 32);
        } else {
            ec_encoder.encode_uint(0, 2);
            ec_encoder.encode_uint(total_offset as u32, 32);
        }

        // Encode qmax
        debug_assert!(qmax >= q0);
        if q0 < 14 && dq > 0 {
            // A caller that wants the same quantizer for every latent sets `dq` to 0 instead.
            debug_assert!(qmax > q0);
            let nvals = (15 - (q0 + 1)) as u32;
            if qmax >= 15 {
                ec_encoder.encode(0, nvals, 2 * nvals);
            } else {
                let s = nvals + (qmax - (q0 + 1)) as u32;
                ec_encoder.encode(s, s + 1, 2 * nvals);
            }
        }

        // Encode initial state
        let state_qoffset = q0 * DRED_STATE_DIM;
        encode_latents(
            &mut ec_encoder,
            &self.state_buffer[latent_offset * DRED_STATE_DIM..],
            &DRED_STATE_QUANT_SCALES_Q8[state_qoffset..],
            &DRED_STATE_DEAD_ZONE_Q8[state_qoffset..],
            &DRED_STATE_R_Q8[state_qoffset..],
            &DRED_STATE_P0_Q8[state_qoffset..],
            DRED_STATE_DIM,
            arch,
        );
        if ec_encoder.tell() > 8 * max_bytes as i32 {
            return 0;
        }

        let mut ec_bak: RangeCoderSnapshot = ec_encoder.snapshot();
        let mut prev_active = false;
        let mut dred_encoded = 0;
        let limit =
            (2 * max_chunks as i32).min(self.latents_buffer_fill as i32 - latent_offset as i32);
        let mut i = 0usize;
        while (i as i32) < limit {
            let q_level = compute_quantizer(q0, dq, qmax, i / 2);
            let offset = q_level * DRED_LATENT_DIM;
            encode_latents(
                &mut ec_encoder,
                &self.latents_buffer[(i + latent_offset) * DRED_LATENT_DIM..],
                &DRED_LATENT_QUANT_SCALES_Q8[offset..],
                &DRED_LATENT_DEAD_ZONE_Q8[offset..],
                &DRED_LATENT_R_Q8[offset..],
                &DRED_LATENT_P0_Q8[offset..],
                DRED_LATENT_DIM,
                arch,
            );
            if ec_encoder.tell() > 8 * max_bytes as i32 {
                if i == 0 {
                    return 0;
                }
                break;
            }
            let active = is_voice_active(activity_mem, i + latent_offset);
            if active || prev_active {
                ec_bak = ec_encoder.snapshot();
                dred_encoded = i + 2;
            }
            prev_active = active;
            i += 2;
        }

        if dred_encoded == 0 || (dred_encoded <= 2 && extra_dred_offset > 0) {
            return 0;
        }
        ec_encoder.restore(ec_bak);

        let ec_buffer_fill = ((ec_encoder.tell() + 7) / 8) as usize;
        ec_encoder.shrink(ec_buffer_fill);
        ec_encoder.finish();
        ec_buffer_fill
    }
}

impl Default for DredEncoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Filters `x[..len]` in place with a direct-form II transposed filter.
// Upstream C: dnn/dred_encoder.c:filter_df2t
fn filter_df2t(
    x: &mut [f32],
    len: usize,
    b0: f32,
    b: &[f32],
    a: &[f32],
    order: usize,
    mem: &mut [f32],
) {
    for x_i in &mut x[..len] {
        let xi = *x_i;
        let yi = xi * b0 + mem[0];
        let nyi = -yi;
        for j in 0..order {
            mem[j] = mem[j + 1] + b[j] * xi + a[j] * nyi;
        }
        *x_i = yi;
    }
}

/// Converts audio from the encoder sample rate to mono at 16 kHz, in the range of `i16`.
// Upstream C: dnn/dred_encoder.c:dred_convert_to_16k
#[allow(clippy::excessive_precision, reason = "keeps the C literals")]
#[inline(never)]
// Out of line, as in C, so the feature analysis does not carry its buffer.
fn convert_to_16k(
    fs: u32,
    channels: usize,
    resample_mem: &mut [f32],
    input: &[f32],
    in_len: usize,
    output: &mut [f32],
    out_len: usize,
) {
    let up = match fs {
        8000 => 2,
        12000 => 4,
        16000 => 1,
        24000 => 2,
        48000 => 1,
        #[cfg(feature = "qext")]
        96000 => 1,
        _ => {
            debug_assert!(false, "Unsupported sample rate");
            1
        }
    };

    let mut downmix = [0.0f32; MAX_DOWNMIX_BUFFER];
    if channels == 1 {
        for i in 0..in_len {
            downmix[up * i] = up as f32 * f32::from(float2int16(input[i])) + VERY_SMALL;
        }
    } else {
        for i in 0..in_len {
            let mix = 0.5 * (input[2 * i] + input[2 * i + 1]);
            downmix[up * i] = up as f32 * f32::from(float2int16(mix)) + VERY_SMALL;
        }
    }

    if fs == 16000 {
        output[..out_len].copy_from_slice(&downmix[..out_len]);
    } else if fs == 48000 || fs == 24000 {
        // ellip(7, .2, 70, 7750/24000)
        const FILTER_B: [f32; 8] = [
            0.005873358047,
            0.012980854831,
            0.014531340042,
            0.014531340042,
            0.012980854831,
            0.005873358047,
            0.004523418224,
            0.0,
        ];
        const FILTER_A: [f32; 8] = [
            -3.878718597768,
            7.748834257468,
            -9.653651699533,
            8.007342726666,
            -4.379450178552,
            1.463182111810,
            -0.231720677804,
            0.0,
        ];
        let b0 = 0.004523418224f32;
        filter_df2t(
            &mut downmix,
            up * in_len,
            b0,
            &FILTER_B,
            &FILTER_A,
            RESAMPLING_ORDER,
            resample_mem,
        );
        for i in 0..out_len {
            output[i] = downmix[3 * i];
        }
    } else if fs == 12000 {
        const FILTER_B: [f32; 8] = [
            -0.001017101081,
            0.003673127243,
            0.001009165267,
            0.001009165267,
            0.003673127243,
            -0.001017101081,
            0.002033596776,
            0.0,
        ];
        const FILTER_A: [f32; 8] = [
            -4.930414411612,
            11.291643096504,
            -15.322037343815,
            13.216403930898,
            -7.220409219553,
            2.310550142771,
            -0.334338618782,
            0.0,
        ];
        let b0 = 0.002033596776f32;
        filter_df2t(
            &mut downmix,
            up * in_len,
            b0,
            &FILTER_B,
            &FILTER_A,
            RESAMPLING_ORDER,
            resample_mem,
        );
        for i in 0..out_len {
            output[i] = downmix[3 * i];
        }
    } else if fs == 8000 {
        const FILTER_B: [f32; 8] = [
            0.081670120929,
            0.180401598565,
            0.259391051971,
            0.259391051971,
            0.180401598565,
            0.081670120929,
            0.020109185709,
            0.0,
        ];
        const FILTER_A: [f32; 8] = [
            -1.393651933659,
            2.609789872676,
            -2.403541968806,
            2.056814957331,
            -1.148908574570,
            0.473001413788,
            -0.110359852412,
            0.0,
        ];
        let b0 = 0.020109185709f32;
        output[..out_len].copy_from_slice(&downmix[..out_len]);
        filter_df2t(
            output,
            out_len,
            b0,
            &FILTER_B,
            &FILTER_A,
            RESAMPLING_ORDER,
            resample_mem,
        );
    } else if fs == 96000 {
        const FILTER_B: [f32; 8] = [
            -0.002160290245,
            0.002887088080,
            -0.001214921271,
            -0.001214921271,
            0.002887088080,
            -0.002160290245,
            0.000880286074,
            0.0,
        ];
        const FILTER_A: [f32; 8] = [
            -5.813483928050,
            14.932091805554,
            -21.900933283269,
            19.774128964756,
            -10.978028462771,
            3.467650469467,
            -0.480641240411,
            0.0,
        ];
        let b0 = 0.000880286074f32;
        filter_df2t(
            &mut downmix,
            up * in_len,
            b0,
            &FILTER_B,
            &FILTER_A,
            RESAMPLING_ORDER,
            resample_mem,
        );
        for i in 0..out_len {
            output[i] = downmix[6 * i];
        }
    }
}

/// Encodes latents using Laplace coding.
// Upstream C: dnn/dred_encoder.c:dred_encode_latents
fn encode_latents(
    ec: &mut RangeCoder<'_>,
    x: &[f32],
    scale: &[u8],
    dzone: &[u8],
    r: &[u8],
    p0: &[u8],
    dim: usize,
    arch: Arch,
) {
    let eps = 0.1f32;
    // Callers code either latents or the initial state.
    const MAX_DIM: usize = if DRED_LATENT_DIM > DRED_STATE_DIM {
        DRED_LATENT_DIM
    } else {
        DRED_STATE_DIM
    };
    let mut xq = [0.0f32; MAX_DIM];
    let xq = &mut xq[..dim];
    let mut deadzone = [0.0f32; MAX_DIM];
    let deadzone = &mut deadzone[..dim];

    for i in 0..dim {
        let delta = f32::from(dzone[i]) * (1.0 / 256.0);
        xq[i] = x[i] * f32::from(scale[i]) * (1.0 / 256.0);
        deadzone[i] = xq[i] / (delta + eps);
    }
    compute_activation(deadzone, Activation::Tanh, arch);
    for i in 0..dim {
        let delta = f32::from(dzone[i]) * (1.0 / 256.0);
        xq[i] -= delta * deadzone[i];
    }
    let mut q = [0i32; MAX_DIM];
    for i in 0..dim {
        q[i] = float::floorf(0.5 + xq[i]) as i32;
    }
    for i in 0..dim {
        if r[i] == 0 || p0[i] == 255 {
            q[i] = 0;
        } else {
            ec.encode_laplace_p0(q[i], u16::from(p0[i]) << 7, u16::from(r[i]) << 7);
        }
    }
}

/// Returns whether voice is active in the 40 ms that the latent at `offset` covers.
///
/// `activity_mem` has an entry for every 2.5 ms, from the newest to the oldest,
/// and latents are 20 ms apart.
// Upstream C: dnn/dred_encoder.c:dred_voice_active
fn is_voice_active(activity_mem: &[u8], offset: usize) -> bool {
    (0..16).any(|i| activity_mem.get(8 * offset + i) == Some(&1))
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "qext")]
    use alloc::vec;

    #[cfg(feature = "qext")]
    use super::{RESAMPLING_ORDER, convert_to_16k};

    #[cfg(feature = "qext")]
    #[test]
    fn dred_convert_to_16k_supports_96k_qext() {
        let in_len = 960usize;
        let out_len = 160usize;
        let input = vec![0.125f32; in_len];
        let mut output = vec![0.0f32; out_len];
        let mut mem = vec![0.0f32; RESAMPLING_ORDER + 1];

        convert_to_16k(96000, 1, &mut mem, &input, in_len, &mut output, out_len);
        assert!(output.iter().all(|v| v.is_finite()));
    }
}
