//! Draws the controls of encoders and decoders.

use libfuzzer_sys::arbitrary::{Result, Unstructured};
use libopus_sys::{
    MODE_CELT_ONLY, MODE_HYBRID, MODE_SILK_ONLY, OPUS_APPLICATION_AUDIO,
    OPUS_APPLICATION_RESTRICTED_CELT, OPUS_APPLICATION_RESTRICTED_LOWDELAY,
    OPUS_APPLICATION_RESTRICTED_SILK, OPUS_APPLICATION_VOIP, OPUS_AUTO, OPUS_BITRATE_MAX,
    OPUS_FRAMESIZE_120_MS, OPUS_FRAMESIZE_ARG, OPUS_SIGNAL_MUSIC, OPUS_SIGNAL_VOICE,
};
#[cfg(feature = "dnn")]
use opurs::{Float, dred::Processing};
use opurs_tools::parity::{DecoderOp, EncoderControl};

#[cfg(feature = "dnn")]
use crate::{draw_sample_format, sample_rates};

/// The largest `max_dred_samples` and `dred_offset` C takes as an `opus_int32`.
#[cfg(feature = "dnn")]
const C_INT_MAX: usize = i32::MAX as usize;
/// The highest kind that `draw_encoder_control` draws, one more with DRED and with QEXT.
const LAST_ENCODER_CONTROL: u8 = 16 + cfg!(feature = "dnn") as u8 + cfg!(feature = "qext") as u8;

/// Returns an encoder control, some with an invalid value.
pub fn draw_encoder_control(u: &mut Unstructured<'_>) -> Result<EncoderControl> {
    let kind = u.int_in_range(0..=LAST_ENCODER_CONTROL)?;
    #[cfg(feature = "qext")]
    if kind == LAST_ENCODER_CONTROL {
        return Ok(EncoderControl::Qext(draw_flag(u)?));
    }
    let control = match kind {
        0 => EncoderControl::Bitrate(match u.int_in_range(0..=4)? {
            0 => OPUS_AUTO,
            1 => OPUS_BITRATE_MAX,
            2 => u.int_in_range(-10..=0)?,
            3 => u.int_in_range(500..=2_000_000)?,
            _ => u.int_in_range(1..=i32::MAX)?,
        }),
        1 => EncoderControl::Complexity(u.int_in_range(-1..=11)?),
        2 => EncoderControl::Vbr(draw_flag(u)?),
        3 => EncoderControl::VbrConstraint(draw_flag(u)?),
        4 => EncoderControl::InbandFec(u.int_in_range(-1..=3)?),
        5 => EncoderControl::PacketLossPerc(u.int_in_range(-1..=101)?),
        6 => EncoderControl::Dtx(draw_flag(u)?),
        7 => EncoderControl::Application(*u.choose(&[
            OPUS_APPLICATION_VOIP,
            OPUS_APPLICATION_AUDIO,
            OPUS_APPLICATION_RESTRICTED_LOWDELAY,
            OPUS_APPLICATION_RESTRICTED_SILK,
            OPUS_APPLICATION_RESTRICTED_CELT,
            0,
        ])?),
        8 => EncoderControl::Signal(*u.choose(&[
            OPUS_AUTO,
            OPUS_SIGNAL_VOICE,
            OPUS_SIGNAL_MUSIC,
            0,
        ])?),
        9 => EncoderControl::Bandwidth(if u.arbitrary()? {
            OPUS_AUTO
        } else {
            u.int_in_range(1100..=1106)?
        }),
        10 => EncoderControl::MaxBandwidth(u.int_in_range(1100..=1106)?),
        11 => EncoderControl::ForceChannels(if u.arbitrary()? {
            OPUS_AUTO
        } else {
            u.int_in_range(-1..=3)?
        }),
        12 => EncoderControl::LsbDepth(u.int_in_range(7..=25)?),
        13 => EncoderControl::ExpertFrameDuration(
            u.int_in_range(OPUS_FRAMESIZE_ARG - 1..=OPUS_FRAMESIZE_120_MS + 1)?,
        ),
        14 => EncoderControl::PredictionDisabled(draw_flag(u)?),
        15 => EncoderControl::PhaseInversionDisabled(draw_flag(u)?),
        #[cfg(feature = "dnn")]
        17 => EncoderControl::DredDuration(u.int_in_range(-1..=105)?),
        _ => EncoderControl::ForceMode(*u.choose(&[
            OPUS_AUTO,
            MODE_SILK_ONLY,
            MODE_HYBRID,
            MODE_CELT_ONLY,
            999,
        ])?),
    };
    Ok(control)
}

/// Returns a decoder control or a reset, some with an invalid value.
pub fn draw_decoder_control(u: &mut Unstructured<'_>) -> Result<DecoderOp> {
    let control = match u.int_in_range(0..=5)? {
        0 => DecoderOp::SetGain(u.int_in_range(-40_000..=40_000)?),
        1 => DecoderOp::SetComplexity(u.int_in_range(-1..=11)?),
        2 => DecoderOp::SetPhaseInversionDisabled(draw_flag(u)?),
        3 => DecoderOp::SetIgnoreExtensions(draw_flag(u)?),
        #[cfg(feature = "dnn")]
        4 => DecoderOp::SetOsceBwe(draw_flag(u)?),
        _ => DecoderOp::Reset,
    };
    Ok(control)
}

/// Returns an operation on the DRED data of `packet`: a parse for a `kind` of 0 or 1, the
/// processing for 2, and a decode for any other.
///
/// `unit` is the number of samples in 2.5 ms.
#[cfg(feature = "dnn")]
pub fn draw_dred_op(
    u: &mut Unstructured<'_>,
    kind: u8,
    packet: &[u8],
    unit: u16,
) -> Result<DecoderOp> {
    Ok(match kind {
        0 | 1 => DecoderOp::DredParse {
            packet: packet.to_vec(),
            max_dred_samples: draw_dred_samples(u)?,
            sampling_rate: *u.choose(&sample_rates::<Float>())?,
            processing: if u.arbitrary()? {
                Processing::Deferred
            } else {
                Processing::Now
            },
        },
        2 => DecoderOp::DredProcess,
        _ => DecoderOp::DredDecode {
            dred_offset: draw_dred_samples(u)?,
            format: draw_sample_format(u)?,
            frame_size: u.int_in_range(1..=48)? * unit,
        },
    })
}

/// Returns a number of samples that is mostly in the range of DRED.
#[cfg(feature = "dnn")]
fn draw_dred_samples(u: &mut Unstructured<'_>) -> Result<usize> {
    if u.ratio(1, 8)? {
        u.int_in_range(0..=C_INT_MAX)
    } else {
        u.int_in_range(0..=200_000)
    }
}

/// Returns a 0/1 control value, or one of the invalid values next to them.
pub fn draw_flag(u: &mut Unstructured<'_>) -> Result<i32> {
    u.int_in_range(-1..=2)
}
