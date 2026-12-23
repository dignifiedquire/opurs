use opurs::{
    Channels, SampleRate,
    internals::{
        E_PROB_MODEL, ec_enc_bit_logp, ec_enc_done, ec_enc_icdf, ec_enc_init, ec_enc_uint,
        ec_laplace_encode, ec_tell,
    },
};
use opurs_tools::parity::{self, DecoderOp, DecoderPair, PacketPart, SampleFormat};
use proptest::prelude::*;

/// The range-coded postfilter parameters of a CELT frame.
#[derive(Clone, Debug)]
struct Postfilter {
    octave: u32,
    tapset: i32,
}

/// The header and the coarse energies of a CELT frame, followed by arbitrary bytes.
///
/// The decoder reads the fine pitch and the gain of the postfilter from the last bytes.
#[derive(Clone, Debug)]
struct LoudFrame {
    postfilter: Option<Postfilter>,
    is_transient: bool,
    is_intra: bool,
    /// The coarse energy steps of 6 dB, repeated until every band has one.
    energy_steps: Vec<i32>,
    bytes: Vec<u8>,
}

impl LoudFrame {
    /// Encodes the frame for `config` in the order in which the decoder reads it.
    fn encode(&self, config: u8, channels: Channels) -> Vec<u8> {
        let lm = usize::from(config & 3);
        let end_band = [13, 17, 19, 21][usize::from(config >> 2 & 3)];
        let mut data = self.bytes.clone();
        let mut enc = ec_enc_init(&mut data);
        let silence = 0;
        ec_enc_bit_logp(&mut enc, silence, 15);
        ec_enc_bit_logp(&mut enc, i32::from(self.postfilter.is_some()), 1);
        if let Some(postfilter) = &self.postfilter {
            ec_enc_uint(&mut enc, postfilter.octave, 6);
            ec_enc_icdf(&mut enc, postfilter.tapset, &[2, 1, 0], 2);
        }
        if lm > 0 {
            ec_enc_bit_logp(&mut enc, i32::from(self.is_transient), 3);
        }
        ec_enc_bit_logp(&mut enc, i32::from(self.is_intra), 3);
        let model = &E_PROB_MODEL[lm][usize::from(self.is_intra)];
        let mut steps = self.energy_steps.iter().copied().cycle();
        for band in 0..end_band {
            for _ in 0..channels as usize {
                let mut step = steps.next().expect("endless");
                let i = 2 * band.min(20);
                let (fs, decay) = (u32::from(model[i]) << 7, i32::from(model[i + 1]) << 6);
                ec_laplace_encode(&mut enc, &mut step, fs, decay);
            }
        }
        let used = ec_tell(&enc) as usize / 8 + 1;
        ec_enc_done(&mut enc);
        data[used..].copy_from_slice(&self.bytes[used..]);
        data
    }
}

/// A CELT packet of loud frames.
#[derive(Clone, Debug)]
struct LoudPacket {
    /// The CELT configuration of the TOC byte, 16 to 31.
    config: u8,
    channels: Channels,
    frames: Vec<LoudFrame>,
}

impl LoudPacket {
    fn encode(&self) -> Vec<u8> {
        let stereo = u8::from(self.channels == Channels::Stereo);
        let toc = self.config << 3 | stereo << 2;
        let frames: Vec<_> = self
            .frames
            .iter()
            .map(|frame| frame.encode(self.config, self.channels))
            .collect();
        let mut packet = match frames.as_slice() {
            // Code 2: two frames, and the length of the first.
            [first, _] => vec![toc | 2, u8::try_from(first.len()).expect("one byte")],
            _ => vec![toc],
        };
        packet.extend(frames.concat());
        packet
    }
}

fn channels() -> impl Strategy<Value = Channels> {
    prop_oneof![Just(Channels::Mono), Just(Channels::Stereo)]
}

fn loud_frame() -> impl Strategy<Value = LoudFrame> {
    let postfilter = (0..6u32, 0..3i32).prop_map(|(octave, tapset)| Postfilter { octave, tapset });
    (
        prop::option::of(postfilter),
        any::<bool>(),
        any::<bool>(),
        prop::collection::vec(prop_oneof![Just(0), -8..=32i32], 1..=42),
        prop::collection::vec(any::<u8>(), 100..=250),
    )
        .prop_map(
            |(postfilter, is_transient, is_intra, energy_steps, bytes)| LoudFrame {
                postfilter,
                is_transient,
                is_intra,
                energy_steps,
                bytes,
            },
        )
}

fn loud_packet() -> impl Strategy<Value = Vec<u8>> {
    let frames = prop::collection::vec(loud_frame(), 1..=2);
    (16..=31u8, channels(), frames).prop_map(|(config, channels, frames)| {
        LoudPacket {
            config,
            channels,
            frames,
        }
        .encode()
    })
}

/// Returns decodes of loud packets and of losses at `sample_rate`, after a complexity.
fn decoder_ops(sample_rate: SampleRate) -> impl Strategy<Value = Vec<DecoderOp>> {
    let format = prop_oneof![
        Just(SampleFormat::I16),
        Just(SampleFormat::I24),
        Just(SampleFormat::F32),
    ];
    let packet = prop_oneof![5 => loud_packet(), 1 => Just(Vec::new())];
    let decode = (packet, format, 1..=48u16).prop_map(move |(packet, format, units)| {
        let units = if packet.is_empty() { units } else { 48 };
        DecoderOp::Decode {
            packet,
            part: PacketPart::Audio,
            format,
            frame_size: units * (i32::from(sample_rate) / 400) as u16,
        }
    });
    let complexity = (0..=10i32).prop_map(DecoderOp::SetComplexity);
    (complexity, prop::collection::vec(decode, 1..=8))
        .prop_map(|(complexity, decodes)| [complexity].into_iter().chain(decodes).collect())
}

fn scenario() -> impl Strategy<Value = (SampleRate, Vec<DecoderOp>)> {
    prop::sample::select(vec![
        SampleRate::Hz8000,
        SampleRate::Hz12000,
        SampleRate::Hz16000,
        SampleRate::Hz24000,
        SampleRate::Hz48000,
        #[cfg(feature = "qext")]
        SampleRate::Hz96000,
    ])
    .prop_flat_map(|sample_rate| (Just(sample_rate), decoder_ops(sample_rate)))
}

proptest! {
    // Only crafted packets contain such energies. The float decoder does not saturate them.
    #[test]
    fn extreme_band_energies_decode_like_c(
        (sample_rate, ops) in scenario(),
        channels in channels(),
        level in prop::sample::select(parity::arch_levels()),
    ) {
        parity::set_arch_cap(level);
        let mut pair = DecoderPair::new(sample_rate, channels).expect("valid decoder");
        for (index, op) in ops.iter().enumerate() {
            let result = pair.apply(op);
            prop_assert!(result.is_ok(), "op {index} {op:?}: {result:?}");
        }
    }
}
