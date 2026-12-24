use opurs::{
    Error,
    internals::ExtensionData,
    packet::{Packet, SoftClip},
};
use opurs_tools::parity::{self, Divergence, PadMode, RepacketizerOp, RepacketizerPair};
use proptest::{collection::vec, prelude::*, sample::Index, test_runner::TestCaseError};

/// The end of a generated packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Delimiter {
    BufferEnd,
    /// A size field for the last frame, as every stream but the last of a multistream packet has.
    LastFrameSize,
}

/// The frame count code of a generated packet.
#[derive(Clone, Copy, Debug)]
enum Code {
    /// Code 0, one frame.
    Single,
    /// Code 1, two frames of equal size.
    EqualPair,
    /// Code 2, two frames of any sizes.
    Pair,
    /// Code 3 with frames of equal size.
    Equal,
    /// Code 3 with frames of any sizes.
    Varied,
}

#[derive(Clone, Copy, Debug)]
enum Damage {
    None,
    Truncate(Index),
    Flip(Index, u8),
}

#[derive(Clone, Debug)]
struct PacketSpec {
    /// The configuration and stereo bits of the TOC byte.
    config: u8,
    code: Code,
    frames: Vec<Vec<u8>>,
    /// The padding of a code 3 packet, if it signals padding.
    padding: Option<Vec<u8>>,
    damage: Damage,
}

/// Appends a frame size as RFC 6716 section 3.2.1 encodes it.
fn encode_size(size: usize, packet: &mut Vec<u8>) {
    if size < 252 {
        packet.push(size as u8);
    } else {
        let first = 252 + (size & 3);
        packet.push(first as u8);
        packet.push(((size - first) >> 2) as u8);
    }
}

/// Appends a length as runs of 255, each worth `run`, and a smaller final byte.
fn encode_lacing_length(mut len: usize, run: usize, packet: &mut Vec<u8>) {
    while len >= run {
        packet.push(255);
        len -= run;
    }
    packet.push(len as u8);
}

fn build(spec: &PacketSpec, delimiter: Delimiter) -> Vec<u8> {
    let count = match spec.code {
        Code::Single => 1,
        Code::EqualPair | Code::Pair => 2,
        Code::Equal | Code::Varied => spec.frames.len(),
    };
    let mut frames = spec.frames.clone();
    frames.resize(count, Vec::new());
    if matches!(spec.code, Code::EqualPair | Code::Equal) {
        let len = frames[0].len();
        for frame in &mut frames {
            frame.resize(len, 0);
        }
    }
    let code_bits = match spec.code {
        Code::Single => 0,
        Code::EqualPair => 1,
        Code::Pair => 2,
        Code::Equal | Code::Varied => 3,
    };
    let mut packet = vec![spec.config << 2 | code_bits];
    let mut padding = None;
    match spec.code {
        Code::Single | Code::EqualPair => {}
        Code::Pair => encode_size(frames[0].len(), &mut packet),
        Code::Equal | Code::Varied => {
            let varied = matches!(spec.code, Code::Varied);
            let mut count_byte = count as u8;
            if varied {
                count_byte |= 0x80;
            }
            if spec.padding.is_some() {
                count_byte |= 0x40;
            }
            packet.push(count_byte);
            if let Some(bytes) = &spec.padding {
                encode_lacing_length(bytes.len(), 254, &mut packet);
                padding = Some(bytes);
            }
            if varied {
                for frame in &frames[..count - 1] {
                    encode_size(frame.len(), &mut packet);
                }
            }
        }
    }
    if delimiter == Delimiter::LastFrameSize {
        encode_size(frames[count - 1].len(), &mut packet);
    }
    for frame in &frames {
        packet.extend_from_slice(frame);
    }
    if let Some(bytes) = padding {
        packet.extend_from_slice(bytes);
    }
    match spec.damage {
        Damage::None => {}
        Damage::Truncate(at) => packet.truncate(at.index(packet.len() + 1)),
        Damage::Flip(at, mask) => {
            let at = at.index(packet.len());
            packet[at] ^= mask;
        }
    }
    packet
}

fn frame() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        6 => 0usize..=24,
        3 => 0usize..=300,
        1 => 248usize..=260,
        1 => 1270usize..=1276,
    ]
    .prop_flat_map(|len| vec(any::<u8>(), len))
}

fn frames() -> impl Strategy<Value = Vec<Vec<u8>>> {
    prop_oneof![
        4 => vec(frame(), 1..=6),
        1 => vec(vec(any::<u8>(), 0..=8), 1..=48),
    ]
}

/// Generates a single element of a padding extension block.
fn extension_element() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        (0u8..=2, any::<u8>()).prop_map(|(id, increment)| vec![id << 1 | 1, increment]),
        (0u8..=2).prop_map(|id| vec![id << 1]),
        (3u8..=31).prop_map(|id| vec![id << 1]),
        (3u8..=31, any::<u8>()).prop_map(|(id, byte)| vec![id << 1 | 1, byte]),
        (32u8..=127, vec(any::<u8>(), 0..=300)).prop_map(|(id, data)| {
            let mut element = vec![id << 1 | 1];
            encode_lacing_length(data.len(), 255, &mut element);
            element.extend(data);
            element
        }),
        (32u8..=127, vec(any::<u8>(), 0..=20)).prop_map(|(id, data)| {
            let mut element = vec![id << 1];
            element.extend(data);
            element
        }),
    ]
}

fn padding_contents() -> impl Strategy<Value = Option<Vec<u8>>> {
    prop_oneof![
        3 => Just(None),
        2 => vec(any::<u8>(), 0..=32).prop_map(Some),
        3 => vec(extension_element(), 0..=8).prop_map(|elements| Some(elements.concat())),
        1 => vec(any::<u8>(), 250..=520).prop_map(Some),
    ]
}

fn code() -> impl Strategy<Value = Code> {
    prop_oneof![
        Just(Code::Single),
        Just(Code::EqualPair),
        Just(Code::Pair),
        Just(Code::Equal),
        Just(Code::Varied),
    ]
}

fn damage() -> impl Strategy<Value = Damage> {
    prop_oneof![
        6 => Just(Damage::None),
        1 => any::<Index>().prop_map(Damage::Truncate),
        1 => (any::<Index>(), 1u8..=255).prop_map(|(at, mask)| Damage::Flip(at, mask)),
    ]
}

fn packet_spec(config: impl Strategy<Value = u8>) -> impl Strategy<Value = PacketSpec> {
    (config, code(), frames(), padding_contents(), damage()).prop_map(
        |(config, code, frames, padding, damage)| PacketSpec {
            config,
            code,
            frames,
            padding,
            damage,
        },
    )
}

fn packet() -> impl Strategy<Value = Vec<u8>> {
    let delimiter = prop_oneof![
        4 => Just(Delimiter::BufferEnd),
        1 => Just(Delimiter::LastFrameSize),
    ];
    (packet_spec(0u8..64), delimiter).prop_map(|(spec, delimiter)| build(&spec, delimiter))
}

/// A multistream packet and the stream count given to the multistream functions.
fn multistream_packet() -> impl Strategy<Value = (Vec<u8>, usize)> {
    (vec(packet_spec(0u8..64), 1..=4), -1i32..=1).prop_map(|(specs, miscount)| {
        let last = specs.len() - 1;
        let packet = specs
            .iter()
            .enumerate()
            .flat_map(|(index, spec)| {
                let delimiter = if index == last {
                    Delimiter::BufferEnd
                } else {
                    Delimiter::LastFrameSize
                };
                build(spec, delimiter)
            })
            .collect();
        let streams = specs.len() as i32;
        let streams = if miscount == 0 || streams + miscount < 1 {
            streams
        } else {
            streams + miscount
        };
        (packet, streams as usize)
    })
}

fn extensions() -> impl Strategy<Value = Vec<ExtensionData>> {
    let id = prop_oneof![8 => 3u8..=127, 1 => 0u8..=2, 1 => 128u8..=200];
    let frame = prop_oneof![8 => 0usize..=5, 1 => 0usize..=49];
    let data = prop_oneof![4 => vec(any::<u8>(), 0..=4), 1 => vec(any::<u8>(), 0..=300)];
    vec(
        (id, frame, data).prop_map(|(id, frame, data)| ExtensionData { id, frame, data }),
        0..=6,
    )
}

fn pad_mode() -> impl Strategy<Value = PadMode> {
    prop_oneof![Just(PadMode::Fill), Just(PadMode::Extensions)]
}

fn max_len() -> impl Strategy<Value = u16> {
    prop_oneof![
        1 => 0u16..=16,
        2 => 16u16..=400,
        3 => Just(u16::MAX),
    ]
}

fn repacketizer_op(config: u8) -> impl Strategy<Value = RepacketizerOp> {
    let config = prop_oneof![9 => Just(config), 1 => 0u8..64];
    prop_oneof![
        5 => packet_spec(config)
            .prop_map(|spec| RepacketizerOp::Cat(build(&spec, Delimiter::BufferEnd))),
        3 => (0i32..=8, 1i32..=8, max_len()).prop_map(|(begin, width, max_len)| {
            RepacketizerOp::OutRange { begin, end: begin + width, max_len }
        }),
        1 => (-1i32..=49, -1i32..=49, max_len())
            .prop_map(|(begin, end, max_len)| RepacketizerOp::OutRange { begin, end, max_len }),
        2 => max_len().prop_map(|max_len| RepacketizerOp::Out { max_len }),
        1 => Just(RepacketizerOp::Init),
    ]
}

fn repacketizer_ops() -> impl Strategy<Value = Vec<RepacketizerOp>> {
    (0u8..64).prop_flat_map(|config| vec(repacketizer_op(config), 1..=20))
}

fn grown(packet: &[u8], growth: i32) -> i32 {
    packet.len() as i32 + growth
}

fn failure(context: &str, divergence: Divergence) -> TestCaseError {
    TestCaseError::fail(format!("{context}: {divergence:?}"))
}

proptest! {
    #[test]
    fn packet_queries_match_c(packet in packet()) {
        parity::compare_queries(&packet).map_err(|d| failure("queries", d))?;
    }

    #[test]
    fn packet_padding_matches_c(packet in packet(), growth in -4i32..=600) {
        let new_len = grown(&packet, growth);
        parity::compare_pad(&packet, new_len).map_err(|d| failure("pad", d))?;
        parity::compare_unpad(&packet).map_err(|d| failure("unpad", d))?;
    }

    #[test]
    fn packet_extension_padding_matches_c(
        packet in packet(),
        growth in -4i32..=600,
        mode in pad_mode(),
        extensions in extensions(),
    ) {
        let new_len = grown(&packet, growth);
        parity::compare_pad_with_extensions(&packet, new_len, mode, &extensions)
            .map_err(|d| failure("pad with extensions", d))?;
    }

    #[test]
    fn multistream_padding_matches_c(
        (packet, streams) in multistream_packet(),
        growth in -4i32..=600,
    ) {
        let new_len = grown(&packet, growth);
        parity::compare_multistream_pad(&packet, new_len, streams)
            .map_err(|d| failure("multistream pad", d))?;
        parity::compare_multistream_unpad(&packet, streams)
            .map_err(|d| failure("multistream unpad", d))?;
    }

    #[test]
    fn repacketizer_matches_c(ops in repacketizer_ops()) {
        let mut pair = RepacketizerPair::new().map_err(|d| failure("create", d))?;
        for (index, op) in ops.iter().enumerate() {
            pair.apply(op).map_err(|d| failure(&format!("op {index}"), d))?;
        }
    }
}

#[test]
fn packets_without_a_frame_count_are_rejected_as_in_c() {
    for packet in [&[][..], &[0x03]] {
        assert_eq!(parity::compare_queries(packet), Ok(()));
        assert_eq!(Packet::parse(packet).err(), Some(Error::InvalidPacket));
    }
}

#[allow(unsafe_code, reason = "calls the C reference library")]
fn assert_soft_clip_matches_c<const N: usize>(channels: usize, frames: &[[f32; N]]) {
    let mut clip = SoftClip::new(channels);
    let mut c_mem = vec![0.0f32; channels];
    let frame_size = i32::try_from(N / channels).unwrap();
    let bits = |samples: &[f32]| samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
    for (index, input) in frames.iter().enumerate() {
        let mut rust = *input;
        clip.apply(&mut rust);
        let mut c = *input;
        // SAFETY: C reads and writes `frame_size` frames of `channels` channels in `c` and one
        // float per channel in `c_mem`, and both buffers hold exactly that.
        unsafe {
            libopus_sys::opus_pcm_soft_clip(
                c.as_mut_ptr(),
                frame_size,
                i32::try_from(channels).unwrap(),
                c_mem.as_mut_ptr(),
            );
        };
        assert_eq!(bits(&rust), bits(&c), "frame {index}");
    }
}

#[test]
fn soft_clip_keeps_nan_samples_as_c_does() {
    assert_soft_clip_matches_c(
        2,
        &[
            [0.5, 3.0, f32::NAN, -2.5, 0.25, f32::NAN, 1.5, -0.5],
            [0.9, -0.9, 0.4, -0.4, 0.0, 0.0, -0.3, 0.3],
        ],
    );
}

#[test]
fn soft_clip_carries_its_curve_into_the_next_frame_as_c_does() {
    assert_soft_clip_matches_c(1, &[[0.0, 0.5, 1.5, 1.2], [0.8, 0.4, 0.0, -0.3]]);
}
