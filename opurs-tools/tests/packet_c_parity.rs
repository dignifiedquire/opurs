use std::{cell::Cell, fmt::Debug};

use libopus_sys::{OPUS_BUFFER_TOO_SMALL, OPUS_INVALID_PACKET, OPUS_OK};
use opurs::{
    Error, SampleRate,
    internals::ExtensionData,
    packet::{Packet, SoftClip, count_samples, split_multistream},
};
use opurs_tools::{
    packet_parts::{Delimiter, FrameCode, PacketParts, encode_lacing_length},
    parity::{self, Divergence, PadMode, RepacketizerOp, RepacketizerPair},
};
use proptest::{
    collection::vec,
    prelude::*,
    sample::{Index, select},
    test_runner::{TestCaseError, TestRunner},
};

#[derive(Clone, Copy, Debug)]
enum Damage {
    None,
    Truncate(Index),
    Flip(Index, u8),
}

impl Damage {
    fn apply(self, bytes: &mut Vec<u8>) {
        match self {
            Self::None => {}
            Self::Truncate(at) => bytes.truncate(at.index(bytes.len() + 1)),
            Self::Flip(at, mask) => {
                if !bytes.is_empty() {
                    let at = at.index(bytes.len());
                    bytes[at] ^= mask;
                }
            }
        }
    }
}

/// An element of a generated extension list.
#[derive(Clone, Debug)]
enum ListElement {
    /// A single byte of padding.
    Padding,
    /// A frame separator with its increment. The list omits it if it leaves the packet.
    Separator(usize),
    Short {
        id: u8,
        payload: Option<u8>,
    },
    /// An extension of at least 32 with a coded length.
    Long {
        id: u8,
        payload: Vec<u8>,
    },
    /// A repeat of the extensions since the last separator or repeat in every later frame.
    Repeat {
        /// The L bit. Without it, the last long payload has no length.
        l: bool,
        /// The source of the repeated payloads and their lengths, read in a circle.
        payloads: Vec<u8>,
    },
}

/// The end of a generated extension list.
#[derive(Clone, Debug)]
enum ListEnd {
    Nothing,
    /// An extension of at least 32 without a length.
    Long {
        id: u8,
        payload: Vec<u8>,
    },
    Zeros(usize),
}

/// A list of extensions that is valid for the frame count of its packet, unless it is damaged.
#[derive(Clone, Debug)]
struct ExtensionList {
    elements: Vec<ListElement>,
    end: ListEnd,
    damage: Damage,
}

impl ExtensionList {
    fn encode(&self, nb_frames: usize) -> Vec<u8> {
        let mut list = Vec::new();
        let mut frame = 0;
        // The ID bytes of the extensions that a repeat copies.
        let mut repeated = Vec::new();
        for element in &self.elements {
            match element {
                ListElement::Padding => list.push(0x01),
                ListElement::Separator(0) => list.extend([0x03, 0]),
                ListElement::Separator(increment) => {
                    if frame + increment >= nb_frames {
                        continue;
                    }
                    if *increment == 1 {
                        list.push(0x02);
                    } else {
                        list.extend([0x03, *increment as u8]);
                    }
                    frame += increment;
                    repeated.clear();
                }
                ListElement::Short { id, payload } => {
                    let id_byte = id << 1 | u8::from(payload.is_some());
                    list.push(id_byte);
                    list.extend(payload);
                    repeated.push(id_byte);
                }
                ListElement::Long { id, payload } => {
                    let id_byte = id << 1 | 1;
                    list.push(id_byte);
                    encode_lacing_length(payload.len(), 255, &mut list);
                    list.extend(payload);
                    repeated.push(id_byte);
                }
                ListElement::Repeat { l, payloads } => {
                    list.push(0x04 | u8::from(*l));
                    let mut source = payloads.iter().copied().cycle();
                    let mut next = || source.next().unwrap_or(0);
                    let last_long = repeated.iter().rposition(|&id_byte| id_byte >= 64);
                    for target in frame + 1..nb_frames {
                        for (index, &id_byte) in repeated.iter().enumerate() {
                            if id_byte >= 64 {
                                let len = match next() {
                                    250.. => 254 + usize::from(next()),
                                    small => usize::from(small % 6),
                                };
                                let implied =
                                    !l && target + 1 == nb_frames && last_long == Some(index);
                                if !implied {
                                    encode_lacing_length(len, 255, &mut list);
                                }
                                list.extend((0..len).map(|_| next()));
                            } else if id_byte & 1 == 1 {
                                list.push(next());
                            }
                        }
                    }
                    repeated.clear();
                    if !l {
                        frame += 1;
                    }
                }
            }
        }
        match &self.end {
            ListEnd::Nothing => {}
            ListEnd::Long { id, payload } => {
                list.push(id << 1);
                list.extend(payload);
            }
            ListEnd::Zeros(count) => list.resize(list.len() + count, 0),
        }
        self.damage.apply(&mut list);
        list
    }

    fn has_repeat(&self) -> bool {
        self.elements.windows(2).any(|pair| {
            matches!(
                pair,
                [
                    ListElement::Short { .. } | ListElement::Long { .. },
                    ListElement::Repeat { .. }
                ]
            )
        })
    }

    fn has_separator(&self) -> bool {
        self.elements
            .iter()
            .any(|element| matches!(element, ListElement::Separator(1..)))
    }

    fn has_empty_payload(&self) -> bool {
        self.elements.iter().any(|element| match element {
            ListElement::Short { payload, .. } => payload.is_none(),
            ListElement::Long { payload, .. } => payload.is_empty(),
            _ => false,
        })
    }
}

/// The padding of a generated packet.
#[derive(Clone, Debug)]
enum Padding {
    None,
    Bytes(Vec<u8>),
    Extensions(ExtensionList),
}

#[derive(Clone, Debug)]
struct PacketSpec {
    /// The configuration and stereo bits of the TOC byte.
    config: u8,
    code: FrameCode,
    frames: Vec<Vec<u8>>,
    /// The padding of a code 3 packet.
    padding: Padding,
    damage: Damage,
}

fn build(spec: &PacketSpec, delimiter: Delimiter) -> Vec<u8> {
    let mut parts = PacketParts {
        config: spec.config,
        code: spec.code,
        frames: spec.frames.clone(),
        padding: None,
    };
    parts.padding = match &spec.padding {
        Padding::None => None,
        Padding::Bytes(bytes) => Some(bytes.clone()),
        Padding::Extensions(list) => Some(list.encode(parts.frame_count())),
    };
    let mut packet = parts.encode(delimiter);
    spec.damage.apply(&mut packet);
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

/// Generates an element of an extension list. Few IDs occur, so that later frames and other
/// packets often hold the same ones.
fn list_element() -> impl Strategy<Value = ListElement> {
    let short_id = prop_oneof![5 => Just(3u8), 1 => Just(4), 1 => Just(31)];
    let long_id = prop_oneof![5 => Just(32u8), 1 => Just(33), 1 => Just(127)];
    let long_payload = prop_oneof![
        1 => Just(Vec::new()),
        4 => vec(any::<u8>(), 1..=5),
        1 => vec(any::<u8>(), 253..=257),
    ];
    prop_oneof![
        1 => Just(ListElement::Padding),
        2 => (0usize..=3).prop_map(ListElement::Separator),
        4 => (short_id, any::<Option<u8>>())
            .prop_map(|(id, payload)| ListElement::Short { id, payload }),
        3 => (long_id, long_payload).prop_map(|(id, payload)| ListElement::Long { id, payload }),
        3 => (any::<bool>(), vec(any::<u8>(), 1..=9))
            .prop_map(|(l, payloads)| ListElement::Repeat { l, payloads }),
    ]
}

fn extension_list() -> impl Strategy<Value = ExtensionList> {
    let end = prop_oneof![
        3 => Just(ListEnd::Nothing),
        2 => (select(vec![32u8, 33, 127]), vec(any::<u8>(), 0..=5))
            .prop_map(|(id, payload)| ListEnd::Long { id, payload }),
        1 => (1usize..=300).prop_map(ListEnd::Zeros),
    ];
    let damage = prop_oneof![
        6 => Just(Damage::None),
        2 => any::<Index>().prop_map(Damage::Truncate),
        1 => (any::<Index>(), 1u8..=255).prop_map(|(at, mask)| Damage::Flip(at, mask)),
    ];
    (vec(list_element(), 0..=8), end, damage).prop_map(|(elements, end, damage)| ExtensionList {
        elements,
        end,
        damage,
    })
}

fn padding() -> impl Strategy<Value = Padding> {
    prop_oneof![
        3 => Just(Padding::None),
        2 => vec(any::<u8>(), 0..=32).prop_map(Padding::Bytes),
        2 => vec(extension_element(), 0..=8)
            .prop_map(|elements| Padding::Bytes(elements.concat())),
        3 => extension_list().prop_map(Padding::Extensions),
        1 => vec(any::<u8>(), 250..=520).prop_map(Padding::Bytes),
    ]
}

fn code() -> impl Strategy<Value = FrameCode> {
    prop_oneof![
        Just(FrameCode::Single),
        Just(FrameCode::EqualPair),
        Just(FrameCode::Pair),
        Just(FrameCode::Equal),
        Just(FrameCode::Varied),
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
    (config, code(), frames(), padding(), damage()).prop_map(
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

/// A valid packet, often with extensions.
fn valid_packet_spec() -> impl Strategy<Value = PacketSpec> {
    let padding = prop_oneof![
        1 => Just(Padding::None),
        1 => vec(Just(0u8), 0..=300).prop_map(Padding::Bytes),
        3 => extension_list().prop_map(|list| {
            Padding::Extensions(ExtensionList { damage: Damage::None, ..list })
        }),
    ];
    (packet_spec(0u8..64), padding).prop_map(|(spec, padding)| {
        let mut frames = spec.frames;
        let samples = count_samples(&[spec.config << 2], SampleRate::Hz48000).unwrap();
        frames.truncate(5760 / samples);
        PacketSpec {
            frames,
            padding,
            damage: Damage::None,
            ..spec
        }
    })
}

/// A multistream packet and the stream count given to the multistream functions.
fn multistream_packet() -> impl Strategy<Value = (Vec<u8>, usize)> {
    let equal_durations = vec(valid_packet_spec(), 2..=4).prop_map(|mut specs| {
        let (first, others) = specs.split_at_mut(1);
        for spec in others {
            (spec.config, spec.code) = (first[0].config, first[0].code);
            spec.frames.resize(first[0].frames.len(), Vec::new());
        }
        specs
    });
    let specs = prop_oneof![4 => equal_durations, 1 => vec(packet_spec(0u8..64), 1..=4)];
    let miscount = prop_oneof![1 => Just(-1i32), 8 => Just(0), 1 => Just(1)];
    let damage = prop_oneof![3 => Just(Damage::None), 1 => damage()];
    (specs, miscount, damage).prop_map(|(specs, miscount, damage)| {
        let last = specs.len() - 1;
        let mut packet: Vec<u8> = specs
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
        damage.apply(&mut packet);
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

/// A packet and extensions to add to it. Most packets are valid and have the frames of all the
/// extensions.
fn packet_and_extensions() -> impl Strategy<Value = (Vec<u8>, Vec<ExtensionData>)> {
    let id = prop_oneof![1 => 3u8..=31, 3 => 32u8..=127];
    let data = prop_oneof![4 => vec(any::<u8>(), 0..=4), 1 => vec(any::<u8>(), 0..=150)];
    let additions = vec((id, any::<Index>(), data), 1..=6);
    let valid = (valid_packet_spec(), additions).prop_map(|(spec, additions)| {
        let packet = build(&spec, Delimiter::BufferEnd);
        let nb_frames = Packet::parse(&packet).map_or(1, |packet| packet.frames().len());
        let extensions = additions
            .into_iter()
            .map(|(id, frame, mut data)| {
                if id < 32 {
                    data.truncate(1);
                }
                let frame = frame.index(nb_frames);
                ExtensionData { id, frame, data }
            })
            .collect();
        (packet, extensions)
    });
    prop_oneof![4 => valid, 1 => (packet(), extensions())]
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

/// A step of a test that merges and splits packets with extension lists.
#[derive(Clone, Copy, Debug)]
enum MergeStep {
    Clear,
    Push(Index),
    /// Writes a range of the queued frames.
    Emit(Index, Index),
}

/// Generates packets of the same configuration with extension lists, and steps that use them.
fn merge_scenario() -> impl Strategy<Value = (Vec<PacketSpec>, Vec<MergeStep>)> {
    // CELT frames of 2.5 ms and 20 ms, in mono.
    let config = select(vec![32u8, 40, 48, 56, 56, 56, 62]);
    let frame = prop_oneof![
        8 => vec(any::<u8>(), 0..=2),
        1 => vec(any::<u8>(), 250..=254),
    ];
    let frames = prop_oneof![6 => vec(frame.clone(), 1..=3), 1 => vec(frame, 4..=48)];
    let code = prop_oneof![Just(FrameCode::Equal), Just(FrameCode::Varied)];
    let packet = (code, frames, extension_list());
    let step = prop_oneof![
        1 => Just(MergeStep::Clear),
        4 => any::<Index>().prop_map(MergeStep::Push),
        5 => any::<(Index, Index)>().prop_map(|(begin, len)| MergeStep::Emit(begin, len)),
    ];
    (config, vec(packet, 1..=3), vec(step, 2..=16)).prop_map(|(config, packets, steps)| {
        let packets = packets.into_iter().map(|(code, frames, list)| PacketSpec {
            config,
            code,
            frames,
            padding: Padding::Extensions(list),
            damage: Damage::None,
        });
        (packets.collect(), steps)
    })
}

/// The number of times a test reached each case.
#[derive(Default)]
struct CaseCounts {
    repeats: Cell<u32>,
    separators: Cell<u32>,
    empty_payloads: Cell<u32>,
    malformed_lists: Cell<u32>,
    truncated_lists: Cell<u32>,
    ranges_inside_a_packet: Cell<u32>,
    merges: Cell<u32>,
    one_byte_too_small: Cell<u32>,
    malformed_and_too_small: Cell<u32>,
    too_small_and_malformed: Cell<u32>,
}

impl CaseCounts {
    fn entries(&self) -> [(&'static str, u32); 10] {
        let Self {
            repeats,
            separators,
            empty_payloads,
            malformed_lists,
            truncated_lists,
            ranges_inside_a_packet,
            merges,
            one_byte_too_small,
            malformed_and_too_small,
            too_small_and_malformed,
        } = self;
        [
            ("repeats", repeats.get()),
            ("separators", separators.get()),
            ("empty payloads", empty_payloads.get()),
            ("malformed lists", malformed_lists.get()),
            ("truncated lists", truncated_lists.get()),
            ("ranges inside a packet", ranges_inside_a_packet.get()),
            ("merges", merges.get()),
            ("one byte too small", one_byte_too_small.get()),
            ("malformed and too small", malformed_and_too_small.get()),
            ("too small and malformed", too_small_and_malformed.get()),
        ]
    }
}

fn count_if(counter: &Cell<u32>, condition: bool) {
    counter.set(counter.get() + u32::from(condition));
}

/// Pushes and emits `steps` in both implementations and counts the cases in `counts`.
fn run_merge(
    packets: &[PacketSpec],
    steps: &[MergeStep],
    counts: &CaseCounts,
) -> Result<(), TestCaseError> {
    let mut pair = RepacketizerPair::new().map_err(|d| failure("create", d))?;
    // The packet of each queued frame with the frame's position in it and its length.
    let mut queue: Vec<(&PacketSpec, usize, usize)> = Vec::new();
    for (index, step) in steps.iter().enumerate() {
        let fail = |d| failure(&format!("step {index} {step:?}"), d);
        match step {
            MergeStep::Clear => {
                pair.apply(&RepacketizerOp::Init).map_err(fail)?;
                queue.clear();
            }
            MergeStep::Push(packet) => {
                let spec = packet.get(packets);
                let packet = build(spec, Delimiter::BufferEnd);
                let ret = pair
                    .apply(&RepacketizerOp::Cat(packet.clone()))
                    .map_err(fail)?;
                if ret == OPUS_OK {
                    let packet = Packet::parse(&packet).expect("C takes the packet");
                    let frames = packet.frames().map(<[u8]>::len).enumerate();
                    queue.extend(frames.map(|(position, len)| (spec, position, len)));
                }
            }
            MergeStep::Emit(begin, len) => {
                if queue.is_empty() {
                    continue;
                }
                let begin = begin.index(queue.len());
                let end = begin + 1 + len.index(queue.len() - begin);
                let mut emit = |max_len| {
                    pair.apply(&RepacketizerOp::OutRange {
                        begin: begin as i32,
                        end: end as i32,
                        max_len,
                    })
                    .map_err(fail)
                };
                let ret = emit(u16::MAX)?;
                let frames = &queue[begin..end];
                let lists = || {
                    frames
                        .iter()
                        .enumerate()
                        .filter_map(|(index, (spec, position, _))| match &spec.padding {
                            Padding::Extensions(list) if index == 0 || *position == 0 => Some(list),
                            _ => None,
                        })
                };
                if ret == OPUS_INVALID_PACKET {
                    let is_damaged = lists().any(|list| !matches!(list.damage, Damage::None));
                    prop_assert!(is_damaged, "C rejects a valid list");
                    counts.malformed_lists.set(counts.malformed_lists.get() + 1);
                    count_if(
                        &counts.truncated_lists,
                        lists().any(|list| matches!(list.damage, Damage::Truncate(_))),
                    );
                    // A code 0, 1 or 2 packet of these frames is up to two bytes longer.
                    let payload: usize = frames.iter().map(|(_, _, len)| len).sum();
                    for max_len in 0..payload.min(600) as u16 {
                        let ret = emit(max_len)?;
                        count_if(&counts.malformed_and_too_small, ret == OPUS_INVALID_PACKET);
                        count_if(
                            &counts.too_small_and_malformed,
                            ret == OPUS_BUFFER_TOO_SMALL,
                        );
                    }
                    continue;
                }
                let len = u16::try_from(ret).expect("a valid list fits");
                prop_assert_eq!(emit(len)?, ret);
                let too_small = emit(len - 1)?;
                count_if(
                    &counts.one_byte_too_small,
                    too_small == OPUS_BUFFER_TOO_SMALL,
                );
                count_if(&counts.repeats, lists().any(ExtensionList::has_repeat));
                count_if(
                    &counts.separators,
                    lists().any(ExtensionList::has_separator),
                );
                count_if(
                    &counts.empty_payloads,
                    lists().any(ExtensionList::has_empty_payload),
                );
                count_if(&counts.ranges_inside_a_packet, frames[0].1 > 0);
                count_if(&counts.merges, lists().count() > 1);
            }
        }
    }
    Ok(())
}

/// Generates the bytes a packet grows by, with some lengths of many padding bytes.
fn growth() -> impl Strategy<Value = i32> {
    prop_oneof![9 => -4i32..=600, 1 => 601i32..=70_000]
}

fn grown(packet: &[u8], growth: i32) -> i32 {
    packet.len() as i32 + growth
}

/// Returns whether a new multistream decoder of C takes the packet.
#[allow(unsafe_code, reason = "calls the C reference library")]
fn is_decoded_by_c(packet: &[u8], streams: usize) -> bool {
    // C conceals a loss for an empty packet.
    if packet.is_empty() {
        return false;
    }
    let mut pcm = vec![0.0f32; 5760];
    let mut error = OPUS_OK;
    // SAFETY: the mapping has an entry for the only channel, and the decoder is destroyed once,
    // after its last use. C reads the bytes of `packet`, and writes at most 5760 samples to `pcm`.
    let samples = unsafe {
        let decoder = libopus_sys::opus_multistream_decoder_create(
            48_000,
            1,
            i32::try_from(streams).unwrap(),
            0,
            [0u8].as_ptr(),
            &raw mut error,
        );
        assert_eq!(error, OPUS_OK);
        let samples = libopus_sys::opus_multistream_decode_float(
            decoder,
            packet.as_ptr(),
            i32::try_from(packet.len()).unwrap(),
            pcm.as_mut_ptr(),
            5760,
            0,
        );
        libopus_sys::opus_multistream_decoder_destroy(decoder);
        samples
    };
    assert!(samples > 0 || samples == OPUS_INVALID_PACKET, "{samples}");
    samples > 0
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
    fn packet_padding_matches_c(packet in packet(), growth in growth()) {
        let new_len = grown(&packet, growth);
        parity::compare_pad(&packet, new_len).map_err(|d| failure("pad", d))?;
        parity::compare_unpad(&packet).map_err(|d| failure("unpad", d))?;
    }

    #[test]
    fn packet_extension_padding_matches_c(
        packet in packet(),
        growth in growth(),
        mode in pad_mode(),
        extensions in extensions(),
    ) {
        let new_len = grown(&packet, growth);
        let ret = parity::compare_pad_with_extensions(&packet, new_len, mode, &extensions)
            .map_err(|d| failure("pad with extensions", d))?;
        if ret > 0 {
            for new_len in [ret, ret - 1] {
                parity::compare_pad_with_extensions(&packet, new_len, mode, &extensions)
                    .map_err(|d| failure(&format!("pad with extensions to {new_len}"), d))?;
            }
        }
    }

    #[test]
    fn added_extensions_match_c(
        (packet, extensions) in packet_and_extensions(),
        growth in 0i32..=600,
    ) {
        let max_len = grown(&packet, growth);
        let add = |max_len| {
            parity::compare_add_extensions(&packet, max_len, &extensions)
                .map_err(|d| failure(&format!("extensions in {max_len} bytes"), d))
        };
        let ret = add(max_len)?;
        if ret > 0 {
            for max_len in [ret, ret - 1] {
                add(max_len)?;
            }
        }
    }

    #[test]
    fn multistream_padding_matches_c(
        (packet, streams) in multistream_packet(),
        growth in growth(),
    ) {
        let new_len = grown(&packet, growth);
        parity::compare_multistream_pad(&packet, new_len, streams)
            .map_err(|d| failure("multistream pad", d))?;
        parity::compare_multistream_unpad(&packet, streams)
            .map_err(|d| failure("multistream unpad", d))?;
    }

    #[test]
    fn multistream_split_matches_c((packet, streams) in multistream_packet()) {
        parity::compare_multistream_split(&packet, streams)
            .map_err(|d| failure("multistream split", d))?;
        let is_split = split_multistream(&packet, streams).is_ok();
        prop_assert_eq!(is_split, is_decoded_by_c(&packet, streams));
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
fn packets_with_extension_lists_merge_and_split_as_in_c() {
    let counts = CaseCounts::default();
    let mut config = ProptestConfig::with_source_file(file!());
    // With 256 cases, some of the counted cases are close to missing.
    config.cases = config.cases.max(1024);
    TestRunner::new(config)
        .run(&merge_scenario(), |(packets, steps)| {
            run_merge(&packets, &steps, &counts)
        })
        .unwrap_or_else(|error| panic!("{error}"));
    println!("{:?}", counts.entries());
    for (case, count) in counts.entries() {
        assert!(count > 0, "no {case}");
    }
}

#[test]
fn repeated_empty_short_extensions_match_c() {
    let paddings: [&[u8]; 3] = [
        &[0x06, 0x06, 0x05, 0x06, 0x05],
        &[0x06, 0x05, 0x02, 0x06, 0x05],
        &[0x02, 0x06, 0x02, 0x06, 0x06],
    ];
    for padding in paddings {
        let packet = [&[0xE3, 0x43, padding.len() as u8], padding].concat();
        assert_eq!(parity::compare_queries(&packet), Ok(()), "{padding:x?}");
    }
}

#[test]
fn padding_with_extensions_that_grow_matches_c() {
    // The new packet repeats extension 32 in the second frame, so its last payload needs a length.
    let mut extensions = vec![0x41, 0, 0x43, 1, b'z', 0x02, 0x40];
    extensions.extend([b'x'; 765]);
    let mut packet = vec![
        0xE3,
        0x42,
        255,
        255,
        255,
        (extensions.len() - 3 * 254) as u8,
    ];
    packet.extend(extensions);
    let len = packet.len() as i32;
    let pad = |new_len| {
        parity::compare_pad_with_extensions(&packet, new_len, PadMode::Fill, &[])
            .expect("same result")
    };
    assert_eq!(pad(len + 1), OPUS_BUFFER_TOO_SMALL);
    assert_eq!(pad(len + 2), len + 2);
}

#[test]
fn sample_count_of_every_first_two_bytes_matches_c() {
    for toc in 0..=u8::MAX {
        assert_eq!(parity::compare_sample_counts(&[toc]), Ok(()));
        for count in 0..=u8::MAX {
            assert_eq!(parity::compare_sample_counts(&[toc, count]), Ok(()));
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
fn assert_soft_clip_matches_c(channels: usize, frames: &[impl AsRef<[f32]> + Debug]) {
    let mut clip = SoftClip::new(channels);
    let mut c_mem = vec![0.0f32; channels];
    let bits = |samples: &[f32]| samples.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
    for (index, input) in frames.iter().enumerate() {
        let mut rust = input.as_ref().to_vec();
        clip.apply(&mut rust);
        let mut c = input.as_ref().to_vec();
        let frame_size = i32::try_from(c.len() / channels).unwrap();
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
        assert_eq!(bits(&rust), bits(&c), "frame {index} of {frames:?}");
    }
}

#[test]
fn soft_clip_treats_nan_and_infinite_samples_as_c_does() {
    for (len, channels) in [(64, 1), (64, 2), (77, 1), (78, 2), (80, 1), (80, 2)] {
        let quiet: Vec<f32> = (0..len).map(|i| 0.4 * (0.7 * i as f32).sin()).collect();
        // One block of 16 samples, and all samples after the last block of 64.
        for position in (16..32).chain(64..len) {
            for peak in (0..len).filter(|&peak| peak != position) {
                for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut frame = quiet.clone();
                    frame[peak] = if peak % 2 == 0 { 1.5 } else { -3.0 };
                    frame[position] = special;
                    assert_soft_clip_matches_c(channels, &[&frame, &quiet]);
                }
            }
        }
    }
}

#[test]
fn soft_clip_carries_its_curve_into_the_next_frame_as_c_does() {
    assert_soft_clip_matches_c(1, &[[0.0, 0.5, 1.5, 1.2], [0.8, 0.4, 0.0, -0.3]]);
}
