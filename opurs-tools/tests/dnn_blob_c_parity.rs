#![cfg(feature = "deep-plc")]
#![allow(unsafe_code, reason = "calls the C reference library")]

mod test_common;

use std::{
    array,
    f32::consts::{LOG2_E, TAU},
    iter, ptr,
    sync::LazyLock,
};

use opurs::internals::{
    Arch, FARGAN_CONT_SAMPLES, FarganState, LinearLayer, NB_FEATURES, PlcState, SparseIndex,
    WEIGHT_TYPE_FLOAT, WeightArray, parse_weights, select_arch, softmax_scalar, write_weights,
};
use proptest::{prelude::*, sample::Index};
use rand_core::Rng;
use test_common::{TestRng, read_c_weights};

mod c {
    use std::ffi::{c_int, c_void};

    pub(crate) use libopus_sys::{
        opus_dnn_compute_float_layer, opus_dnn_compute_int8_layer, opus_dnn_fargan_state_size,
        opus_dnn_plc_state_size, opus_dnn_scalar_exp,
    };

    unsafe extern "C" {
        pub(crate) fn lpcnet_plc_init(st: *mut c_void) -> c_int;
        pub(crate) fn lpcnet_plc_load_model(
            st: *mut c_void,
            data: *const c_void,
            len: c_int,
        ) -> c_int;
        pub(crate) fn lpcnet_plc_reset(st: *mut c_void);
        pub(crate) fn lpcnet_plc_update(st: *mut c_void, pcm: *mut i16) -> c_int;
        pub(crate) fn lpcnet_plc_conceal(st: *mut c_void, pcm: *mut i16) -> c_int;
        pub(crate) fn fargan_init(st: *mut c_void);
        pub(crate) fn fargan_load_model(st: *mut c_void, data: *const c_void, len: c_int) -> c_int;
        pub(crate) fn fargan_cont(st: *mut c_void, pcm0: *const f32, features0: *const f32);
        pub(crate) fn fargan_synthesize_int(st: *mut c_void, pcm: *mut i16, features: *const f32);
    }
}

/// 10 ms at 16 kHz, the frame of the PLC models.
const FRAME_SIZE: usize = 160;
const FRAMES: usize = 60;
/// The length of the header of a blob's record, and the offsets of fields in it.
const HEADER_LEN: usize = 64;
const SIZE: usize = 12;
const BLOCK_SIZE: usize = 16;
const TEXT: usize = 20;

/// An operation on a PLC. `Receive` and `Lose` take the next frame of the signal.
#[derive(Clone, Copy, Debug)]
enum Step {
    Load,
    Reset,
    Receive,
    Lose,
}

/// The weights of the deep PLC, and none of the other models.
static PLC_WEIGHTS: LazyLock<Vec<WeightArray>> = LazyLock::new(|| {
    let other_models = ["enc_", "gdense", "dec_", "lace_", "nolace_", "bbwenet_"];
    let mut arrays = read_c_weights();
    arrays.retain(|array| {
        !other_models
            .iter()
            .any(|model| array.name.starts_with(model))
    });
    assert!(PlcState::new().load_model(&arrays));
    arrays
});

fn is_lost(frame: usize) -> bool {
    frame % 20 >= 14
}

/// Returns `FRAMES` frames with a loss in every 20, and a load before each frame of `loads`.
fn steps_with_loads(loads: &[usize]) -> Vec<Step> {
    let mut steps = Vec::new();
    for frame in 0..FRAMES {
        if loads.contains(&frame) {
            steps.push(Step::Load);
        }
        steps.push(if is_lost(frame) {
            Step::Lose
        } else {
            Step::Receive
        });
    }
    steps
}

fn generate_frame(frame: usize) -> [i16; FRAME_SIZE] {
    array::from_fn(|i| {
        let t = (frame * FRAME_SIZE + i) as f32 / 16000.0;
        let pitch = 140.0 + 30.0 * (4.0 * t).sin();
        let voiced: f32 = (1..12)
            .map(|k| (TAU * pitch * k as f32 * t).sin() / k as f32)
            .sum();
        (6000.0 * (0.6 + 0.4 * (9.0 * t).sin()) * voiced) as i16
    })
}

/// The weights opurs loads. C has only the blob.
#[derive(Clone, Copy)]
enum Weights<'a> {
    Blob(&'a [u8]),
    #[cfg(feature = "builtin-weights")]
    Builtin,
}

/// Adds a float copy of every quantized layer, as C's tables hold without `DISABLE_DEBUG_FLOAT`.
fn add_float_copies(arrays: &mut Vec<WeightArray>) {
    let copies: Vec<_> = arrays
        .iter()
        .filter_map(|array| {
            let layer = array.name.strip_suffix("_weights_int8")?;
            let weights = array.data[..array.size].iter();
            Some(WeightArray {
                name: format!("{layer}_weights_float"),
                type_id: WEIGHT_TYPE_FLOAT,
                size: 4 * array.size,
                data: weights
                    .flat_map(|&w| (f32::from(w as i8) / 128.0).to_ne_bytes())
                    .collect(),
            })
        })
        .collect();
    assert!(!copies.is_empty());
    arrays.extend(copies);
}

/// Runs `steps` with opurs, and returns the concealed frames.
fn conceal_with_rust(weights: Weights<'_>, steps: &[Step]) -> Vec<i16> {
    let mut st = PlcState::new();
    let mut concealed = Vec::new();
    let mut frames = 0..;
    let mut next_frame = || generate_frame(frames.next().expect("an unbounded range"));
    for step in steps {
        match step {
            Step::Load => {
                let loaded = match weights {
                    Weights::Blob(blob) => st.load_model(&parse_weights(blob).unwrap()),
                    #[cfg(feature = "builtin-weights")]
                    Weights::Builtin => st.load_builtin(),
                };
                assert!(loaded);
            }
            Step::Reset => st.reset(),
            Step::Receive => st.update(&next_frame()),
            Step::Lose => {
                let mut pcm = next_frame();
                st.conceal(&mut pcm, select_arch());
                concealed.extend(pcm);
            }
        }
    }
    concealed
}

/// Runs `steps` with C, and returns the concealed frames.
fn conceal_with_c(blob: &[u8], steps: &[Step]) -> Vec<i16> {
    // C reads the weights in place.
    assert!(blob.as_ptr().cast::<f32>().is_aligned());
    // SAFETY: the function takes no arguments.
    let size = unsafe { c::opus_dnn_plc_state_size() } as usize;
    let mut state = vec![0u64; size.div_ceil(8)];
    let st = state.as_mut_ptr().cast();
    // SAFETY: `st` points to a live allocation of at least the size of C's PLC state, aligned for
    // its pointers, and `init` sets it up before any other use.
    assert_eq!(unsafe { c::lpcnet_plc_init(st) }, 0);
    let mut concealed = Vec::new();
    let mut frames = 0..;
    let mut next_frame = || generate_frame(frames.next().expect("an unbounded range"));
    for step in steps {
        match step {
            Step::Load => {
                // SAFETY: `st` is an initialized PLC state. `blob` holds the length passed, is
                // aligned for the floats in it, and outlives the state that keeps pointers into
                // it.
                let ret = unsafe {
                    c::lpcnet_plc_load_model(st, blob.as_ptr().cast(), blob.len() as i32)
                };
                assert_eq!(ret, 0);
            }
            // SAFETY: `st` is an initialized PLC state.
            Step::Reset => unsafe { c::lpcnet_plc_reset(st) },
            Step::Receive => {
                let mut pcm = next_frame();
                // SAFETY: `st` is an initialized PLC state, and `pcm` holds the `FRAME_SIZE`
                // samples C reads.
                unsafe { c::lpcnet_plc_update(st, pcm.as_mut_ptr()) };
            }
            Step::Lose => {
                let mut pcm = next_frame();
                // SAFETY: `st` is an initialized PLC state with its models loaded, and `pcm` has
                // room for the `FRAME_SIZE` samples C writes.
                unsafe { c::lpcnet_plc_conceal(st, pcm.as_mut_ptr()) };
                concealed.extend(pcm);
            }
        }
    }
    concealed
}

#[test]
fn caller_blob_conceals_like_c() {
    let blob = write_weights(&read_c_weights());
    let steps = steps_with_loads(&[0]);
    assert_eq!(
        conceal_with_rust(Weights::Blob(&blob), &steps),
        conceal_with_c(&blob, &steps)
    );
}

#[test]
fn caller_blob_with_another_signature_conceals_like_c() {
    let arrays = read_c_weights();
    let mut blob = write_weights(&arrays);
    let steps = steps_with_loads(&[0]);
    let expected = conceal_with_c(&blob, &steps);
    let mut header = 0;
    for array in &arrays {
        blob[header..header + 4].copy_from_slice(b"none");
        header += 64 + array.size.next_multiple_of(64);
    }
    assert_eq!(header, blob.len());
    assert_eq!(conceal_with_c(&blob, &steps), expected);
    assert_eq!(conceal_with_rust(Weights::Blob(&blob), &steps), expected);
}

/// The attenuation of a lost frame keeps a NaN of the prediction.
#[test]
fn caller_blob_with_a_nan_conceals_like_c() {
    let mut arrays = read_c_weights();
    let bias = arrays
        .iter_mut()
        .find(|array| array.name == "plc_dense_out_bias")
        .expect("the bias of the output layer");
    bias.data[..4].copy_from_slice(&f32::NAN.to_ne_bytes());
    let blob = write_weights(&arrays);
    let steps = steps_with_loads(&[0]);
    assert_eq!(
        conceal_with_rust(Weights::Blob(&blob), &steps),
        conceal_with_c(&blob, &steps)
    );
}

#[test]
fn caller_blob_with_float_copies_conceals_like_c() {
    let mut arrays = read_c_weights();
    let steps = steps_with_loads(&[0]);
    let quantized = conceal_with_c(&write_weights(&arrays), &steps);
    add_float_copies(&mut arrays);
    let blob = write_weights(&arrays);

    let expected = conceal_with_c(&blob, &steps);
    assert_ne!(expected, quantized, "C uses the float copies");
    assert_eq!(conceal_with_rust(Weights::Blob(&blob), &steps), expected);
}

#[test]
fn loading_weights_keeps_the_concealment_state_like_c() {
    const FIRST: usize = 0;
    const BETWEEN_RECEIVED: usize = 27;
    const BETWEEN_LOST: usize = 37;
    const { assert!(FRAMES > BETWEEN_LOST) };
    assert!(!is_lost(BETWEEN_RECEIVED - 1) && !is_lost(BETWEEN_RECEIVED));
    assert!(is_lost(BETWEEN_LOST - 1) && is_lost(BETWEEN_LOST));

    let blob = write_weights(&read_c_weights());
    for loads in [[FIRST, BETWEEN_RECEIVED], [FIRST, BETWEEN_LOST]] {
        let steps = steps_with_loads(&loads);
        let expected = conceal_with_c(&blob, &steps);
        assert_eq!(
            conceal_with_rust(Weights::Blob(&blob), &steps),
            expected,
            "blob before frames {loads:?}"
        );
        #[cfg(feature = "builtin-weights")]
        assert_eq!(
            conceal_with_rust(Weights::Builtin, &steps),
            expected,
            "built-in weights before frames {loads:?}"
        );
    }
}

/// A change of a field of 32 bits.
#[derive(Clone, Copy, Debug)]
enum Change {
    Add(i32),
    Set(i32),
}

impl Change {
    fn apply(self, field: &mut [u8]) {
        let old = i32::from_le_bytes(field.try_into().expect("4 bytes"));
        let new = match self {
            Self::Add(value) => old.wrapping_add(value),
            Self::Set(value) => value,
        };
        field.copy_from_slice(&new.to_le_bytes());
    }
}

/// A single damage to a blob, for most kinds in one of its records.
#[derive(Clone, Debug)]
enum Damage {
    /// Changes the size or the block size in the header, by its offset.
    Header(usize, Change),
    /// Flips a bit of the header.
    Bit(Index),
    /// Fills the rest of the text field, so that it has no end.
    EndlessText,
    Cut(Index),
    Append(usize),
    Remove,
    /// Adds a record with the same text and other data at the start.
    DuplicateBefore,
    /// Adds a record with the same text and other data at the end.
    DuplicateAfter,
}

impl Damage {
    /// Returns a blob of [`PLC_WEIGHTS`] with the damage, in the record that `record` selects.
    fn apply(&self, record: Index) -> Vec<u8> {
        let arrays = &*PLC_WEIGHTS;
        let damaged = record.index(arrays.len());
        let start = write_weights(&arrays[..damaged]).len();
        let end = start + write_weights(&arrays[damaged..=damaged]).len();
        let duplicate = write_weights(&[WeightArray {
            size: 4,
            ..arrays[damaged].clone()
        }]);
        let mut blob = write_weights(arrays);
        match self {
            Self::Header(field, change) => change.apply(&mut blob[start + field..][..4]),
            Self::Bit(bit) => {
                let bit = bit.index(8 * HEADER_LEN);
                blob[start + bit / 8] ^= 1 << (bit % 8);
            }
            Self::EndlessText => {
                let text = blob[start + TEXT..start + HEADER_LEN].iter_mut();
                text.filter(|byte| **byte == 0)
                    .for_each(|byte| *byte = b'x');
            }
            Self::Cut(len) => blob.truncate(len.index(blob.len())),
            Self::Append(len) => blob.resize(blob.len() + len, 0),
            Self::Remove => drop(blob.drain(start..end)),
            Self::DuplicateBefore => drop(blob.splice(..0, duplicate)),
            Self::DuplicateAfter => blob.extend(duplicate),
        }
        if let Self::Header(..) | Self::Bit(_) = self {
            // C reads the next record in place, so its address must stay a multiple of 4.
            blob[start + BLOCK_SIZE] &= !3;
        }
        blob
    }
}

fn change() -> impl Strategy<Value = Change> {
    prop_oneof![
        prop::sample::select(&[-64, -8, -4, -2, -1, 1, 2, 4, 8, 64]).prop_map(Change::Add),
        prop::sample::select(&[i32::MIN, -64, -4, -1, 0, 1, 4, 64, i32::MAX]).prop_map(Change::Set),
        (0..5000i32).prop_map(Change::Set),
    ]
}

fn damage() -> impl Strategy<Value = Damage> {
    prop_oneof![
        3 => (prop::sample::select(&[SIZE, BLOCK_SIZE]), change())
            .prop_map(|(field, change)| Damage::Header(field, change)),
        1 => any::<Index>().prop_map(Damage::Bit),
        1 => Just(Damage::EndlessText),
        1 => any::<Index>().prop_map(Damage::Cut),
        1 => prop::sample::select(&[1, 63, 64, 65, 128]).prop_map(Damage::Append),
        3 => prop::sample::select(&[
            Damage::Remove,
            Damage::DuplicateBefore,
            Damage::DuplicateAfter,
        ]),
    ]
}

/// Returns whether `arrays` lack only float weights, of layers without quantized ones.
///
/// C loads such a blob, and opurs rejects it.
fn lacks_only_float_weights(arrays: &[WeightArray]) -> bool {
    let is_loaded = |name: &str| arrays.iter().any(|array| array.name == name);
    let is_float = |name: &str| name.ends_with("_weights_float") || name.ends_with("_weight_float");
    let mut missing = PLC_WEIGHTS
        .iter()
        .map(|array| array.name.as_str())
        .filter(|name| !is_loaded(name))
        .peekable();
    missing.peek().is_some() && missing.all(is_float)
}

/// Returns whether C loads the models of the deep PLC from `blob`.
fn loads_in_c(blob: &[u8]) -> bool {
    assert!(blob.as_ptr().cast::<f32>().is_aligned());
    // SAFETY: the function takes no arguments.
    let size = unsafe { c::opus_dnn_plc_state_size() } as usize;
    let mut state = vec![0u64; size.div_ceil(8)];
    let st = state.as_mut_ptr().cast();
    // SAFETY: `st` points to a live allocation of at least the size of C's PLC state, aligned for
    // its pointers. `blob` holds the length passed and outlives the state.
    unsafe {
        assert_eq!(c::lpcnet_plc_init(st), 0);
        c::lpcnet_plc_load_model(st, blob.as_ptr().cast(), blob.len() as i32) == 0
    }
}

proptest! {
    #[test]
    fn damaged_blobs_load_and_conceal_like_c(damage in damage(), record in any::<Index>()) {
        let blob = damage.apply(record);
        let arrays = parse_weights(&blob);
        let loads = arrays.as_ref().is_some_and(|arrays| PlcState::new().load_model(arrays));
        let is_exception = arrays.is_some_and(|arrays| lacks_only_float_weights(&arrays));
        prop_assert_eq!(loads_in_c(&blob), loads || is_exception);
        if loads {
            let steps = steps_with_runs(&[(0, 3)]);
            prop_assert_eq!(
                conceal_with_rust(Weights::Blob(&blob), &steps),
                conceal_with_c(&blob, &steps)
            );
        }
    }
}

/// Returns a load, 200 ms of received audio, and `runs` of received and lost frames.
fn steps_with_runs(runs: &[(usize, usize)]) -> Vec<Step> {
    let mut steps = vec![Step::Load];
    steps.extend([Step::Receive; 20]);
    for &(received, lost) in runs {
        steps.extend(iter::repeat_n(Step::Receive, received));
        steps.extend(iter::repeat_n(Step::Lose, lost));
    }
    steps
}

// The PLC keeps 15 frames of audio, so its state depends on whether a run is longer than that.
#[test]
fn a_loss_after_earlier_losses_conceals_like_c() {
    let blob = write_weights(&read_c_weights());
    for received in [1, 2, 5, 13, 14, 15, 16, 17, 40] {
        for lost in [1, 2, 12, 13, 14, 15, 16, 40] {
            let steps = steps_with_runs(&[(0, 3), (received, lost), (received, 3), (1, 3)]);
            assert_eq!(
                conceal_with_rust(Weights::Blob(&blob), &steps),
                conceal_with_c(&blob, &steps),
                "{received} received and {lost} lost frames"
            );
        }
    }
}

#[test]
fn a_loss_after_a_reset_conceals_like_c() {
    let blob = write_weights(&read_c_weights());
    for received in [0, 1, 2, 5, 15, 16] {
        for before in [Step::Receive, Step::Lose] {
            let mut steps = steps_with_runs(&[(0, 3)]);
            steps.extend([before, Step::Reset]);
            steps.extend(iter::repeat_n(Step::Receive, received));
            steps.extend([Step::Lose; 3]);
            assert_eq!(
                conceal_with_rust(Weights::Blob(&blob), &steps),
                conceal_with_c(&blob, &steps),
                "{before:?}, reset and {received} received frames"
            );
        }
    }
}

#[test]
fn a_reset_keeps_the_weights_of_the_caller_like_c() {
    let mut arrays = read_c_weights();
    let original = write_weights(&arrays);
    let scale = arrays
        .iter_mut()
        .find(|array| array.name == "dense_final_upsampler_scale")
        .expect("a layer of PitchDNN");
    for weight in scale.data.chunks_exact_mut(4) {
        let value = f32::from_ne_bytes(weight.try_into().expect("4 bytes"));
        weight.copy_from_slice(&(-value).to_ne_bytes());
    }
    let changed = write_weights(&arrays);

    let mut steps = vec![Step::Load, Step::Reset];
    steps.extend([Step::Receive; 10]);
    steps.extend([Step::Lose; 5]);
    let expected = conceal_with_c(&changed, &steps);
    assert_ne!(expected, conceal_with_c(&original, &steps));
    assert_eq!(conceal_with_rust(Weights::Blob(&changed), &steps), expected);
}

/// Runs the vocoder of C after a continuation with `history`, and returns a frame for each of
/// `features`.
fn synthesize_with_c(
    blob: &[u8],
    pcm: &[f32; FARGAN_CONT_SAMPLES],
    history: &[f32; 5 * NB_FEATURES],
    features: &[[f32; NB_FEATURES]],
) -> Vec<i16> {
    // C reads the weights in place.
    assert!(blob.as_ptr().cast::<f32>().is_aligned());
    // SAFETY: the function takes no arguments.
    let size = unsafe { c::opus_dnn_fargan_state_size() } as usize;
    let mut state = vec![0u64; size.div_ceil(8)];
    let st = state.as_mut_ptr().cast();
    // SAFETY: `st` points to a live allocation of at least the size of C's vocoder state, aligned
    // for its pointers. `blob` holds the length passed, is aligned for the floats in it, and
    // outlives the state. `pcm` and `history` hold the 320 samples and the 5 feature vectors that
    // C reads.
    unsafe {
        c::fargan_init(st);
        let ret = c::fargan_load_model(st, blob.as_ptr().cast(), blob.len() as i32);
        assert_eq!(ret, 0);
        c::fargan_cont(st, pcm.as_ptr(), history.as_ptr());
    }
    let mut out = Vec::new();
    for features in features {
        let mut frame = [0; FRAME_SIZE];
        // SAFETY: `st` has its model loaded and its history set. `features` holds the vector C
        // reads, and `frame` has room for the `FRAME_SIZE` samples C writes.
        unsafe { c::fargan_synthesize_int(st, frame.as_mut_ptr(), features.as_ptr()) };
        out.extend(frame);
    }
    out
}

#[test]
fn pitch_features_beyond_the_range_of_the_vocoder_synthesize_like_c() {
    const PITCH: usize = 18;
    let arrays = read_c_weights();
    let blob = write_weights(&arrays);
    let pcm: [f32; FARGAN_CONT_SAMPLES] =
        array::from_fn(|i| 0.3 * (TAU * 150.0 * i as f32 / 16000.0).sin());
    // The usual features give periods from 32 to 256 samples, which are pitches from 1.5 to -1.5.
    for pitch in (-40..=40).map(|half| half as f32 / 2.0) {
        let mut features = [0.0; NB_FEATURES];
        features[PITCH] = pitch;
        let mut history = [0.0; 5 * NB_FEATURES];
        for vector in history.chunks_exact_mut(NB_FEATURES) {
            vector.copy_from_slice(&features);
        }
        let expected = synthesize_with_c(&blob, &pcm, &history, &[features; 3]);

        let mut st = FarganState::new();
        assert!(st.load_model(&arrays));
        st.continue_from(&pcm, &history, select_arch());
        let mut actual = vec![0; expected.len()];
        for frame in actual.chunks_exact_mut(FRAME_SIZE) {
            st.synthesize_i16(frame, &features, select_arch());
        }
        assert_eq!(actual, expected, "pitch {pitch}");
    }
}

#[test]
fn the_scalar_exponential_matches_c_beyond_its_limits() {
    let limits = [-50.0f32, 50.0].map(|x| x / LOG2_E);
    let mut input: Vec<f32> = (-2000..=2000).map(|x| x as f32 / 10.0).collect();
    for limit in limits {
        input.extend([limit.next_down(), limit, limit.next_up()]);
    }
    input.extend([
        f32::MIN,
        f32::MAX,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ]);

    let mut expected = vec![0.0f32; input.len()];
    // SAFETY: `input` and `expected` hold as many floats as C reads and writes.
    unsafe {
        c::opus_dnn_scalar_exp(expected.as_mut_ptr(), input.as_ptr(), input.len() as i32);
    }
    let mut actual = input.clone();
    softmax_scalar(&mut actual);
    for ((x, actual), expected) in input.iter().zip(&actual).zip(&expected) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{x}: {actual}, C has {expected}"
        );
    }
}

#[cfg(feature = "dred")]
mod dred {
    use std::ffi::{c_int, c_uchar, c_void};

    use libopus_sys::opus_dnn_dred_encoder_size;
    use opurs::{
        Application, Bitrate, Channels, DredDuration, Encoder, PacketLoss, SampleRate,
        internals::DredEncoder, packet::Packet,
    };

    use super::*;

    unsafe extern "C" {
        fn dred_encoder_init(enc: *mut c_void, fs: i32, channels: c_int);
        fn dred_encoder_load_model(enc: *mut c_void, data: *const c_void, len: c_int) -> c_int;
        fn dred_compute_latents(
            enc: *mut c_void,
            pcm: *const f32,
            frame_size: c_int,
            extra_delay: c_int,
            arch: c_int,
        );
        fn dred_encode_silk_frame(
            enc: *mut c_void,
            buf: *mut c_uchar,
            max_chunks: c_int,
            max_bytes: c_int,
            q0: c_int,
            dq: c_int,
            qmax: c_int,
            activity_mem: *mut c_uchar,
            arch: c_int,
        ) -> c_int;
    }

    const MAX_CHUNKS: usize = 8;
    const MAX_BYTES: usize = 500;
    /// More voice activity flags than a payload of `MAX_CHUNKS` chunks covers.
    const ACTIVITY: [u8; 512] = [1; 512];

    /// The quantizer of the initial state, its growth per latent, and its largest value.
    #[derive(Clone, Copy, Debug)]
    struct Quantizer {
        q0: usize,
        dq: usize,
        qmax: usize,
    }

    fn generate_float_frame(frame: usize) -> [f32; FRAME_SIZE] {
        generate_frame(frame).map(|x| f32::from(x) / 32768.0)
    }

    fn encode_with_rust(
        weights: Weights<'_>,
        loads: &[usize],
        quantizer: Quantizer,
    ) -> Vec<Vec<u8>> {
        let arch = select_arch();
        let mut enc = DredEncoder::new();
        enc.init(16000, 1);
        let encode = |frame| {
            if loads.contains(&frame) {
                let loaded = match weights {
                    Weights::Blob(blob) => enc.load_model(&parse_weights(blob).unwrap()),
                    #[cfg(feature = "builtin-weights")]
                    Weights::Builtin => enc.load_builtin(),
                };
                assert!(loaded);
            }
            enc.compute_latents(&generate_float_frame(frame), FRAME_SIZE, 0, arch);
            let mut payload = vec![0; MAX_BYTES];
            let len = enc.encode_payload(
                &mut payload,
                MAX_CHUNKS,
                MAX_BYTES,
                quantizer.q0,
                quantizer.dq,
                quantizer.qmax,
                &ACTIVITY,
                arch,
            );
            payload.truncate(len);
            payload
        };
        (0..FRAMES).map(encode).collect()
    }

    fn encode_with_c(blob: &[u8], loads: &[usize], quantizer: Quantizer) -> Vec<Vec<u8>> {
        // C reads the weights in place.
        assert!(blob.as_ptr().cast::<f32>().is_aligned());
        let arch = select_arch().level();
        // SAFETY: the function takes no arguments.
        let size = unsafe { opus_dnn_dred_encoder_size() } as usize;
        let mut state = vec![0u64; size.div_ceil(8)];
        let enc = state.as_mut_ptr().cast();
        // SAFETY: `enc` points to a live allocation of at least the size of C's DRED encoder,
        // aligned for its pointers.
        unsafe { dred_encoder_init(enc, 16000, 1) };
        let encode = |frame| {
            if loads.contains(&frame) {
                // SAFETY: `enc` is an initialized encoder. `blob` holds the length passed, is
                // aligned for the floats in it, and outlives the encoder that keeps pointers into
                // it.
                let ret = unsafe {
                    dred_encoder_load_model(enc, blob.as_ptr().cast(), blob.len() as i32)
                };
                assert_eq!(ret, 0);
            }
            let pcm = generate_float_frame(frame);
            let mut activity = ACTIVITY;
            let mut payload = vec![0; MAX_BYTES];
            // SAFETY: `enc` is an initialized encoder with its models loaded, and `pcm` holds the
            // `FRAME_SIZE` samples C reads. `payload` has room for the `MAX_BYTES` bytes C writes,
            // and `activity` holds the 16 flags from flag `8 * i` on that C reads for each latent
            // `i` up to `MAX_CHUNKS` past the current one. This CPU supports `arch`.
            let len = unsafe {
                dred_compute_latents(enc, pcm.as_ptr(), FRAME_SIZE as i32, 0, arch);
                dred_encode_silk_frame(
                    enc,
                    payload.as_mut_ptr(),
                    MAX_CHUNKS as i32,
                    MAX_BYTES as i32,
                    quantizer.q0 as i32,
                    quantizer.dq as i32,
                    quantizer.qmax as i32,
                    activity.as_mut_ptr(),
                    arch,
                )
            };
            payload.truncate(len as usize);
            payload
        };
        (0..FRAMES).map(encode).collect()
    }

    #[test]
    fn loading_weights_keeps_the_dred_encoder_state_like_c() {
        let blob = write_weights(&read_c_weights());
        let loads = [0, FRAMES / 2];
        let quantizer = Quantizer {
            q0: 4,
            dq: 3,
            qmax: 15,
        };
        let expected = encode_with_c(&blob, &loads, quantizer);
        assert!(
            expected[FRAMES / 2..]
                .iter()
                .all(|payload| !payload.is_empty())
        );
        assert_eq!(
            encode_with_rust(Weights::Blob(&blob), &loads, quantizer),
            expected
        );
        #[cfg(feature = "builtin-weights")]
        assert_eq!(
            encode_with_rust(Weights::Builtin, &loads, quantizer),
            expected
        );
    }

    /// Returns a blob whose floats are half of those of the built-in weights.
    fn setup_halved_blob() -> Vec<u8> {
        let mut arrays = read_c_weights();
        for array in arrays.iter_mut().filter(|a| a.type_id == WEIGHT_TYPE_FLOAT) {
            for value in array.data.as_chunks_mut().0 {
                *value = (f32::from_ne_bytes(*value) / 2.0).to_ne_bytes();
            }
        }
        write_weights(&arrays)
    }

    #[test]
    fn a_blob_replaces_both_dred_models_like_c() {
        let blob = setup_halved_blob();
        let quantizer = Quantizer {
            q0: 4,
            dq: 3,
            qmax: 15,
        };
        let expected = encode_with_c(&blob, &[0], quantizer);
        assert_eq!(
            encode_with_rust(Weights::Blob(&blob), &[0], quantizer),
            expected
        );
    }

    /// The weights of the DRED encoder and of the deep PLC.
    static ENCODER_WEIGHTS: LazyLock<Vec<WeightArray>> = LazyLock::new(|| {
        let other_models = ["dec_", "lace_", "nolace_", "bbwenet_"];
        let mut arrays = read_c_weights();
        arrays.retain(|array| {
            !other_models
                .iter()
                .any(|model| array.name.starts_with(model))
        });
        arrays
    });

    /// Returns whether C loads the models of the DRED encoder from `blob`.
    fn loads_in_c(blob: &[u8]) -> bool {
        assert!(blob.as_ptr().cast::<f32>().is_aligned());
        // SAFETY: the function takes no arguments.
        let size = unsafe { opus_dnn_dred_encoder_size() } as usize;
        let mut state = vec![0u64; size.div_ceil(8)];
        let enc = state.as_mut_ptr().cast();
        // SAFETY: `enc` points to a live allocation of at least the size of C's DRED encoder,
        // aligned for its pointers. `blob` holds the length passed and outlives the encoder.
        unsafe {
            dred_encoder_init(enc, 16000, 1);
            dred_encoder_load_model(enc, blob.as_ptr().cast(), blob.len() as i32) == 0
        }
    }

    proptest! {
        #[test]
        fn changed_sparse_indices_load_and_encode_like_c(
            record in any::<Index>(),
            at in any::<Index>(),
            change in change(),
        ) {
            let mut arrays = ENCODER_WEIGHTS.clone();
            let mut indices: Vec<_> =
                arrays.iter_mut().filter(|array| array.name.ends_with("_idx")).collect();
            let index = &mut record.get_mut(&mut indices).data;
            let at = 4 * at.index(index.len() / 4);
            change.apply(&mut index[at..at + 4]);
            let blob = write_weights(&arrays);
            let loads = DredEncoder::new().load_model(&arrays);
            prop_assert_eq!(loads, loads_in_c(&blob));
            if loads {
                let quantizer = Quantizer { q0: 4, dq: 3, qmax: 15 };
                prop_assert_eq!(
                    encode_with_rust(Weights::Blob(&blob), &[0], quantizer),
                    encode_with_c(&blob, &[0], quantizer)
                );
            }
        }
    }

    fn setup_encoder() -> Encoder {
        let mut encoder =
            Encoder::new(SampleRate::Hz16000, Channels::Mono, Application::Voip).unwrap();
        encoder.set_bitrate(Bitrate::try_from(32_000).unwrap());
        encoder.set_packet_loss(PacketLoss::try_from(20).unwrap());
        encoder
    }

    /// Codes `FRAMES` frames with DRED, and sets its duration, because a reset clears it.
    fn encode_with_dred(encoder: &mut Encoder) -> Vec<Vec<u8>> {
        encoder.set_dred_duration(DredDuration::try_from(100).unwrap());
        let packets: Vec<_> = (0..FRAMES)
            .map(|frame| {
                let mut packet = vec![0; 1500];
                let len = encoder.encode(&generate_frame(frame), &mut packet).unwrap();
                packet.truncate(len);
                packet
            })
            .collect();
        let last = Packet::parse(&packets[FRAMES - 1]).unwrap();
        assert!(!last.padding().is_empty(), "the last packet has DRED");
        packets
    }

    #[test]
    fn an_encoder_with_a_blob_codes_like_a_new_one_after_a_reset() {
        let mut encoder = setup_encoder();
        encoder.set_dnn_blob(&setup_halved_blob()).unwrap();
        let expected = encode_with_dred(&mut encoder);
        encoder.reset();
        assert_eq!(encode_with_dred(&mut encoder), expected);
    }

    #[cfg(feature = "builtin-weights")]
    #[test]
    fn an_encoder_with_built_in_weights_codes_like_a_new_one_after_a_reset() {
        let mut encoder = setup_encoder();
        let expected = encode_with_dred(&mut encoder);
        encoder.reset();
        assert_eq!(encode_with_dred(&mut encoder), expected);
    }

    #[test]
    fn every_quantizer_limit_encodes_like_c() {
        let blob = write_weights(&read_c_weights());
        // With `dq` 7 the quantizer grows by 1 per latent, so the last of `MAX_CHUNKS` reaches 15.
        const { assert!(MAX_CHUNKS == 8) };
        for qmax in 9..=15 {
            let quantizer = Quantizer { q0: 8, dq: 7, qmax };
            let expected = encode_with_c(&blob, &[0], quantizer);
            assert!(!expected[FRAMES - 1].is_empty());
            assert_eq!(
                encode_with_rust(Weights::Blob(&blob), &[0], quantizer),
                expected,
                "{quantizer:?}"
            );
        }
    }
}

fn detect_tiers() -> Vec<Arch> {
    let detected = select_arch();
    (0..=detected.level())
        .map(|level| detected.capped(level))
        .collect()
}

fn random_floats(rng: &mut TestRng, len: usize) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32()).collect()
}

/// Compares a dense layer, or a sparse one if `idx` lists its blocks.
fn assert_float_layer_matches_c(
    weights: Vec<f32>,
    idx: Option<Vec<i32>>,
    input: &[f32],
    outputs: usize,
    arch: Arch,
) {
    let inputs = input.len();
    let c_idx = idx.as_ref().map_or(ptr::null(), Vec::as_ptr);
    let weights_idx = idx.clone().map_or_else(SparseIndex::default, |idx| {
        SparseIndex::new(idx, outputs, inputs).expect("a valid index")
    });
    let nb_weights = match &idx {
        Some(_) => 32 * weights_idx.blocks(),
        None => inputs * outputs,
    };
    assert_eq!(weights.len(), nb_weights);

    let mut expected = vec![0.0f32; outputs];
    // SAFETY: `SparseIndex::new` accepted the index, so its blocks lie within `inputs` and
    // `outputs`, and a null index makes the layer dense. The assertion above confirms that
    // `weights` holds every weight C reads for either form. `input` holds `inputs` values,
    // `expected` holds `outputs`, and this CPU supports `arch`'s level.
    unsafe {
        c::opus_dnn_compute_float_layer(
            expected.as_mut_ptr(),
            weights.as_ptr(),
            c_idx,
            input.as_ptr(),
            inputs as i32,
            outputs as i32,
            arch.level(),
        );
    };
    let layer = LinearLayer {
        float_weights: weights.as_slice().into(),
        weights_idx,
        nb_inputs: inputs,
        nb_outputs: outputs,
        ..Default::default()
    };
    let mut actual = vec![0.0f32; outputs];
    layer.compute(&mut actual, input, arch);
    assert_eq!(actual, expected, "{outputs} outputs, {arch:?}");
}

// C chooses the dense kernel, and the block sizes within it, by the number of rows.
#[test]
fn dense_float_layers_match_c_at_every_tier() {
    const INPUTS: usize = 37;
    let mut rng = TestRng::from_iseed(0xde45e);
    for arch in detect_tiers() {
        for outputs in 1..=64 {
            for _ in 0..20 {
                let weights = random_floats(&mut rng, INPUTS * outputs);
                let input = random_floats(&mut rng, INPUTS);
                assert_float_layer_matches_c(weights, None, &input, outputs, arch);
            }
        }
    }
}

/// Returns the index of a sparse layer with about half of the blocks, and their number.
fn random_index(rng: &mut TestRng, inputs: usize, outputs: usize) -> (Vec<i32>, usize) {
    let mut idx = Vec::new();
    let mut blocks = 0;
    for _ in 0..outputs / 8 {
        let used: Vec<i32> = (0..inputs as i32)
            .step_by(4)
            .filter(|_| rng.next_f32() > 0.0)
            .collect();
        idx.push(used.len() as i32);
        blocks += used.len();
        idx.extend(used);
    }
    (idx, blocks)
}

// Only the DRED models have sparse layers, so the PLC tests above never reach these kernels.
#[test]
fn sparse_float_layers_match_c_at_every_tier() {
    const INPUTS: usize = 64;
    const OUTPUTS: usize = 48;
    let mut rng = TestRng::from_iseed(0xd4ed);
    for arch in detect_tiers() {
        for _ in 0..200 {
            let (idx, blocks) = random_index(&mut rng, INPUTS, OUTPUTS);
            let weights = random_floats(&mut rng, 32 * blocks);
            let input = random_floats(&mut rng, INPUTS);
            assert_float_layer_matches_c(weights, Some(idx), &input, OUTPUTS, arch);
        }
    }
}

/// Compares a dense layer, or a sparse one if `idx` lists its blocks.
fn assert_int8_layer_matches_c(
    weights: Vec<i8>,
    idx: Option<Vec<i32>>,
    input: &[f32],
    scale: Vec<f32>,
    arch: Arch,
) {
    let (inputs, outputs) = (input.len(), scale.len());
    let c_idx = idx.as_ref().map_or(ptr::null(), Vec::as_ptr);
    let weights_idx = idx.clone().map_or_else(SparseIndex::default, |idx| {
        SparseIndex::new(idx, outputs, inputs).expect("a valid index")
    });
    let nb_weights = match &idx {
        Some(_) => 32 * weights_idx.blocks(),
        None => inputs * outputs,
    };
    assert_eq!(weights.len(), nb_weights);
    // C reads whole groups of 16 inputs.
    let mut c_input = input.to_vec();
    c_input.resize(inputs.next_multiple_of(16), 0.0);

    let mut expected = vec![0.0f32; outputs];
    // SAFETY: `SparseIndex::new` accepted the index, so its blocks lie within `inputs` and
    // `outputs`, and a null index makes the layer dense. The assertion above confirms that
    // `weights` holds every weight C reads for either form. `c_input` holds `inputs` values and
    // the rest of the last group, `scale` and `expected` hold `outputs`, and this CPU supports
    // `arch`'s level.
    unsafe {
        c::opus_dnn_compute_int8_layer(
            expected.as_mut_ptr(),
            weights.as_ptr(),
            scale.as_ptr(),
            c_idx,
            c_input.as_ptr(),
            inputs as i32,
            outputs as i32,
            arch.level(),
        );
    };
    let layer = LinearLayer {
        weights: weights.as_slice().into(),
        weights_idx,
        scale,
        nb_inputs: inputs,
        nb_outputs: outputs,
        ..Default::default()
    };
    let mut actual = vec![0.0f32; outputs];
    layer.compute(&mut actual, input, arch);
    assert_eq!(actual, expected, "{inputs} inputs, {arch:?}");
}

/// Returns weights of which a quarter are -128.
fn random_weights(rng: &mut TestRng, len: usize) -> Vec<i8> {
    (0..len)
        .map(|_| match rng.next_u32() % 4 {
            0 => i8::MIN,
            _ => rng.next_u32() as i8,
        })
        .collect()
}

/// Returns inputs of which half become -128 in 8 bits, or none.
fn random_inputs(rng: &mut TestRng, len: usize) -> Vec<f32> {
    let has_minimum = rng.next_f32() > 0.0;
    (0..len)
        .map(|_| match rng.next_f32() {
            x if has_minimum && x > 0.0 => -128.0 / 127.0,
            x => x,
        })
        .collect()
}

/// Returns the levels of this CPU whose 8-bit kernels exist in C.
fn detect_int8_tiers() -> impl Iterator<Item = Arch> {
    // On aarch64, C uses NEON at every level, and DOTPROD if the target always has it.
    let lowest = match () {
        () if cfg!(not(target_arch = "aarch64")) => 0,
        () if cfg!(target_feature = "dotprod") => 4,
        () => 3,
    };
    detect_tiers()
        .into_iter()
        .filter(move |arch| arch.level() >= lowest)
}

// The sum of two products overflows 16 bits only if both inputs and both weights are -128.
#[test]
fn dense_int8_layers_match_c_at_every_tier() {
    const OUTPUTS: usize = 24;
    let mut rng = TestRng::from_iseed(0x18de);
    for arch in detect_int8_tiers() {
        // The kernels keep more than 384 inputs in a larger buffer.
        for inputs in (4..=136).step_by(4).chain([380, 384, 388, 400]) {
            for _ in 0..20 {
                let weights = random_weights(&mut rng, inputs * OUTPUTS);
                let input = random_inputs(&mut rng, inputs);
                let scale = random_floats(&mut rng, OUTPUTS);
                assert_int8_layer_matches_c(weights, None, &input, scale, arch);
            }
        }
    }
}

#[test]
fn sparse_int8_layers_match_c_at_every_tier() {
    const INPUTS: usize = 64;
    const OUTPUTS: usize = 48;
    let mut rng = TestRng::from_iseed(0x185b);
    for arch in detect_int8_tiers() {
        for _ in 0..200 {
            let (idx, blocks) = random_index(&mut rng, INPUTS, OUTPUTS);
            let weights = random_weights(&mut rng, 32 * blocks);
            let input = random_inputs(&mut rng, INPUTS);
            let scale = random_floats(&mut rng, OUTPUTS);
            assert_int8_layer_matches_c(weights, Some(idx), &input, scale, arch);
        }
    }
}

#[test]
fn int8_layers_with_two_minima_match_c_at_every_tier() {
    const OUTPUTS: usize = 8;
    for arch in detect_int8_tiers() {
        for inputs in (8..=48).step_by(4) {
            let blocks = inputs as i32 / 4;
            let idx: Vec<i32> = iter::once(blocks)
                .chain((0..blocks).map(|block| 4 * block))
                .collect();
            // In 16 bits, C adds the products of neighbors, and the kernels those of inputs 4 apart.
            for distance in [0, 1, 4] {
                for first in 0..inputs - distance {
                    let mut input = vec![-1.0; inputs];
                    input[first] = -128.0 / 127.0;
                    input[first + distance] = -128.0 / 127.0;
                    for idx in [None, Some(idx.clone())] {
                        let weights = vec![i8::MIN; inputs * OUTPUTS];
                        assert_int8_layer_matches_c(weights, idx, &input, vec![1.0; OUTPUTS], arch);
                    }
                }
            }
        }
    }
}
