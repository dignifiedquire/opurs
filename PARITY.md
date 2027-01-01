# Parity with libopus

opurs aims to match its C reference exactly: identical encoder bytes and decoder
samples for every public API path, feature and SIMD tier. This file records what
is ported, how each part is compared with the C reference, and what is not
compared yet.

## Reference

The C reference is upstream commit `02ba31e1` of 2026-12-12, 139 commits after 1.6.1.
It is vendored in `libopus-sys/opus`, and `libopus-sys` builds it with:

- float build, without `FIXED_POINT` or `FLOAT_APPROX`
- `-ffp-contract=off` and a strict floating-point model (`/fp:strict` on MSVC)
- runtime CPU detection, `ENABLE_HARDENING` and `ENABLE_OPUS_CUSTOM_API`
- `ENABLE_QEXT` with the `qext` feature. It also changes some computations in CELT, in
  C as in opurs, so the output without the extension can differ too.
- deep PLC, DRED and OSCE (including BWE) with the `dnn` feature of `opurs-tools`

These commits change packets or decoded samples, so the output differs from that of 1.6.1.
The others change no packet and no decoded sample that 1.6.1 defines.

| Upstream | What it changes |
|---|---|
| a3f0ec02 | The CELT encoder looks for silence and clipping in the whole frame when it codes stereo input as mono, where 1.6.1 reads only the first half. |
| 2825044c | The CELT encoder drops the pitch gain of a very short period when a shorter lag correlates as well, as low-frequency noise does. |
| f8f99516 | Above 320 bytes per frame, the CELT encoder allocates more bits to the lowest band. |
| 02ba31e1 | The de-emphasis adds the constant against denormals before the filter memory in every loop. |
| b3ef6034 | The DRED encoder converts its input to 16 bits before it upsamples from 8, 12 or 24 kHz, so loud input does not clip. |
| f8a36de4 | A DRED payload can hold the oldest latent of the buffer. |
| e488a1b1 | The DRED encoder reads all samples of stereo frames above 20 ms. The commit also clears the OSCE features completely and restores C's stack after a repacketizer error, which changes no output. |
| a47aa584, 831277c0 | The silence scan of the DRED encoder ends at the oldest latent and does not read past the voice activity history. |
| 03647f52 | The SILK encoder adds more noise to the signal energy when it computes the prediction, because low periodic noise made the prediction unstable. Almost every SILK packet changes. |
| bafd40dc | The SILK encoder converts both channels to 16 bits before it downmixes them. 1.6.1 converts their sum, which clips the mono signal at half of full scale. |
| 0145a624 | When the SILK encoder changes its internal rate at the first mono frame after stereo, it no longer mixes in the output of the second channel's resampler, which still runs at the old rate. |
| 212d66c2 | The AVX2 delayed-decision quantizer rounds without overflow, also for a residual close to `i32::MAX`. |
| 5a8a2be8, 9bb5c28c | A DRED parse decodes as many latents as the requested duration and the offset of the DRED data need. 1.6.1 adds a fixed 20 ms instead of the offset. |
| 3da9f7a6 | Decoding from DRED data that is not processed returns `OPUS_BAD_ARG`. 1.6.1 conceals as for a lost packet. |
| 4f9a2708 | A DRED parse limits latents to -1024 to 1024. Only crafted packets hold larger ones. |
| 6f60dab4 | QEXT codes up to 14 extra bits in the base bands, where 1.6.1 stops at 12. This changes the format of the payload. |
| f03cebaf, 689009db | QEXT computes its bit budgets from the position of its own coder and the fine energy bits of each band. This changes the format of the payload. |
| b22df9ee, b894f0bc, 4ecb372e | The size of the QEXT payload no longer depends on the signal. Noise no longer spends most bits above 20 kHz, and a band gets more than 20 bits of resolution only when bits are left over. |
| 6a40d16f | The encoder does not search the rounding of the stereo angle in frames with a QEXT payload. |
| b9aae1c3 | The encoder uses the shorter of two codes for one value of the QEXT refinement. |
| 93ac0e06 | The decoder ignores a QEXT payload over 12000 bytes. 1.6.1 decodes it, and its bit budget overflows from 2^25 bytes on. |
| 43be5cce | 24-bit output is limited to twice full scale, and NaN becomes -16777216. |
| af3c8af9 | DRED features left from an earlier call do not affect the concealment of a later loss. |
| 228a0f85 | A CELT frame after a SILK frame with the bandwidth extension is decoded. 1.6.1 skips its audio and reports a wrong final range. |
| a186a194 | A reset clears the state of the bandwidth extension. In 1.6.1, the next stream continues from the old one. |
| 0b3a9fd0 | A decoder without OSCE models does not run the bandwidth extension. 1.6.1 runs the network without weights and can crash. |
| f1afc422 | The activation of the bandwidth extension scales the argument of its sine by 2 / pi, where 1.6.1 uses pi / 2. |
| 2ce024eb | The first concealed SILK frame continues the output of OSCE. A decoder with all models changes only for samples of -32768, because deep PLC replaces that frame wherever OSCE enhances. |
| 316c675f | OSCE builds without deep PLC, so `osce` alone conceals with the classic code. |
| 2f0c23c5 | At very low bitrates, the encoder codes a frame with SILK alone where hybrid mode leaves CELT 500 bits per second or less. |
| 6b43d3b7 | A packet of several frames has at most six times the size of the largest frame. At the maximum constant bitrate, 1.6.1 pads it to the whole buffer of the caller. |
| 7ccc7164 | CELT does not predict the first frame, nor the frame after one that DTX dropped. |
| 564b7243 | CELT restarts after hybrid frames that the DTX of SILK dropped. |
| 70f1c41d, b587a66d | The encoder keeps its mode and the bandwidth of SILK while DTX is active. |
| 20d68ddd | The encoder switches to CELT without a last SILK frame where that frame has no space for the redundant CELT part. |
| 423b2ec8 | The projection encoder mixes with new matrices for the orders 1 to 5. The demixing matrix is the transposed mixing matrix, and its gain is always 0. In 1.6.1, order 2 has a gain of 11.9 dB. |
| 9bac46c8 | Creating a projection encoder returns `OPUS_UNIMPLEMENTED` for an Ambisonics order without a matrix, and `OPUS_BAD_ARG` for a channel count of no order or for another mapping family. 1.6.1 returns `OPUS_ALLOC_FAIL` in all these cases. |
| a136e7f0, c9762778 | A repacketizer range that starts or ends inside a packet keeps the extensions of its frames. 1.6.1 drops them or returns `OPUS_BAD_ARG`. |
| c9db67d6 | An extension with an ID below 32 and no payload counts once per frame, and repeated ones are ignored. |
| 0047a38d | A repacketizer returns `OPUS_INVALID_PACKET` for malformed extensions in the padding of a queued packet, where 1.6.1 returns `OPUS_INTERNAL_ERROR`. |
| 387b169f | After a loss at 96 kHz, the CELT decoder prepares the overlap with the next packet with the pitch filter for 96 kHz. 1.6.1 uses the one for 48 kHz there. |
| f09f9229 | The noise that conceals a loss starts at a level that depends on the time since the last packet, and falls at the same rate for every frame size. |
| 11c0e9ea, ebe2f1eb, 3b1da2c6, 5c7a01ef, 251d657e | The CELT concealment repeats several pitch periods together if their energies are similar. It keeps the decay from the start of the loss, gets quieter only after one pitch period, and overlaps its start with the end of the last packet. |
| 94c78ac2 | At 96 kHz, the CELT concealment predicts the signal up to a gain of 45 dB instead of 30 dB. |
| de57d490 | At 96 kHz, the decoder fades between SILK and CELT over 2.5 ms. 1.6.1 switches without a fade. |
| 85f943da | The CELT decoder clears the state of the deep PLC when its concealment becomes neural, and then gives it the last 40 ms of audio. DRED features that wait in the queue stay. |
| a8e93f5a | A loss after at least 150 ms of received audio starts the prediction of the deep PLC with a cleared state. |
| 7c734c1d | The feature extraction of the deep PLC starts with a cleared state after a gap in its input. A decoder reset keeps the PitchDNN weights of the caller, where 1.6.1 returns to the built-in ones. |
| f5247d6f | The vocoder of the deep PLC starts each loss with a cleared state. |
| 28796b57 | The vocoder keeps its pitch period between 32 and 256 samples. |
| 431e82cf | The scalar exponential of the DNN code returns 0 for inputs up to -50 and for NaN, and it limits larger inputs to 50, as the SSE2 and AVX2 forms do. Only targets without SSE2 and NEON use it. |
| 06925511, 8207ebba | On aarch64, the pitch filter and the de-emphasis use NEON kernels that fuse multiply-adds. With `qext`, the de-emphasis of stereo stays scalar. |
| a7e9d771, 4c372361 | On aarch64, the inverse MDCT uses a NEON kernel that fuses multiply-adds. Its twiddles are those of the scalar code. |

The QEXT payload of the reference has another format than that of 1.6.1, with the
same extension number, so a decoder cannot tell them apart. QEXT packets need a
decoder with the same format. Without the payload (`Extensions::Disabled`), each
version decodes the packets of the other.

The vendored tree leaves out upstream's `.github`, `doc`, `scripts` and `training`
folders and the files `.gitignore`, `.gitmodules` and `update_version`.
`scripts/check_vendored_opus.sh` compares all other files with those of the commit, also
in CI.

## Legend

- `[x]` ported, `[ ]` not ported
- **lockstep**: a proptest harness drives opurs and C with the same random
  operations and compares every return code, every output byte or sample, and
  each getter that both sides have (`opurs-tools/tests/*_c_parity.rs`). A random
  case runs at one C arch level, drawn from those the machine can run
- **vectors**: the IETF and xiph test vectors through `run_vectors2`, bit-exact
- **unit**: targeted tests against C or ports of upstream's own tests
- **none**: not compared with C

## Features

- [x] Decoder (`opurs::Decoder`): SILK, CELT and hybrid, 8 to 48 kHz, i16, i24 and
  f32 output, gain, complexity, phase inversion, extensions and reset.
  **lockstep**, **vectors**
  - [x] Classic packet loss concealment. **lockstep**
  - [x] In-band FEC (LBRR). **lockstep**
  - [x] Deep PLC, SILK and CELT neural concealment. **lockstep** (`dnn`)
  - [x] DRED parse, process and decode. **lockstep** (`dnn`)
    - [ ] Parse rates other than the Opus rates, and negative sample counts
      and offsets. C takes them, and the typed API cannot express them.
  - [x] OSCE LACE and NoLACE. **lockstep** (`dnn`)
  - [x] OSCE bandwidth extension. **lockstep**, **vectors**, **unit** (`opurs-tools/tests/osce_bwe_features.rs`)
  - Deviation in LACE, NoLACE and the bandwidth extension: an infinite or NaN
    sample inside the adaptive convolution makes up to 16 more samples before it
    NaN in C, which pads its kernels of 16 values with zeros to 32. Only weights
    that overflow can produce such a sample. **none**
  - Deviation in the softmax activation, and in Swish on 32-bit ARM: for an input
    with a NaN, the bits of the NaN in the output can differ from those in C, but
    no model uses them. **none**
  - [x] 96 kHz output and QEXT payloads (`qext`), including damaged
    payloads. **lockstep**, **vectors**
  - [x] Built-in DNN weights, loaded at creation as upstream does
    (`builtin-weights`), weight blobs (`set_dnn_blob`), and a decoder without
    weights. **lockstep**, **unit** (`opurs-tools/tests/dnn_weights.rs`,
    `opurs-tools/tests/dnn_blob_c_parity.rs`, `opurs-tools/tests/osce_blob_c_parity.rs`,
    `opurs-tools/tests/opus_demo_backends.rs`)
  - Deviation in `set_dnn_blob`: opurs returns `Error::BadArg` for a blob that
    lacks the float weights of a layer without quantized ones. **unit**
    (`tests/dnn_integration.rs`)
- [x] Encoder (`opurs::Encoder`): all five applications, every public control,
  8 to 48 kHz input (96 kHz with `qext`), i16, i24 and f32 input, 2.5 to 120 ms
  frames, CBR, VBR, CVBR, DTX and FEC. **lockstep**, **vectors**
  - [x] 24-bit samples up to the limits of `i32`, and floats of any bits, such
    as NaN, infinite and subnormal ones. **lockstep**
  - [ ] `OPUS_SET_VOICE_RATIO`, a private request. C drops its value at the next
    frame that is not silent.
  - `RateControl` joins C's flags for VBR and its constraint. The harness holds
    the two flags for opurs, so it does not compare opurs where C rejects a flag
    or reports the constraint of a CBR encoder. It compares the packets of all
    three modes.
  - [x] DRED encoding. **lockstep** (`dnn`)
  - [x] QEXT encoding (`OPUS_SET_QEXT`), including the multistream and
    custom encoders. **lockstep**
- [x] Multistream encoder and decoder, mapping families 1 (surround),
  2 (ambisonics) and 255. **lockstep**, **vectors**
  - [x] Decoder layouts with repeated, missing and silent channels.
    **lockstep**
  - Deviation in `set_frame_duration`: C stores an invalid duration and fails at
    the next encode, and opurs rejects it at once. **none**
- [x] Projection encoder and decoder (ambisonics with mixing matrices, mapping
  family 3). **lockstep**, **vectors**
  - [x] Decoding to fewer channels than the streams carry. **lockstep**
  - [ ] Encoding of the orders 6 to 12, a build option of C that is off by
    default and in the reference
- [x] Packet parsing, padding, repacketizer, extensions and the split of
  multistream packets into streams. **lockstep**
  (`opurs-tools/tests/packet_c_parity.rs`)
  - [x] `packet::add_extensions` also writes the extensions if the buffer has the
    length of the packet, where C's internal `opus_packet_pad_impl` drops them
    without an error. After an error, the buffer still holds the packet, where C
    can overwrite it. **unit**
- [x] Custom API (`custom::Encoder`, `custom::Decoder`) for the static
  modes. **lockstep** (`opurs-tools/tests/custom_c_parity.rs`), on aarch64 only with `qext`
  - [x] `custom::Encoder::encode_float` returns `Error::BadArg` for a frame with
    a NaN, where C built with hardening, its default, aborts. **unit**
  - [x] `custom::EndBand` holds 13 to 21 bands, and a header needs all 21,
    where C also takes fewer. A mono encoder rejects two stream channels, which
    C accepts. **unit**
  - [ ] Custom controls that stay out: start band, input clipping, LFE, energy
    mask, mode, error flag and decoder complexity. They are internal in C too,
    except the complexity, which has no effect here.
  - [ ] `CUSTOM_MODES` (arbitrary sample rates and frame sizes); the C
    reference is built without it
- [ ] Fixed-point build (`FIXED_POINT`)
- [ ] `FLOAT_APPROX` build
- [ ] `ENABLE_PFA` build, with another algorithm for the MDCT
- [ ] Build without the bitstream fixes from RFC 8251 (`--disable-rfc8251`)
- [ ] Built-in DNN models with float weights in place of 8-bit ones (`--enable-dnn-debug-float`)

## SIMD tiers

The harnesses cap both sides to the same C arch level, so every tier is
compared on one machine.

| Architecture | C arch levels | Compared |
|---|---|---|
| x86, x86_64 | 0 scalar, 1 SSE, 2 SSE2, 3 SSE4.1, 4 AVX2 | lockstep at every level |
| aarch64 | 3 NEON, 4 DOTPROD | lockstep at 3 and 4. Upstream's aarch64 builds presume NEON and opurs always selects it, so levels 0 to 2 never run on aarch64. The scalar code is compared at x86 level 0 |
| i686 | 0 to 4 | lockstep at every level against a gcc-built reference; vectors against a clang-built reference |
| 32-bit ARM | 0 scalar, 1 EDSP, 2 MEDIA, 3 NEON, 4 DOTPROD | lockstep at levels 0 to 2, which run the scalar code, and at level 3 with the feature `nightly`. opurs has no level 4 and gives the output of level 3 on CPUs with DOTPROD |
| WebAssembly | none | libopus has no kernels for `simd128`. Those of opurs return the scalar results, and the [digests](#webassembly) are the same with and without them |

`opurs-tools/tests/mdct_c_parity.rs` also compares the forward and the inverse MDCT with C directly.
The inverse of opurs runs at every level, and C runs at its highest level each time, because a C
build has only one inverse. On aarch64, `opurs-tools/tests/celt_neon_c_parity.rs` compares the
kernels of the pitch filter and the de-emphasis with C directly, with both sides at every level.
`opurs-tools/tests/silk_resampler_c_parity.rs` does so for the resampler of SILK, at all its rates.

The harnesses build opurs with the feature `__internals`, which can cap the level and has the kernels
of every level. Other builds leave out the kernels that no CPU of the target needs.
`opurs-tools/tests/shipped_c_parity.rs` also codes fixed streams with the build that users get, and
compares the output with that of C at the highest level of the machine. The streams include QEXT,
and the DNN features if the build has their weights. On aarch64 this test cannot see a wrong choice
between NEON and DOTPROD, because both have the same output in all its streams.

On x86_64, the packets of an encoder with SSE2 can depend on the CPU, as in libopus. The PVQ search
uses the instructions `rcpps` and `rsqrtps`, and Intel and AMD CPUs return different approximations.
The neural networks also use `rcpps`, so with DNN features the samples of a decoder can depend on the
CPU too. Without these features they do not.

Three tests compare intermediate values, because a small error in them seldom changes a packet. They
use random audio at one level, and keep a state of their own on each side:

- `opurs-tools/tests/celt_analysis_c_parity.rs`: the tone and the transient that CELT finds in a
  frame, and the band energies of surround audio relative to their masks.
- `opurs-tools/tests/tonality_c_parity.rs`: the state and the result of the tonality analysis after
  every call.
- `opurs-tools/tests/silk_frame_c_parity.rs`: the pitch lags, noise shaping filters, prediction
  coefficients and gains of every SILK frame, one step at a time. It also compares the warped
  autocorrelation at every level, with windows whose sums show the order of the additions.

With the feature `hot-functions`, which these tests need, the encoder and multistream harnesses also
compare the state that each encoder keeps between packets. It holds the memories of the filters, the
band energies, the decisions of the last frame, the VBR values and the memories of the surround
analysis.

An error in the last digit can still pass them if the value only decides a comparison or is rounded.

On aarch64, libopus uses its NEON de-emphasis for stereo only if it is built without QEXT and
without the custom API, as it is by default. The scalar loop of other builds returns slightly
different samples. opurs has the kernel without `qext`, except in `custom::Decoder`, and the reference
for aarch64 without `qext` has no custom API.

On aarch64, C's NEON limiter does not find a peak in its blocks of 16 samples if one of them holds a
NaN, so the soft clip of C then leaves samples above 1 in the frame. On 32-bit ARM, C still finds a
peak at an odd index if every NaN is at an even index. opurs always finds the peak, as the scalar code
of C does.

An empty packet returns `Error::InvalidPacket`, because RFC 7845 (section 3) treats it as malformed.
The decode calls of C conceal a loss for it instead, as opurs does only for `Input::Lost`.

Creating a projection decoder with a matrix of more than 65004 bytes returns `Error::BadArg`, as
`opus_projection_decoder_init` does. `opus_projection_decoder_create` returns `OPUS_ALLOC_FAIL` for
it.

On 32-bit ARM, the compiler decides which output of C opurs matches:

| opurs | Output of C |
|---|---|
| stable compiler | C with NEON hidden, on every CPU |
| nightly compiler with the feature `nightly`, on a CPU with NEON | C with NEON, on a CPU with DOTPROD too |

On 32-bit ARM, opurs matches the DNN features of C built for NEON without an FMA unit. With one, as for VFPv4, ARMv8 or DOTPROD, C fuses the multiply-adds of float layers, and with DOTPROD built by clang it also rounds 8-bit inputs to the nearest, ties to even. Such builds return slightly different samples. Without NEON, C rounds a positive input of an 8-bit layer that overflows 32 bits to -1, and opurs to 0, but only huge weights can produce such an input.

With a flag such as `-C target-cpu=cortex-a9`, opurs can return 0 for a subnormal sample that C keeps.

Without the `simd` feature, the codec matches C at level 0. The DNN features do not on x86_64 and aarch64, because C selects its SSE2 or NEON kernels for them at compile time and has no scalar build there.

## Builds without std

Without std, opurs takes `exp`, `log`, `pow`, `sin` and similar functions from the `libm` crate, and C takes them from the platform. The last digits of the `f64` results can differ. opurs rounds each result to `f32`, or to an integer for the pitch period of the DNN code, and this hides the difference.

The `libm_sweep` tool compares the rounded results for every `f32` argument, and pitch periods up to 2^32, where the codec uses at most 256. It finds no difference with the math library of these systems:

| System | x86_64 | aarch64 |
|---|---|---|
| Linux with glibc | 2.39, 2.41 | 2.39 |
| Linux with the musl of Rust's targets | yes | yes |
| Windows | Server 2025 | 11 |
| macOS | 15, and 27 under Rosetta | 27 |

On x86_64, glibc, Windows and macOS run other code on a CPU without FMA, and the tool covers both. On macOS, the run without FMA is the one under Rosetta. No other system was swept, for example 32-bit x86 and ARM, Android, iOS and other versions of glibc.

CI repeats the sweep every night on Linux with glibc on aarch64, which finds changes in the `libm` crate and in the glibc of the runner. The other systems were run by hand. The lockstep harnesses compare a build without std with C in CI, but a difference in the last digit can pass them.

## WebAssembly

No C reference is built for WebAssembly, so the comparison has two steps. Both use the fixed streams in `tests/test_common/streams.rs`, 47 of them and 49 with `qext`:

1. `opurs-tools/tests/output_digests_c_parity.rs` codes the streams natively with opurs and C at level 0. It compares every packet and sample, and checks a digest of them for each stream.
2. `tests/output_digests.rs` checks the same digests on WebAssembly.

For these streams, opurs on WebAssembly therefore returns the output of C at level 0. They cover every mode at every complexity, changes of the mode, every application, all sample rates and sample formats, mono, stereo, surround and Ambisonics, losses, FEC and DTX, and with `qext` also 96 kHz, there only with `f32` samples. The digests are those of builds without DNN features. Also without a model, `deep-plc` changes the concealment, and `osce` raises SILK samples of -32768 to -32767. With DNN features, the first step still compares the streams with C, and the second does not run. No test compares the output of the DNN models on WebAssembly.

Only the math library differs between the platforms. On `wasm32-unknown-unknown`, std has the `libm` of Rust's `compiler-builtins`, and on `wasm32-wasip1` the one of wasi-libc. The last digits of its `f64` results for `acos`, `cos`, `exp`, `log`, `log10`, `pow` and `sin` can differ from those of the C reference. The comparison of `libm_sweep` was run by hand for both targets, and finds no difference from the `libm` crate after the rounding to `f32`.

- Every encoder calls these functions, so a difference could reach the packets of all streams.
- The decoder calls `exp` and `cos` for hybrid and CELT frames, and none for SILK frames.
- Only LACE calls `sin`, so it cannot reach these streams.

## Where the comparisons run

| Where | What |
|---|---|
| CI, every pull request | lockstep harnesses with `dnn` and `qext` on Linux x86_64, macOS arm64, Windows x86_64 and Linux i686 (gcc), 256 cases each, on Linux x86_64 also with overflow checks and debug assertions, and on Linux and Windows x86_64 also without std. Vectors on Linux x86_64, macOS arm64 and Windows x86_64 (classic with and without `qext`, multistream, projection, qext, qext-fuzz, dred-opus). Quick vectors on i686 Linux and Windows. On 32-bit ARM Linux with NEON hidden, the lockstep harnesses with 256 cases each and the quick vectors. With a nightly compiler, the lockstep harnesses also with NEON visible. On a runner that needs QEMU, the harnesses run 32 cases each and the vectors do not run. The lockstep harnesses also run unoptimized on Linux x86_64 and aarch64, against C built by clang, in the coverage job. The nine fuzzers (`fuzz/`) with `dnn` and `qext` for 60 s each on Linux x86_64. The digests of the fixed streams on WebAssembly |
| CI, main and nightly | the above, plus Intel macOS (lockstep harnesses, tests and quick vectors), macOS arm64 without std and the macOS DNN jobs. Nightly, the harnesses run 5,000 cases each, except on 32-bit ARM, and the fuzzers 10 min each. Only nightly, the digests on WebAssembly also run unoptimized and with `qext` |
| Before each merge, by hand | lockstep harnesses at 3,000 to 10,000 cases on aarch64, on x86 levels 0 to 3 under Rosetta, and on a Linux AVX2 host for level 4, with and without `qext` and `dnn` |

## Not compared yet

- aarch64 on Android, iOS and Windows, and 32-bit ARM on Android. CI checks or
  builds these targets. It compares aarch64 with C on macOS and Linux, and
  32-bit ARM on Linux.
- `custom::Encoder` and `custom::Decoder` on aarch64 without `qext`, because the
  reference has no custom API there.
- Output after a weight blob that lacks a layer of the deep PLC or DRED models,
  if complete models were loaded before. C replaces the layers up to the missing
  one, and opurs keeps all models loaded before.
- DRED of an encoder that loaded a weight blob, after a reset. opurs keeps both
  models of the blob. C keeps its RDOVAE encoder, but has no PitchDNN model
  without built-in weights, and the built-in one with them. The second case shows
  only in C's inner functions, because `OPUS_SET_DNN_BLOB` does not exist in a C
  build with built-in weights.
- The surround mask in an encode of a single stream. C has a mask only during an
  encode of all streams, and opurs uses the last one.
- 32-bit x86 and 32-bit ARM without std. CI compares only builds with std there.

## Upstream behavior kept for exactness

opurs reproduces these upstream behaviors so that its output stays identical:

- The projection encoder's 24-bit entry point analyzes its input through
  `downmix_int`, which reads 32-bit samples as 16-bit halves.
- The NEON delayed-decision quantizer sums two harmonic shaping taps with
  `silk_ADD32`. On aarch64, opurs evaluates an overflow in 64 bits, as clang's
  optimized builds do. gcc wraps to 32 bits, so its output can differ there. On
  32-bit ARM, opurs wraps as gcc does.
- On 32-bit x86, the C library returns `log` with 80 bits. An optimized build of
  opurs rounds it to `f32` at once, as C built by clang with its default flags
  does. C built for SSE2 by gcc, or by clang with `-ffp-model=strict` as in CI,
  rounds it to `f64` first. With glibc, the last bit differs for five of all
  `f32` arguments, and the tonality analysis can reach such an argument.
  Logarithms in OSCE and in the Burg cepstrum of deep PLC and DRED can differ in
  the same way.
- Where upstream's 32-bit arithmetic overflows (for example the CBR budget at
  96 kHz), opurs wraps, as optimized C builds do.
- On crafted QEXT payloads, upstream's decoder uses a band of its output as
  scratch space, so dual stereo overwrites that band; opurs reproduces this.
- When the budget leaves no room for CELT, the reported final range keeps
  CELT's previous value, as upstream's does.
- At the SSE4.1 DNN tier, the exponential behind `ACTIVATION_EXP` and the
  softmax still rounds `x - 0.5` instead of taking a true floor, because
  upstream's SSE4.1 test checks a macro no compiler defines. opurs does the same.
- At the SSE4.1 DNN tier, the int8 dot product uses SSSE3's saturating pair
  sums, as gcc and clang build it. An MSVC build of upstream does not define
  `__SSSE3__` and uses the exact SSE2 sums there, so its DNN output at that tier
  can differ from gcc, clang and opurs. It does not define `__FMA__` either, so
  its AVX2 DNN kernels round each multiplication, where gcc, clang and opurs fuse
  it with the addition. CI builds the C reference with clang on every platform.
  On x86_64 Macs the compilers enable SSE4.1 for the whole build, so upstream and
  opurs saturate at the lower tiers too. A `-Ctarget-cpu` with SSE4.1 does the same
  to opurs on other systems, but `libopus-sys` builds C without that option.
