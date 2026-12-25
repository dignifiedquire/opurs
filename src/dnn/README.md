# DNN Subsystem

Neural network inference engine for Opus, ported from the upstream C
implementation in `dnn/`. Provides three codec enhancements:

- **Deep PLC** — Neural packet loss concealment using LPCNet/FARGAN vocoder
- **DRED** — Deep REDundancy coding via RDOVAE for loss recovery
- **OSCE** — Online Speech Coding Enhancement (LACE and NoLACE adaptive filtering)

## References

- J.-M. Valin, J. Skoglund, [LPCNet: Improving Neural Speech Synthesis Through Linear Prediction](https://jmvalin.ca/papers/lpcnet_icassp2019.pdf), *Proc. ICASSP*, 2019.
- J.-M. Valin et al., [Neural Speech Synthesis on a Shoestring](https://jmvalin.ca/papers/improved_lpcnet.pdf), *Proc. ICASSP*, 2022.
- J.-M. Valin et al., [Real-Time Packet Loss Concealment With Mixed Generative and Predictive Model](https://jmvalin.ca/papers/lpcnet_plc.pdf), *Proc. INTERSPEECH*, 2022.
- J.-M. Valin et al., [Low-Bitrate Redundancy Coding of Speech Using a Rate-Distortion-Optimized Variational Autoencoder](https://jmvalin.ca/papers/valin_dred.pdf), *Proc. ICASSP*, 2023.

## Module Layout

```
dnn/
├── layers.rs            # Layer types and their inference (dense, GRU, Conv1D, Conv2D, GLU)
├── weights.rs           # Weight arrays, the blob format and the built-in models
├── kernels.rs           # Matrix and activation kernels without SIMD
├── simd.rs              # Kernels that choose the instruction set at runtime (feature: simd)
├── simd/                # x86 and aarch64 kernels
├── spectrum.rs          # FFT and DCT
├── spectrum/
│   └── cepstrum.rs      # Band energies, LPC and cepstral analysis (feature: deep-plc)
├── burg.rs              # Burg's method for LPC estimation
├── features.rs          # Features for deep PLC and DRED (uses PitchDNN)
├── plc.rs               # Deep PLC model, state and concealment (uses FARGAN)
├── spectrum_tables.rs   # FFT, window and DCT tables
├── pitchdnn.rs          # PitchDNN: neural pitch estimator
├── fargan.rs            # FARGAN: neural vocoder for speech synthesis
├── pitchdnn_data.rs     # [generated] PitchDNN weights (28 arrays)
├── fargan_data.rs       # [generated] FARGAN weights (66 arrays)
├── plc_data.rs          # [generated] PLC model weights (20 arrays)
├── dred/                # DRED subsystem (feature: dred)
│   ├── encoder.rs       # DRED encoder (DredEncoder)
│   ├── decoder.rs       # DRED decoder (DredDecoder, Dred)
│   ├── rdovae_enc.rs    # RDOVAE encoder network
│   ├── rdovae_dec.rs    # RDOVAE decoder network
│   ├── rdovae_enc_data.rs  # [generated] RDOVAE encoder weights (105 arrays)
│   ├── rdovae_dec_data.rs  # [generated] RDOVAE decoder weights (124 arrays)
│   ├── stats.rs         # Quantization statistics
│   ├── quantizer.rs     # Quantizer level of a DRED frame
│   └── config.rs        # DRED constants
├── osce.rs              # OSCE model loading, state and frame processing (feature: osce)
├── osce/
│   ├── features.rs      # Features for the OSCE models
│   ├── lace.rs          # LACE model
│   ├── nolace.rs        # NoLACE model
│   └── bbwenet.rs       # BBWENet model for bandwidth extension
├── osce_lace_data.rs    # [generated] LACE weights (42 arrays)
├── osce_nolace_data.rs  # [generated] NoLACE weights (104 arrays)
├── bbwenet_data.rs      # [generated] BBWENet weights (52 arrays)
└── adaptive_filter.rs   # Adaptive convolution, comb filter and shaping for OSCE (feature: osce)
```

## Feature Flags

| Feature    | What it enables                             | Depends on |
|------------|---------------------------------------------|------------|
| `deep-plc` | Deep PLC (plc, features, pitchdnn, fargan) | —          |
| `dred`     | DRED encoder/decoder + RDOVAE              | `deep-plc` |
| `osce`     | LACE/NoLACE speech enhancement             | —          |
| `dnn`      | All of the above                            | `deep-plc`, `dred`, `osce` |

## Weight Loading

Models require weight data to function. Two loading methods are available:

### Compiled-in weights (recommended)

With the `builtin-weights` feature, the weight data of the enabled features is
compiled directly into the binary from the `*_data.rs` files (~4.2 MB total
across all models). Encoders and decoders load it at creation, as upstream does,
so no call is needed:

```rust
// Loads the DRED encoder models (requires "dred").
let encoder = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)?;

// Loads the deep PLC and OSCE models of the enabled features.
let decoder = Decoder::new(SampleRate::Hz48000, Channels::Mono)?;
```

Each model is built once per process and shared by every encoder and decoder.
`load_dnn_weights()` reinstalls the built-in models after a blob load.

### Runtime loading from blob

Alternatively, load weights from an external binary file at runtime:

```rust
let blob = std::fs::read("weights_blob.bin")?;
decoder.set_dnn_blob(&blob)?;
```

The blob format uses 64-byte headers per array with the "DNNw" magic. This is the
same format used by upstream libopus with `USE_WEIGHTS_FILE`.

## Activation Thresholds

DNN features activate based on decoder complexity:

| Complexity | Feature activated |
|------------|-------------------|
| >= 4       | OSCE bandwidth extension, if enabled with `set_osce_bwe` |
| >= 5       | Deep PLC          |
| >= 6       | OSCE (LACE)       |
| >= 7       | OSCE (NoLACE)     |

DRED encoding is controlled separately via `encoder.set_dred_duration()`.

## Regenerating Weight Data

The `*_data.rs` files are auto-generated from the upstream C weight arrays.
To regenerate after updating upstream libopus:

```bash
cargo run -p opurs-tools --features dnn --bin dnn_codegen
```

This extracts the compiled-in C weights via `libopus-sys` and emits Rust source.

## Training / Export

Model training and weight export use Python/PyTorch and live in the upstream
libopus repository only. They are not part of this Rust port. The ported Rust
code handles inference only.
