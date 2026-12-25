# Benchmarks

This document compares opurs with the builds of libopus that people ship. The numbers were
measured in December 2026 at commit `f04681b6`. Only those of the Xeon are from the older
commit `f2786b8d`.

All ratios are for opurs in Cargo's default release profile. An application that depends
on opurs gets this profile unless it sets its own.

## Summary

A ratio is the number of CPU cycles that opurs takes, divided by the number that C
takes. Below 1, opurs is faster. The table shows the lowest and the highest ratio of
all cases, on the EPYC for x86_64.

| C build | x86_64 | M4 |
|---|---|---|
| Chromium | 0.65 to 0.87 | 0.59 to 0.85 |
| Firefox | 0.47 to 0.79 | 0.62 to 0.71 |
| Debian, all cases except voice decoding | 0.58 to 0.75 | - |
| Debian, voice decoding | 0.36 to 0.49 | - |
| Arch, all cases except voice decoding | 0.58 to 0.75 | - |
| Arch, voice decoding | 0.36 to 0.48 | - |
| Homebrew | 0.58 to 0.76 | 0.55 to 0.74 |
| CMake | 0.59 to 0.74 | 0.76 to 0.91 |
| Android | - | 0.63 to 0.87 |

- On all three machines, opurs is faster than every C build in every case.
- The closest case on the EPYC is the decoding of 5.1 against Chromium, at 0.87. With the
  DNN features, NoLACE is closer, at 0.92. On the M4, the closest case is the decoding of
  projection against CMake, at 0.91.
- Voice decoding against Debian and Arch is so far ahead because their libraries compute
  the features for the speech enhancement even while the enhancement is off. opurs skips
  them. The builds without speech enhancement show the codec itself. These are Chromium,
  Firefox, Homebrew and CMake.

## Speed

Decoding runs at complexity 0, the default of libopus. For voice decoding against Debian
and Arch, opurs is built with the DNN features of their libraries, and none of them is
active. In all other cases it is built without DNN features. Firefox has no projection
API.

### x86_64: Intel Xeon Platinum 8358P, rustc 1.100.0, gcc 14.2, clang 19.1

This table is from the older commit `f2786b8d`.

| Case | Complexity | Chromium | Firefox | Debian | Arch | Homebrew | CMake |
|---|---|---|---|---|---|---|---|
| Encode voice, 12 kbps | 5 | 0.76 | 0.70 | 0.70 | 0.71 | 0.70 | 0.73 |
| Encode voice, 12 kbps | 10 | 0.67 | 0.50 | 0.66 | 0.65 | 0.65 | 0.70 |
| Encode voice, 32 kbps | 5 | 0.76 | 0.70 | 0.70 | 0.70 | 0.69 | 0.72 |
| Encode voice, 32 kbps | 10 | 0.68 | 0.53 | 0.66 | 0.65 | 0.66 | 0.69 |
| Encode music, 64 kbps | 5 | 0.64 | 0.57 | 0.55 | 0.56 | 0.59 | 0.55 |
| Encode music, 64 kbps | 10 | 0.71 | 0.65 | 0.62 | 0.62 | 0.65 | 0.62 |
| Encode music, 128 kbps | 5 | 0.68 | 0.62 | 0.59 | 0.60 | 0.62 | 0.58 |
| Encode music, 128 kbps | 10 | 0.74 | 0.69 | 0.66 | 0.66 | 0.67 | 0.65 |
| Decode voice, 12 kbps | - | 0.72 | 0.74 | 0.37 | 0.36 | 0.67 | 0.71 |
| Decode voice, 32 kbps | - | 0.81 | 0.80 | 0.51 | 0.50 | 0.74 | 0.77 |
| Decode music, 64 kbps | - | 0.85 | 0.77 | 0.66 | 0.66 | 0.72 | 0.71 |
| Decode music, 128 kbps | - | 0.86 | 0.81 | 0.71 | 0.71 | 0.75 | 0.75 |
| Encode 5.1, 256 kbps | 5 | 0.72 | 0.64 | 0.63 | 0.63 | 0.67 | 0.62 |
| Encode 5.1, 256 kbps | 10 | 0.76 | 0.70 | 0.66 | 0.66 | 0.70 | 0.66 |
| Decode 5.1, 256 kbps | - | 0.92 | 0.86 | 0.75 | 0.74 | 0.79 | 0.79 |
| Encode projection, 192 kbps | 5 | 0.68 | no API | 0.60 | 0.60 | 0.65 | 0.59 |
| Encode projection, 192 kbps | 10 | 0.75 | no API | 0.67 | 0.67 | 0.69 | 0.66 |
| Decode projection, 192 kbps | - | 0.86 | no API | 0.77 | 0.75 | 0.81 | 0.76 |

### x86_64: AMD EPYC 7302P, rustc 1.100.0, gcc 14.2, clang 19.1

| Case | Complexity | Chromium | Firefox | Debian | Arch | Homebrew | CMake |
|---|---|---|---|---|---|---|---|
| Encode voice, 12 kbps | 5 | 0.77 | 0.68 | 0.69 | 0.69 | 0.67 | 0.73 |
| Encode voice, 12 kbps | 10 | 0.66 | 0.47 | 0.60 | 0.58 | 0.58 | 0.62 |
| Encode voice, 32 kbps | 5 | 0.77 | 0.70 | 0.70 | 0.70 | 0.68 | 0.73 |
| Encode voice, 32 kbps | 10 | 0.68 | 0.50 | 0.62 | 0.60 | 0.60 | 0.64 |
| Encode music, 64 kbps | 5 | 0.70 | 0.60 | 0.58 | 0.58 | 0.64 | 0.59 |
| Encode music, 64 kbps | 10 | 0.74 | 0.66 | 0.64 | 0.64 | 0.66 | 0.66 |
| Encode music, 128 kbps | 5 | 0.72 | 0.64 | 0.61 | 0.62 | 0.67 | 0.63 |
| Encode music, 128 kbps | 10 | 0.77 | 0.69 | 0.67 | 0.68 | 0.69 | 0.69 |
| Decode voice, 12 kbps | - | 0.65 | 0.68 | 0.36 | 0.36 | 0.63 | 0.67 |
| Decode voice, 32 kbps | - | 0.75 | 0.74 | 0.49 | 0.48 | 0.70 | 0.74 |
| Decode music, 64 kbps | - | 0.81 | 0.72 | 0.63 | 0.64 | 0.66 | 0.68 |
| Decode music, 128 kbps | - | 0.83 | 0.75 | 0.70 | 0.70 | 0.70 | 0.72 |
| Encode 5.1, 256 kbps | 5 | 0.75 | 0.65 | 0.63 | 0.64 | 0.70 | 0.66 |
| Encode 5.1, 256 kbps | 10 | 0.77 | 0.69 | 0.67 | 0.67 | 0.71 | 0.69 |
| Decode 5.1, 256 kbps | - | 0.87 | 0.79 | 0.71 | 0.71 | 0.72 | 0.73 |
| Encode projection, 192 kbps | 5 | 0.72 | no API | 0.62 | 0.62 | 0.68 | 0.63 |
| Encode projection, 192 kbps | 10 | 0.77 | no API | 0.67 | 0.68 | 0.70 | 0.69 |
| Decode projection, 192 kbps | - | 0.84 | no API | 0.75 | 0.75 | 0.76 | 0.74 |

On i686, opurs takes 0.67 to 0.93 of the cycles of C, measured on the EPYC with Chromium's
flags and clang 23.1.7. The highest value is for encoding voice at 12 kbps and
complexity 2, which the tables leave out.

### aarch64: Apple M4 Max, rustc 1.100.0, clang 23.1.7, Apple clang 21

The libraries of Debian and Arch do not run on macOS. Android ships libopus with
fixed-point arithmetic, so that column has the fixed-point build of libopus. clang 23.1.7
builds the Chromium column, and Apple clang the CMake and Android columns.

| Case | Complexity | Chromium | Firefox | Homebrew | CMake | Android |
|---|---|---|---|---|---|---|
| Encode voice, 12 kbps | 5 | 0.77 | 0.64 | 0.73 | 0.82 | 0.85 |
| Encode voice, 12 kbps | 10 | 0.75 | 0.68 | 0.55 | 0.77 | 0.84 |
| Encode voice, 32 kbps | 5 | 0.76 | 0.65 | 0.72 | 0.81 | 0.85 |
| Encode voice, 32 kbps | 10 | 0.74 | 0.68 | 0.56 | 0.77 | 0.83 |
| Encode music, 64 kbps | 5 | 0.72 | 0.65 | 0.64 | 0.77 | 0.82 |
| Encode music, 64 kbps | 10 | 0.76 | 0.66 | 0.66 | 0.82 | 0.81 |
| Encode music, 128 kbps | 5 | 0.75 | 0.69 | 0.68 | 0.80 | 0.82 |
| Encode music, 128 kbps | 10 | 0.79 | 0.69 | 0.69 | 0.84 | 0.79 |
| Decode voice, 12 kbps | - | 0.59 | 0.62 | 0.73 | 0.76 | 0.76 |
| Decode voice, 32 kbps | - | 0.69 | 0.68 | 0.74 | 0.83 | 0.71 |
| Decode music, 64 kbps | - | 0.81 | 0.66 | 0.67 | 0.82 | 0.63 |
| Decode music, 128 kbps | - | 0.83 | 0.69 | 0.71 | 0.85 | 0.68 |
| Encode 5.1, 256 kbps | 5 | 0.77 | 0.71 | 0.70 | 0.82 | 0.87 |
| Encode 5.1, 256 kbps | 10 | 0.80 | 0.71 | 0.71 | 0.85 | 0.84 |
| Decode 5.1, 256 kbps | - | 0.85 | 0.70 | 0.72 | 0.86 | 0.68 |
| Encode projection, 192 kbps | 5 | 0.75 | no API | 0.67 | 0.81 | 0.81 |
| Encode projection, 192 kbps | 10 | 0.78 | no API | 0.69 | 0.84 | 0.78 |
| Decode projection, 192 kbps | - | 0.83 | no API | 0.71 | 0.91 | 0.71 |

### DNN features

These ratios compare opurs with the libraries of Debian and Arch, and both sides have
the same features on. All cases use voice at 12 kbps, except DRED. DRED encodes voice at
32 kbps with 10 percent expected packet loss and 480 ms of redundancy. The columns of the
Xeon are from the older commit `f2786b8d`.

| Case | Complexity | Xeon, Debian | Xeon, Arch | EPYC, Debian | EPYC, Arch |
|---|---|---|---|---|---|
| Speech enhancement off | 0 | 0.37 | 0.36 | 0.36 | 0.36 |
| LACE | 6 | 0.84 | 0.82 | 0.82 | 0.82 |
| NoLACE | 7 | 0.93 | 0.93 | 0.92 | 0.92 |
| Bandwidth extension | 4 | 0.78 | not built in | 0.79 | not built in |
| Deep PLC, every fifth packet lost | 5 | 0.82 | 0.81 | 0.82 | 0.81 |
| DRED encoding | 10 | not built in | 0.71 | not built in | 0.66 |

- On the EPYC, LACE makes the decoding of voice in opurs 4.0 times as expensive as with the
  enhancement off, and NoLACE 10.2 times. In Debian's library it is 1.8 and 4.0 times,
  because that library computes the features in every case.
- Debian's library has no DRED encoder, and Arch's no bandwidth extension.
- There is no column with Chromium's flags, because Chromium and Firefox do not ship
  this code.

## C builds people ship

| Build | Arithmetic | Compiler and flags | `FLOAT_APPROX` | DNN features | C in the tables |
|---|---|---|---|---|---|
| Chromium (also WebRTC and Electron) | float | clang `-O3`, `-ffp-contract=off` | no | none | built with these flags |
| Firefox | float on every platform | clang, `-O3` on macOS and in Linux PGO builds, `-O2` otherwise, default contraction | no | none | the libraries of Firefox 150 for Linux and 145.0.2 for macOS |
| Debian, Ubuntu | float, fixed-point on arm, armel, mips and mipsel | autotools, gcc `-O2` | yes (the autotools default on x86, ARM, aarch64, POWER and ia64) | deep PLC, speech enhancement, bandwidth extension | Debian's library |
| Fedora | float, fixed-point on arm, aarch64 and ppc64 | autotools, gcc `-O2` | yes | none | not measured |
| Arch | float | Meson, gcc `-O2`, assembly disabled | no (the Meson default) | deep PLC, speech enhancement, DRED | Arch's library |
| Homebrew | float | autotools, clang `-Os` on macOS, gcc `-O2 -march=core2` on x86_64 Linux | yes | none | Homebrew's libraries for Linux and macOS |
| Android platform | fixed-point, 16-bit internal resolution | clang `-O2`, NEON on ARM | not applicable | none | fixed-point build of libopus's autotools, on the M4 |
| CMake `Release` builds | float | `-O3` | no (the CMake default) | off by default | built with these flags |

`scripts/shipped_flags.sh` holds the complete flags of each build and links to the build
files they come from. The libraries of Debian, Arch and Homebrew are libopus 1.6.1, and
Firefox's does not report its version.

- **Output:** opurs reproduces a float build of libopus without `FLOAT_APPROX` and with
  `-ffp-contract=off`. At the commit of the tables this is libopus 1.6.1, and now it is a
  later upstream commit. [PARITY.md](PARITY.md) lists the changes. No build of 1.6.1
  encodes like opurs in any case of the speed tables. On x86_64, the builds of Chromium,
  Firefox, Arch and CMake decode like opurs in every case. Debian and Homebrew differ when
  they decode music, 5.1 and projection, because `FLOAT_APPROX` replaces `celt_log2` and
  `celt_exp2` with polynomial approximations. On the M4, the float builds of 1.6.1 agree
  only when they decode voice, because opurs decodes the rest with NEON kernels that
  libopus got after 1.6.1.
- **Output of the DNN features:** with deep PLC, both Debian and Arch differ from opurs.
  Arch also differs with DRED, and Debian with NoLACE and the bandwidth extension. opurs
  matches libopus built with strict floating-point flags. See [PARITY.md](PARITY.md).
- **Custom modes:** Debian, Fedora and Arch enable them. They switch off a faster
  de-emphasis in C's stereo decoder. On aarch64, that de-emphasis also uses NEON after
  libopus 1.6.1, and opurs does the same without `qext`.
- **Instruction sets:** Firefox has no AVX2 code. opurs with AVX2 meets C with SSE4.1
  there.
- **Link-time optimization and profiles:** Arch and Fedora use the former, Firefox and
  official Chromium builds use both. The build with Chromium's flags has neither. On the
  Xeon with Arch's flags, link-time optimization changes C by at most 1 percent in 16 of
  18 cases. It makes the encoding of projection audio 2 to 10 percent faster.

## Method

- Each case codes 5 seconds of 48 kHz audio in 20 ms frames. Voice is mono from the IETF
  test vector 6, and music is stereo from vector 1. The 5.1 and projection audio is mixed
  from the same music. Projection is first-order ambisonics with four channels.
- Both sides decode the same packets. opurs encoded them at complexity 10.
- On x86_64, `perf stat` counts the user cycles of a program that codes the audio several
  times. For decoding, the cycles of a run that only prepares the packets are subtracted.
- On the M4, the cycles come from `proc_pid_rusage` and include the kernel. The cycles of
  the preparation are subtracted in every case. macOS cannot pin a program to a core. The
  tables therefore use the cycles per instruction on the performance cores, times all
  instructions.
- On the EPYC and the M4, every build runs eight times per case. On the Xeon, it runs four
  times, and eight times for music at 64 kbps and complexity 10. On x86_64, the runs are
  on one pinned core. The builds take turns, and a ratio divides the median of opurs by
  the median of C.
- The runs take four positions of the codec state on the heap in turn, 16 bytes apart, for
  opurs and C alike.
- The order of the functions in a program changes its speed as well. On the EPYC and the
  M4, each of the eight runs therefore uses a program with another order, for opurs and
  for C built with flags. The shipped libraries and the programs for i686 keep theirs.
- A program can run slower for as long as its file stays in memory, depending on the
  memory pages it lands in. Each round of runs therefore uses fresh copies of the
  programs.
- Both sides use their default runtime SIMD dispatch, and neither is built with
  `target-cpu`. On both x86 hosts opurs uses AVX2, and so does C, except for Firefox.
- `codec_cycles` repeats a single measurement. `codec_comparison` times the same voice and
  music cases with Criterion, and `multistream` 2 seconds of the same 5.1 mix.

## Memory

### State size

The same on aarch64 and x86_64, for the encoder and decoder of the Opus API:

| Codec | opurs struct | opurs heap | opurs total | C float | C fixed-point |
|---|---|---|---|---|---|
| Encoder, mono | 49,344 B | 35,720 B | 85,064 B | 31,668 B | 29,276 B |
| Encoder, stereo | 49,344 B | 52,296 B | 101,640 B | 48,684 B | 43,900 B |
| Decoder, mono | 10,008 B | 22,792 B | 32,800 B | 18,468 B | 18,404 B |
| Decoder, stereo | 10,008 B | 31,464 B | 41,472 B | 27,236 B | 27,124 B |

The heap holds the codec's history and its scratch buffers. C keeps its scratch on
the stack. An opurs encoder also has room for a second SILK channel and for a 96 kHz
stereo delay buffer in every configuration, where C allocates them for the channel
count and the build.

### Per call

Measured with `codec_memory` over 50 frames of 20 ms, with Chromium's flags for C. The
stack is the most either side used in one call. C allocates no heap memory after
creating a codec. The opurs Opus encoder and decoder allocate only on the first call at
a larger frame size, where they grow their scratch to that size and keep it.

opurs uses less stack than C, except to encode voice at 16 kbps and to decode mono audio.

| Operation | Configuration | opurs stack (aarch64) | C stack (aarch64) | opurs stack (x86_64) | C stack (x86_64) | opurs heap |
|---|---|---|---|---|---|---|
| Encode | 64 kbps stereo | 20,144 B | 58,592 B | 20,056 B | 59,040 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 128 kbps stereo | 20,144 B | 58,592 B | 20,056 B | 59,040 B | 2 allocations on the first frame, 16,896 B kept |
| Encode | 16 kbps mono VoIP | 68,832 B | 39,664 B | 58,304 B | 39,304 B | 2 allocations on the first frame, 8,448 B kept |
| Encode | 64 kbps mono VoIP | 20,144 B | 32,352 B | 20,056 B | 32,408 B | 2 allocations on the first frame, 8,448 B kept |
| Decode | 64 kbps stereo | 16,784 B | 24,912 B | 16,608 B | 24,704 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 128 kbps stereo | 16,784 B | 24,992 B | 16,608 B | 24,864 B | 1 allocation on the first frame, 7,680 B kept |
| Decode | 16 kbps mono VoIP | 16,784 B | 14,552 B | 18,128 B | 14,008 B | 1 allocation on the first frame, 3,840 B kept |
| Decode | 64 kbps mono VoIP | 16,784 B | 14,552 B | 16,608 B | 14,272 B | 1 allocation on the first frame, 3,840 B kept |

## Binary size

`scripts/binary_size.sh` builds minimal programs that encode and decode one
frame, strips them, and subtracts an empty program. libopus has the flags of its
autotools build. "Release defaults" is Cargo's `release` profile with C at `-O2`.
"Size-optimized" is `opt-level = "s"`, fat LTO, one codegen unit and
`panic = "abort"`, with C at `-Os`. All programs are built with rustc 1.100.0. macOS
pads each segment of a program to 16 KB, so the aarch64 sizes change in steps of about
that size.

| Program | aarch64, release defaults | aarch64, size-optimized | x86_64, release defaults | x86_64, size-optimized |
|---|---|---|---|---|
| opurs, encode and decode | 679,776 B | 364,176 B | 844,504 B | 482,816 B |
| libopus, encode and decode | 364,880 B | 265,920 B | 366,416 B | 280,984 B |
| opurs, decode only | 249,152 B | 165,600 B | 323,600 B | 211,944 B |
| libopus, decode only | 149,488 B | 116,576 B | 151,920 B | 120,040 B |

## SIMD Implementations

### x86/x86_64
- **SSE**: xcorr_kernel, celt_inner_prod, dual_inner_prod, celt_pitch_xcorr, comb_filter_const
- **SSE2**: silk_vad_energy, op_pvq_search, celt_float2int16
- **SSE4.1**: silk_noise_shape_quantizer_short_prediction (also used by silk_NSQ), silk_NSQ (scale_states), silk_NSQ_del_dec (quantizer + scale_states), silk_VQ_WMat_EC
- **AVX2**: celt_pitch_xcorr (8 correlations/iter), silk_NSQ_del_dec (full quantizer, 4-state parallel, for 3 or 4 states)
- **AVX2+FMA**: silk_inner_product_FLP (4-wide f64 with fused multiply-add)

### aarch64
- **NEON**: celt_inner_prod, dual_inner_prod, celt_pitch_xcorr, comb_filter_const, celt_deemphasis (mono, and stereo without `qext`), clt_mdct_backward, celt_float2int16, silk_noise_shape_quantizer_short_prediction, silk_NSQ_noise_shape_feedback_loop, silk_LPC_inverse_pred_gain, silk_NSQ_del_dec (full quantizer, 4-state parallel, for 3 or 4 states)

### Dispatch Hierarchy (x86/x86_64)

```
celt_pitch_xcorr:  AVX2 > SSE > scalar
xcorr_kernel:      SSE > scalar
celt_inner_prod:   SSE > scalar
dual_inner_prod:   SSE > scalar
comb_filter_const: SSE > scalar
celt_float2int16:  SSE2 > scalar
silk_inner_FLP:    AVX2+FMA > scalar
silk_short_pred:   SSE4.1 > scalar
silk_scale_states: SSE4.1 > scalar
silk_NSQ_del_dec:  AVX2 > SSE4.1 > scalar
silk_VQ_WMat_EC:   SSE4.1 > scalar
silk_vad_energy:   SSE2 > scalar
op_pvq_search:     SSE2 > scalar
```

### Dispatch Hierarchy (aarch64)

```
celt_pitch_xcorr:          NEON > scalar
celt_inner_prod:           NEON > scalar
dual_inner_prod:           NEON > scalar
comb_filter_const:         NEON > scalar
celt_deemphasis (mono):    NEON > scalar
celt_deemphasis (stereo):  NEON (without qext) > scalar
clt_mdct_backward:         NEON > scalar
celt_float2int16:          NEON > scalar
silk_short_pred:           NEON > scalar
silk_feedback_loop:        NEON > scalar
silk_LPC_inv_pred_gain:    NEON > scalar
silk_NSQ_del_dec:          NEON > scalar
```

## Running Benchmarks

The benchmarks of `opurs-tools` time opurs against C. `scripts/shipped_flags.sh` builds
C with the flags of a shipped build, in a target directory of its own. Without the
script, C has the strict floating-point flags of the parity tests. `comparison` needs
that build on aarch64, because it reads a dispatch table that the shipped builds there
leave out. `cargo make download-vectors` downloads the test vectors.

```bash
# The workspace sets its own profile. These two lines restore Cargo's defaults.
export CARGO_PROFILE_BENCH_LTO=false CARGO_PROFILE_BENCH_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16

# The cycles of opurs, of libopus with Chromium's flags and of a shared library.
# With `--passes 0` the program only prepares, which gives the cycles to subtract.
./scripts/shipped_flags.sh chromium cargo build --release -p opurs-tools --bin codec_cycles
cycles=target/bench-chromium/release/codec_cycles
perf stat -e cycles:u $cycles opurs encode music64k 10
perf stat -e cycles:u $cycles opurs encode music64k 10 --passes 0
perf stat -e cycles:u $cycles libopus encode music64k 10
perf stat -e cycles:u $cycles libopus --library libopus.so.0 encode music64k 10

# Voice and music against each shipped build, timed with Criterion
for build in chromium firefox debian fedora arch homebrew cmake fixed; do
  ./scripts/shipped_flags.sh "$build" cargo bench -p opurs-tools --bench codec_comparison
done

# Multistream and projection
./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --bench multistream
./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --bench projection

# Summaries of the multistream and projection Criterion output
./scripts/criterion_multistream_summary.sh target/bench-chromium/criterion multistream-summary.md
./scripts/criterion_projection_summary.sh target/bench-chromium/criterion projection-summary.md

# DNN features, after downloading the models
cargo make download-dnn-data
./scripts/shipped_flags.sh debian cargo bench -p opurs-tools --features dnn --bench dnn_comparison

# Single functions against the parity build
cargo bench -p opurs-tools --bench comparison

# Memory and binary size
./scripts/shipped_flags.sh chromium cargo run --release -p opurs-tools --bin codec_memory
./scripts/binary_size.sh

# Rust only: functions (scalar against SIMD dispatch) and the end-to-end codec
cargo bench --bench pitch
cargo bench --bench silk
cargo bench --bench vq
cargo bench --features deep-plc --bench dnn
cargo bench --bench codec
cargo bench --features "dnn,builtin-weights" --bench dnn_codec
```

On Linux the default `cc` is gcc. On macOS it is Apple clang. The script sets
`CC=clang` for Chromium and Firefox. On macOS, `/usr/bin/time -l` takes the place of
`perf stat`. Firefox's library there needs its directory in `DYLD_LIBRARY_PATH`. `time`
does not pass this variable on, so put `env DYLD_LIBRARY_PATH=<directory>` after it.

## Notes

- SIMD paths can differ from scalar in accumulation order, as libopus's do. opurs
  matches the C reference at each SIMD level. See [PARITY.md](PARITY.md).
- aarch64 NEON is always available. DOTPROD and the x86 features are detected at
  runtime with the `cpufeatures` crate.
- `--no-default-features` disables all SIMD, falling through to scalar.
- C SIMD is compiled when the `simd` feature of `opurs-tools` is active, as it is
  by default. The feature switches `opurs/simd` and `libopus-sys/simd` together.
- The workspace's release and bench profiles use `lto = "thin"` and
  `codegen-units = 1`.
