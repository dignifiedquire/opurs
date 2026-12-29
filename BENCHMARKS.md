# Benchmarks

The speed, memory and binary size of `opurs`, compared with the builds of libopus that people use.

All times are milliseconds to code one second of audio on one core. 10 ms means one percent of a core.

## Summary

This compares `opurs` with libopus 1.6.1, built with the compiler flags of Chromium. Electron and WebRTC use the same flags. Encoding is at complexity 10, the highest, and decoding at 0, the default. The last column is how many times as fast `opurs` is.

<!-- table x86_64 summary -->
<!-- end of table -->

<!-- table aarch64 summary -->
<!-- end of table -->

On aarch64, the current libopus is faster than 1.6.1. It is the column "Upstream" [below](#aarch64).

## All cases

The builds of libopus:

- **Chromium:** libopus 1.6.1 with the compiler flags of Chromium, but without its link-time optimization and profiles.
- **Firefox:** the library in Firefox 162.0.2. Its libopus has no AVX2 code.
- **Debian, Arch, Homebrew:** the libraries in their packages of libopus 1.6.1.
- **Upstream:** the libopus version that `opurs` follows, built with `-O3` as CMake does.
- **Fixed-point:** libopus 1.6.1 with fixed-point arithmetic, as Android builds it.

The audio is 5 seconds from two of the IETF test vectors:

- **Voice** is mono and **music** is stereo. **5.1** has six channels, and **projection** is first-order ambisonics with four.
- The sample rate is 48 kHz, a packet has 20 ms and the bitrate varies, unless a case says otherwise. **CBR** is a constant bitrate.
- **Loss** means that every fifth packet is lost. With **FEC**, the next packet has a copy of the lost one.

### x86_64

<!-- table x86_64 -->
<!-- end of table -->

`opurs` is built without neural features here. Debian and Arch have them, which slows down voice decoding and changes the cases with loss, even while the features are off. [`ranges.md`](opurs-tools/benchmarks/ranges.md) compares these two with an `opurs` that has the same features. Firefox has no projection.

The next table has the neural features in use. `opurs` is built with those of Debian, and for DRED with those of Arch.

<!-- table x86_64 DNN -->
<!-- end of table -->

LACE and NoLACE enhance speech. Deep PLC conceals lost packets, and DRED adds 480 ms of redundancy to the packets.

### aarch64

<!-- table aarch64 -->
<!-- end of table -->

The libraries of Debian and Arch do not run on macOS. Fixed-point analyzes the signal only at complexity 10, and the other builds from 7.

### i686

These are 32-bit programs on the same AMD EPYC 7302P as for x86_64.

<!-- table i686 -->
<!-- end of table -->

## Method

- Each time is the median of 16 runs in separate processes. The [95 percent ranges](opurs-tools/benchmarks/ranges.md), the compilers and all runs are in [`opurs-tools/benchmarks`](opurs-tools/benchmarks).
- `opurs` has Cargo's default release profile. Both sides select their SIMD code at run time.
- All decoders get the same packets. Encoders of another libopus version make other decisions, so they do not do exactly the same work as `opurs`.
- The memory and binary size are from commit `54f1a811` with Rust 1.100.0. The stack for creating a codec is from `2529590e`, and its x86_64 numbers are from macOS under Rosetta.

[DEVELOPMENT.md](DEVELOPMENT.md#benchmark) explains the details and how to repeat the measurement.

## Memory

The size of a codec on 64-bit systems, without the neural features:

| Codec | opurs | libopus |
|---|---|---|
| Encoder, mono | 84.7 kB | 31.7 kB |
| Encoder, stereo | 101.3 kB | 48.7 kB |
| Decoder, mono | 32.8 kB | 18.5 kB |
| Decoder, stereo | 41.5 kB | 27.2 kB |

`opurs` keeps its scratch buffers in the codec, and libopus has them on the stack. With packets of 20 ms, the first call adds up to 17 kB to the codec of `opurs`. Later calls allocate only for longer packets.

The most stack that a call uses:

| Call | opurs, aarch64 | libopus, aarch64 | opurs, x86_64 | libopus, x86_64 |
|---|---|---|---|---|
| Create a stereo encoder | 221.1 kB | 0.7 kB | 218.2 kB | 0.7 kB |
| Create a stereo decoder | 41.7 kB | 0.8 kB | 44.3 kB | 0.5 kB |
| Encode stereo, 64 kbps | 20.1 kB | 58.6 kB | 18.9 kB | 59.1 kB |
| Encode voice, 16 kbps | 68.9 kB | 39.7 kB | 58.3 kB | 39.3 kB |
| Decode stereo, 64 kbps | 14.5 kB | 25.8 kB | 16.7 kB | 24.7 kB |
| Decode voice, 16 kbps | 16.8 kB | 18.1 kB | 18.1 kB | 14.0 kB |

## Binary size

What the codec adds to a stripped program:

| Program | aarch64 | aarch64, small | x86_64 | x86_64, small |
|---|---|---|---|---|
| opurs, encode and decode | 713 kB | 381 kB | 844 kB | 487 kB |
| libopus, encode and decode | 381 kB | 283 kB | 370 kB | 285 kB |
| opurs, decode only | 266 kB | 182 kB | 324 kB | 212 kB |
| libopus, decode only | 166 kB | 133 kB | 154 kB | 122 kB |

The small programs have `opt-level = "s"`, fat LTO, one codegen unit and `panic = "abort"`, and libopus has `-Os`.
