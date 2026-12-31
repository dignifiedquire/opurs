# Benchmarks

The speed, memory and binary size of `opurs`, compared with the builds of libopus that people use.

All times are milliseconds to code one second of audio on one core. 10 ms means one percent of a core.

## Summary

This compares `opurs` with libopus 1.6.1, built with the compiler flags of Chromium. Electron and WebRTC use the same flags. Encoding is at complexity 10, the highest, and decoding at 0, the default. The last column is how many times as fast `opurs` is.

<!-- table x86_64 summary -->

x86_64, AMD EPYC 7302P 16-Core Processor at 3.3 GHz, Linux 6.12.121+deb13-amd64:

| Case | opurs, ms | Chromium, ms | Times as fast |
| --- | --- | --- | --- |
| Encode voice, 12 kbps | 5.53 | 9.32 | 1.68 |
| Encode voice, 32 kbps | 6.55 | 10.7 | 1.63 |
| Encode music, 64 kbps | 4.05 | 5.65 | 1.40 |
| Encode music, 128 kbps | 5.42 | 7.31 | 1.35 |
| Decode voice, 12 kbps | 0.583 | 1.01 | 1.73 |
| Decode voice, 32 kbps | 1.14 | 1.69 | 1.48 |
| Decode music, 64 kbps | 1.32 | 1.64 | 1.25 |
| Decode music, 128 kbps | 1.93 | 2.35 | 1.22 |

<!-- end of table -->

<!-- table aarch64 summary -->

aarch64, Apple M4 Max at about 4.1 GHz, Darwin 27.3.0:

| Case | opurs, ms | Chromium, ms | Times as fast |
| --- | --- | --- | --- |
| Encode voice, 12 kbps | 3.23 | 4.36 | 1.35 |
| Encode voice, 32 kbps | 3.79 | 5.12 | 1.35 |
| Encode music, 64 kbps | 2.59 | 3.39 | 1.31 |
| Encode music, 128 kbps | 3.52 | 4.42 | 1.26 |
| Decode voice, 12 kbps | 0.230 | 0.392 | 1.70 |
| Decode voice, 32 kbps | 0.484 | 0.742 | 1.53 |
| Decode music, 64 kbps | 0.493 | 0.721 | 1.46 |
| Decode music, 128 kbps | 0.807 | 1.08 | 1.34 |

<!-- end of table -->

On aarch64, the build "Upstream" [below](#aarch64) is 3 to 33 percent faster than the one with Chromium's flags. It has a newer libopus, another compiler and other flags.

`opurs` is faster, but it needs more [memory](#memory) and is [larger](#binary-size) than libopus.

## All cases

The builds of libopus:

- **Chromium:** libopus 1.6.1 with the compiler flags of Chromium, but without its link-time optimization and profiles.
- **Firefox:** the library in Firefox 162.0.2. Its libopus is a commit after 1.6.1 and has no AVX2 code.
- **Debian, Arch, Homebrew:** the libraries in their packages of libopus 1.6.1.
- **Upstream:** the libopus version that `opurs` follows, built with `-O3` as CMake does.
- **Fixed-point:** libopus 1.6.1 with fixed-point arithmetic, as Android builds it.

The audio is 5 seconds from two of the IETF test vectors:

- **Voice** is mono and **music** is stereo. **5.1** has six channels, and **projection** is first-order ambisonics with four.
- The sample rate is 48 kHz, a packet has 20 ms and the bitrate varies, unless a case says otherwise. **CBR** is a constant bitrate.
- **Loss** means that every fifth packet is lost. With **FEC**, the next packet has a copy of the lost one.

### x86_64

<!-- table x86_64 -->

| Case | Complexity | opurs | Chromium | Firefox | Debian | Arch | Homebrew | Upstream |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Encode voice, 12 kbps | 2 | 3.40 | 4.22 | 4.97 | 4.69 | 4.62 | 4.72 | 4.53 |
| Encode voice, 12 kbps | 5 | 4.33 | 6.21 | 6.95 | 6.86 | 6.92 | 7.09 | 6.53 |
| Encode voice, 12 kbps | 10 | 5.53 | 9.32 | 13.2 | 10.2 | 10.5 | 10.6 | 9.90 |
| Encode voice, 32 kbps | 5 | 5.29 | 7.43 | 8.28 | 8.20 | 8.25 | 8.42 | 7.84 |
| Encode voice, 32 kbps | 9 | 6.55 | 10.7 | 14.6 | 11.7 | 12.0 | 12.0 | 11.3 |
| Encode voice, 32 kbps | 10 | 6.55 | 10.7 | 14.6 | 11.7 | 12.0 | 12.0 | 11.3 |
| Encode voice, 32 kbps, 10 ms | 5 | 6.05 | 7.93 | 8.65 | 8.64 | 8.78 | 8.87 | 8.37 |
| Encode voice, 32 kbps, FEC | 5 | 6.76 | 9.42 | 10.4 | 10.5 | 10.5 | 10.6 | 10.0 |
| Encode voice, 16 kbps, 16 kHz | 5 | 4.03 | 5.70 | 6.34 | 6.39 | 6.45 | 6.60 | 6.07 |
| Encode music, 64 kbps | 2 | 2.21 | 3.31 | 3.52 | 3.54 | 3.53 | 3.51 | 3.44 |
| Encode music, 64 kbps | 5 | 2.79 | 4.11 | 4.70 | 5.00 | 4.96 | 4.51 | 4.87 |
| Encode music, 64 kbps | 9 | 4.05 | 5.66 | 6.27 | 6.61 | 6.56 | 6.33 | 6.39 |
| Encode music, 64 kbps | 10 | 4.05 | 5.65 | 6.27 | 6.61 | 6.56 | 6.33 | 6.40 |
| Encode music, 128 kbps | 5 | 3.43 | 4.90 | 5.44 | 5.77 | 5.69 | 5.28 | 5.59 |
| Encode music, 128 kbps | 10 | 5.42 | 7.31 | 7.95 | 8.38 | 8.26 | 8.08 | 8.05 |
| Encode music, 128 kbps, CBR | 5 | 3.43 | 4.90 | 5.44 | 5.76 | 5.68 | 5.28 | 5.59 |
| Encode music, 128 kbps, 5 ms | 5 | 5.52 | 7.36 | 7.81 | 7.99 | 7.93 | 7.84 | 7.86 |
| Encode music, 128 kbps, 5 ms | 10 | 8.11 | 10.5 | 11.0 | 11.3 | 11.2 | 11.3 | 11.0 |
| Encode 5.1, 256 kbps | 5 | 11.4 | 15.8 | 18.0 | 18.8 | 18.7 | 17.0 | 18.1 |
| Encode 5.1, 256 kbps | 10 | 16.3 | 22.1 | 24.4 | 25.6 | 25.4 | 24.3 | 24.6 |
| Encode projection, 192 kbps | 5 | 6.92 | 9.94 | - | 11.6 | 11.6 | 10.6 | 11.4 |
| Encode projection, 192 kbps | 10 | 10.7 | 14.9 | - | 17.1 | 17.0 | 16.5 | 16.1 |
| Decode voice, 12 kbps | 0 | 0.583 | 1.01 | 0.952 | 1.87 | 1.89 | 1.03 | 0.980 |
| Decode voice, 32 kbps | 0 | 1.14 | 1.69 | 1.70 | 2.66 | 2.67 | 1.81 | 1.67 |
| Decode voice, 32 kbps, 10 ms | 0 | 1.23 | 1.78 | 1.80 | 1.90 | 1.91 | 1.90 | 1.77 |
| Decode voice, 32 kbps, loss | 0 | 1.13 | 1.69 | 1.69 | 2.47 | 2.48 | 1.79 | 1.66 |
| Decode voice, 32 kbps, FEC, loss | 0 | 1.11 | 1.66 | 1.67 | 2.56 | 2.57 | 1.76 | 1.63 |
| Decode voice, 16 kbps, 16 kHz | 0 | 0.404 | 0.594 | 0.532 | 1.42 | 1.41 | 0.570 | 0.532 |
| Decode music, 64 kbps | 0 | 1.32 | 1.64 | 1.83 | 2.09 | 2.08 | 2.01 | 1.98 |
| Decode music, 64 kbps, loss | 0 | 1.47 | 1.74 | 2.04 | 2.11 | 2.09 | 2.05 | 2.04 |
| Decode music, 128 kbps | 0 | 1.93 | 2.35 | 2.57 | 2.81 | 2.79 | 2.79 | 2.72 |
| Decode music, 128 kbps, 5 ms | 0 | 2.56 | 2.94 | 3.05 | 3.36 | 3.31 | 3.37 | 3.23 |
| Decode 5.1, 256 kbps | 0 | 5.12 | 5.92 | 6.46 | 7.25 | 7.21 | 7.13 | 7.06 |
| Decode projection, 192 kbps | 0 | 4.21 | 5.06 | - | 5.66 | 5.64 | 5.58 | 5.79 |

<!-- end of table -->

`opurs` is built without neural features here. Debian and Arch have them, which slows down voice decoding with packets of 20 ms and changes the cases with loss, even while the features are off. [`ranges.md`](opurs-tools/benchmarks/ranges.md) compares these two with an `opurs` that has the same features. Firefox has no projection.

The next table has the neural features in use. `opurs` is built with those of Debian, and for DRED with those of Arch.

<!-- table x86_64 DNN -->

| Case | Complexity | opurs | Debian | Arch |
| --- | --- | --- | --- | --- |
| Decode voice, 12 kbps, LACE | 6 | 2.61 | 3.32 | 3.35 |
| Decode voice, 12 kbps, NoLACE | 7 | 6.62 | 7.50 | 7.49 |
| Decode voice, 12 kbps, bandwidth extension | 4 | 6.20 | 7.98 | - |
| Decode voice, 12 kbps, loss, deep PLC | 5 | 6.35 | 8.02 | 8.16 |
| Encode voice, 32 kbps, DRED | 10 | 8.52 | - | 14.2 |

<!-- end of table -->

LACE and NoLACE enhance speech. Deep PLC conceals lost packets, and DRED adds 480 ms of redundancy to the packets.

Built with `-C target-cpu=x86-64-v3`, `opurs` is a little faster on processors with AVX2, and programs are larger.

### aarch64

<!-- table aarch64 -->

| Case | Complexity | opurs | Chromium | Firefox | Homebrew | Upstream | Fixed-point |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Encode voice, 12 kbps | 2 | 1.76 | 2.01 | 2.20 | 2.19 | 1.93 | 1.87 |
| Encode voice, 12 kbps | 5 | 2.25 | 2.90 | 3.16 | 3.05 | 2.74 | 2.65 |
| Encode voice, 12 kbps | 10 | 3.23 | 4.36 | 4.67 | 5.97 | 4.22 | 3.90 |
| Encode voice, 32 kbps | 5 | 2.80 | 3.65 | 3.96 | 3.86 | 3.44 | 3.31 |
| Encode voice, 32 kbps | 9 | 3.78 | 5.12 | 5.51 | 6.83 | 4.96 | 4.20 |
| Encode voice, 32 kbps | 10 | 3.79 | 5.12 | 5.51 | 6.84 | 4.93 | 4.62 |
| Encode voice, 32 kbps, 10 ms | 5 | 2.96 | 3.85 | 4.14 | 4.03 | 3.58 | 3.44 |
| Encode voice, 32 kbps, FEC | 5 | 3.49 | 4.49 | 4.81 | 4.74 | 4.30 | 4.13 |
| Encode voice, 16 kbps, 16 kHz | 5 | 2.04 | 2.68 | 2.84 | 2.74 | 2.55 | 2.44 |
| Encode music, 64 kbps | 2 | 1.31 | 1.91 | 2.15 | 2.15 | 1.73 | 1.74 |
| Encode music, 64 kbps | 5 | 1.91 | 2.60 | 2.93 | 2.96 | 2.41 | 2.35 |
| Encode music, 64 kbps | 9 | 2.59 | 3.36 | 3.83 | 3.89 | 3.11 | 2.87 |
| Encode music, 64 kbps | 10 | 2.59 | 3.39 | 3.83 | 3.88 | 3.11 | 3.27 |
| Encode music, 128 kbps | 5 | 2.35 | 3.12 | 3.43 | 3.45 | 2.86 | 2.92 |
| Encode music, 128 kbps | 10 | 3.52 | 4.42 | 4.98 | 5.03 | 4.04 | 4.50 |
| Encode music, 128 kbps, CBR | 5 | 2.34 | 3.10 | 3.42 | 3.44 | 2.84 | 2.91 |
| Encode music, 128 kbps, 5 ms | 5 | 2.93 | 3.86 | 4.30 | 4.39 | 3.59 | 3.81 |
| Encode music, 128 kbps, 5 ms | 10 | 4.52 | 5.46 | 6.11 | 6.21 | 5.03 | 5.76 |
| Encode 5.1, 256 kbps | 5 | 7.76 | 10.1 | 11.0 | 11.0 | 9.30 | 9.19 |
| Encode 5.1, 256 kbps | 10 | 10.4 | 13.0 | 14.6 | 14.7 | 12.0 | 12.7 |
| Encode projection, 192 kbps | 5 | 4.64 | 6.18 | - | 6.86 | 5.65 | 5.81 |
| Encode projection, 192 kbps | 10 | 6.78 | 8.94 | - | 10.2 | 7.86 | 9.09 |
| Decode voice, 12 kbps | 0 | 0.230 | 0.392 | 0.392 | 0.317 | 0.300 | 0.298 |
| Decode voice, 32 kbps | 0 | 0.484 | 0.742 | 0.748 | 0.694 | 0.562 | 0.722 |
| Decode voice, 32 kbps, 10 ms | 0 | 0.508 | 0.773 | 0.788 | 0.735 | 0.596 | 0.755 |
| Decode voice, 32 kbps, loss | 0 | 0.495 | 0.743 | 0.738 | 0.681 | 0.557 | 0.711 |
| Decode voice, 32 kbps, FEC, loss | 0 | 0.469 | 0.722 | 0.718 | 0.665 | 0.545 | 0.693 |
| Decode voice, 16 kbps, 16 kHz | 0 | 0.164 | 0.286 | 0.276 | 0.246 | 0.230 | 0.238 |
| Decode music, 64 kbps | 0 | 0.493 | 0.721 | 0.730 | 0.866 | 0.560 | 0.941 |
| Decode music, 64 kbps, loss | 0 | 0.764 | 1.00 | 1.06 | 1.07 | 0.813 | 1.09 |
| Decode music, 128 kbps | 0 | 0.807 | 1.08 | 1.12 | 1.25 | 0.900 | 1.33 |
| Decode music, 128 kbps, 5 ms | 0 | 0.946 | 1.23 | 1.28 | 1.40 | 1.07 | 1.48 |
| Decode 5.1, 256 kbps | 0 | 2.02 | 2.74 | 2.79 | 3.20 | 2.21 | 3.45 |
| Decode projection, 192 kbps | 0 | 1.58 | 2.18 | - | 2.50 | 1.67 | 2.52 |

<!-- end of table -->

The libraries of Debian and Arch do not run on macOS. Fixed-point analyzes the signal only at complexity 10, and the other builds from 7.

### i686

These are 32-bit programs on the same AMD EPYC 7302P as for x86_64.

<!-- table i686 -->

| Case | Complexity | opurs | Chromium |
| --- | --- | --- | --- |
| Encode voice, 12 kbps | 2 | 4.69 | 5.27 |
| Encode voice, 12 kbps | 5 | 6.12 | 7.63 |
| Encode voice, 12 kbps | 10 | 6.55 | 10.3 |
| Encode voice, 32 kbps | 5 | 7.22 | 9.16 |
| Encode voice, 32 kbps | 9 | 7.68 | 11.9 |
| Encode voice, 32 kbps | 10 | 7.68 | 11.9 |
| Encode voice, 32 kbps, 10 ms | 5 | 8.10 | 9.59 |
| Encode voice, 32 kbps, FEC | 5 | 9.51 | 11.6 |
| Encode voice, 16 kbps, 16 kHz | 5 | 5.77 | 7.08 |
| Encode music, 64 kbps | 2 | 2.60 | 3.99 |
| Encode music, 64 kbps | 5 | 3.37 | 4.92 |
| Encode music, 64 kbps | 9 | 4.77 | 6.76 |
| Encode music, 64 kbps | 10 | 4.76 | 6.77 |
| Encode music, 128 kbps | 5 | 4.09 | 5.88 |
| Encode music, 128 kbps | 10 | 6.34 | 8.82 |
| Encode music, 128 kbps, CBR | 5 | 4.08 | 5.87 |
| Encode music, 128 kbps, 5 ms | 5 | 6.61 | 9.11 |
| Encode music, 128 kbps, 5 ms | 10 | 9.71 | 13.1 |
| Decode voice, 12 kbps | 0 | 0.900 | 1.33 |
| Decode voice, 32 kbps | 0 | 1.55 | 2.16 |
| Decode voice, 32 kbps, 10 ms | 0 | 1.70 | 2.31 |
| Decode voice, 32 kbps, loss | 0 | 1.59 | 2.16 |
| Decode voice, 32 kbps, FEC, loss | 0 | 1.52 | 2.12 |
| Decode voice, 16 kbps, 16 kHz | 0 | 0.582 | 0.761 |
| Decode music, 64 kbps | 0 | 1.58 | 2.05 |
| Decode music, 64 kbps, loss | 0 | 1.79 | 2.13 |
| Decode music, 128 kbps | 0 | 2.26 | 2.87 |
| Decode music, 128 kbps, 5 ms | 0 | 3.08 | 3.76 |

<!-- end of table -->

## Method

- Each time is the median of 16 runs in separate processes. The [95 percent ranges](opurs-tools/benchmarks/ranges.md), the compilers and all runs are in [`opurs-tools/benchmarks`](opurs-tools/benchmarks).
- `opurs` has Cargo's default release profile. On x86, both sides select their SIMD code at run time. On aarch64, both always use NEON.
- All decoders get the same packets. Encoders of another libopus version make other decisions, so they do not do exactly the same work as `opurs`.
- The binary sizes and the memory are from the last commit that changed their rows, with Rust 1.100.0. The sizes do not depend on the path of the build folder.

[opurs-tools/benchmarks](opurs-tools/benchmarks/README.md) explains the details and how to repeat the measurement.

## Memory

The size of a codec on 64-bit systems, without the neural features:

| Codec | opurs | libopus |
|---|---|---|
| Encoder, mono | 50.4 kB | 31.7 kB |
| Encoder, stereo | 79.5 kB | 48.7 kB |
| Decoder, mono | 32.7 kB | 18.5 kB |
| Decoder, stereo | 41.4 kB | 27.2 kB |

`opurs` keeps its scratch buffers in the codec, and libopus has them on the stack. With packets of 20 ms, the first call adds up to 17 kB to the codec of `opurs`. Later calls allocate only for longer packets.

The most stack that a call uses:

| Call | opurs, aarch64 | libopus, aarch64 | opurs, x86_64 | libopus, x86_64 |
|---|---|---|---|---|
| Create a stereo encoder | 5.9 kB | 0.7 kB | 5.8 kB | 0.6 kB |
| Create a stereo decoder | 5.0 kB | 0.8 kB | 5.1 kB | 0.5 kB |
| Encode stereo, 64 kbps | 18.8 kB | 58.6 kB | 18.9 kB | 59.1 kB |
| Encode voice, 16 kbps | 60.5 kB | 39.7 kB | 50.0 kB | 39.3 kB |
| Decode stereo, 64 kbps | 14.2 kB | 25.8 kB | 16.5 kB | 24.7 kB |
| Decode voice, 16 kbps | 16.9 kB | 18.1 kB | 18.1 kB | 14.0 kB |

## Binary size

What the codec adds to a stripped program:

| Program | aarch64 | aarch64, small | x86_64 | x86_64, small |
|---|---|---|---|---|
| opurs, encode and decode | 592 kB | 361 kB | 728 kB | 471 kB |
| libopus, encode and decode | 380 kB | 270 kB | 360 kB | 275 kB |
| opurs, decode only | 252 kB | 164 kB | 301 kB | 201 kB |
| libopus, decode only | 167 kB | 125 kB | 149 kB | 117 kB |

With `opurs` from crates.io a program is 3 to 7 kB larger, because its panics contain the paths of the source files in the Cargo registry.
The small programs have `opt-level = "s"`, fat LTO, one codegen unit and `panic = "abort"`, and libopus has `-Os`.
The aarch64 numbers are the sum of the sections, because files on macOS grow in steps of 16 kB, and the x86_64 numbers are file sizes.
