# opurs-cli

The program `opurs` inspects, decodes and encodes `.opus` files. It uses [opurs](https://github.com/dignifiedquire/opurs) and needs no C library.

## Installation

```bash
cargo install opurs-cli
```

## Usage

```bash
opurs info song.opus
opurs decode song.opus song.wav
opurs encode --bitrate 96 song.flac song.opus
```

`-` stands for the standard input or output. `opurs encode --help` lists all options.

`encode` reads these files, from 100 Hz to 768 kHz and with up to 8 channels, or more with `--downmix-mono`:

| Input | Bits of a sample |
|---|---|
| WAV | 8, 16, 24 or 32 |
| FLAC, also in Ogg | 8, 12, 16, 20 or 24 |
| Raw samples, with `--raw` | 8, 16 or 24 |

It refuses the few FLAC files that have escaped partitions.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Error |
| 2 | `info` found a problem, or audio is lost because the input is damaged |

## Differences from opus-tools

The options are those of `opusdec` and `opusenc`, and the audio is the same on x86-64. A nightly test compares them. These are the main differences:

- `opurs` reports lost audio with exit code 2.
- It keeps more audio of some damaged FLAC files.
- It reads WAV files with 32-bit integers, but no AIFF files.
- It cannot play audio, and these options are missing: `--picture`, `--packet-loss`, `--save-range`, `--set-ctl-int` and `--quiet`.

## License

BSD 3-Clause, BSD 2-Clause and TU-Berlin-1.0, as the C sources it is ported from. See [LICENSE](LICENSE).
