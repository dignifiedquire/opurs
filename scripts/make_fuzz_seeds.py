#!/usr/bin/env python3
"""Cuts the test vectors into seeds for the fuzz targets.

Reads the files of `fetch_test_files.sh vectors` and writes to `fuzz/corpus`. Each `*_seeds`
function follows the input format in the fuzz target of the same kind.
"""

import io
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
VECTORS = ROOT / "opus_newvectors"
# The limits of decode_fuzzer.
MAX_PACKET = 4000
MAX_DECODES = 12
# The most DRED data that dred_fuzzer reads.
MAX_DRED_BYTES = 600
# The header of DRED as the last extension of a packet.
DRED_HEADER = b"\xfcD\x0c"
RATES = [8000, 12000, 16000, 24000, 48000, 96000]
# Frame durations of encode_fuzzer, as the index there and in units of 2.5 ms.
DURATIONS = [(3, 8), (3, 8), (2, 4), (4, 16), (1, 2), (8, 48), (0, 1), (5, 24)]
# Control operations of encode_fuzzer.
CONTROLS = [
    b"\0\0\3\0\x2e\xe0",  # bitrate 12500
    b"\0\4\2",  # in-band FEC
    b"\0\5\x15",  # 20 percent packet loss
    b"\0\x11\x65",  # 1 s of DRED
    b"\0\0\3\0\xfa\0",  # bitrate 64500
    b"\0\6\2",  # DTX
    b"\0\1\x0b",  # complexity 10
    b"\0\x12\2",  # QEXT
    b"\0\0\3\4\0\0",  # bitrate 262644
    b"\0\2\1",  # CBR
    b"\0\1\1",  # complexity 0
]
# Sample formats of encode_fuzzer.
FORMATS = [
    b"\0",  # 16-bit integers
    b"\1",  # 24-bit integers
    b"\2",  # floats
    b"\4\x7f\xff",  # integers up to 128 times full scale
    b"\5\0\xa4",  # floats up to 2^15
]


def read_records(path):
    """Returns the records of an opus_demo file, each an 8-byte header and a packet."""
    data = path.read_bytes()
    records, start = [], 0
    while start < len(data):
        end = start + 8 + int.from_bytes(data[start : start + 4], "big")
        records.append(data[start:end])
        start = end
    return records


def spread(items, count):
    """Returns up to `count` items at even distances."""
    return items[:: max(1, len(items) // count)][:count]


def split_padding(packet):
    """Returns the frame and the padding of a code 3 packet with one frame.

    Any other packet comes back whole, with empty padding.
    """
    if len(packet) < 3 or packet[0] & 3 != 3 or packet[1] != 0x41:
        return packet, b""
    start, length = 2, 0
    while packet[start] == 255:
        start += 1
        length += 254
    length += packet[start]
    end = len(packet) - length
    return packet[start + 1 : end], packet[end:]


def decode_seeds(streams):
    for records in streams:
        windows = [records[i : i + MAX_DECODES] for i in range(0, len(records), MAX_DECODES)]
        windows = [w for w in windows if max(map(len, w)) <= 8 + MAX_PACKET]
        yield from map(b"".join, spread(windows, 4))
        # The QEXT streams have their largest packets near the end.
        yield b"".join(max(windows, key=lambda w: sum(map(len, w))))


def encode_seeds(recordings):
    for i in range(60):
        rate, stereo, application = i % 6, i // 6 % 2, i // 12
        # The samples stay as they are at any rate, which only shifts the pitch.
        recording = recordings[i % len(recordings)].read_bytes()
        pcm = io.BytesIO(recording[len(recording) // 4 & ~3 :])
        sample_format = FORMATS[(i + i // 5) % len(FORMATS)]
        seed = bytes([i % 5, rate, stereo, application, i % 8, i % 7])
        for n, (index, units) in enumerate(DURATIONS):
            samples = RATES[rate] // 400 * units * (1 + stereo)
            seed += CONTROLS[(3 * i + n) % len(CONTROLS)]
            seed += bytes([4, 1, index, 3]) + pcm.read(2 * samples) + sample_format + b"\1\1"
        yield seed


def dred_seeds(streams):
    packets = [r[8:] for records in streams for r in records if DRED_HEADER in r[8:]]
    for i, packet in enumerate(spread(packets, 40)):
        frame, padding = split_padding(packet)
        dred = padding.partition(DRED_HEADER)[2]
        # The vectors have less than 100 bytes of DRED, so every other seed repeats them.
        if i % 2:
            dred = (dred * MAX_DRED_BYTES)[:MAX_DRED_BYTES]
        rate, sample_format = i % 6, i % 3
        seed = bytes([i % 5, rate, i % 2])
        seed += bytes([0, packet[0] >> 3, 0, len(frame)]) + frame
        seed += b"\1" + len(dred).to_bytes(2, "big") + dred
        # Decode the packet, parse 1 s of DRED and process it.
        seed += bytes([0, sample_format])
        seed += b"\3\1" + RATES[rate].to_bytes(3, "big") + bytes([rate, i % 2, 5])
        # Decode 20 ms from each of five positions in the DRED, then a loss and the packet.
        for n in range(1, 6):
            seed += b"\6\1" + (n * RATES[rate] // 50).to_bytes(3, "big") + bytes([sample_format, 7])
        seed += bytes([1, sample_format, 7, 0, sample_format])
        yield seed


def extensions_seeds(streams):
    for records in streams:
        packets = [r[8:] for r in records if split_padding(r[8:])[1]]
        for i, packet in enumerate(spread(packets, 4)):
            # One frame, and one of the arch levels.
            first = bytes([48 * i])
            yield first + packet
            yield first + split_padding(packet)[1]


def main():
    streams = [read_records(path) for path in sorted(VECTORS.glob("*.bit"))]
    recordings = sorted(VECTORS.glob("*.sw")) + sorted(VECTORS.glob("testvector??.dec"))
    if not streams or not recordings:
        raise SystemExit(f"no test vectors in {VECTORS}, run fetch_test_files.sh vectors")
    targets = {
        "decode": decode_seeds(streams),
        "encode": encode_seeds(recordings),
        "dred": dred_seeds(streams),
        "extensions": extensions_seeds(streams),
    }
    for target, seeds in targets.items():
        folder = ROOT / "fuzz" / "corpus" / f"{target}_fuzzer"
        folder.mkdir(parents=True, exist_ok=True)
        sizes = []
        for i, seed in enumerate(seeds):
            (folder / f"seed-{i:03}").write_bytes(seed)
            sizes.append(len(seed))
        print(f"{target}: {len(sizes)} seeds of {min(sizes)} to {max(sizes)} bytes")


if __name__ == "__main__":
    main()
