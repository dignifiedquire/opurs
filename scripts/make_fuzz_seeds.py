#!/usr/bin/env python3
"""Cuts the test vectors into seeds for the fuzz targets.

Reads the files of `fetch_test_files.sh vectors` and writes to `fuzz/corpus`. Each `*_seeds`
function follows the input format in the fuzz target of the same kind.
"""

import io
import pathlib
import random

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
# Bitrates of multistream_fuzzer for all streams together.
STREAM_RATES = [b"\0\3" + (rate - 500).to_bytes(3, "big") for rate in (48_000, 96_000, 256_000)]
# Controls of multistream_fuzzer for one stream or all of them.
STREAM_CONTROLS = [
    b"\1\2",  # complexity 1
    b"\1\x0b",  # complexity 10
    b"\2\1",  # CBR
    b"\4\2",  # in-band FEC
    b"\5\x15",  # 20 percent packet loss
    b"\7\1",  # application Audio
    b"\x08\1",  # voice
    b"\x09\0\3",  # wideband
    b"\x0a\4",  # at most superwideband
    b"\x0b\0\2",  # mono
    b"\x0c\x09",  # samples of 16 bits
    b"\x0d\4",  # frames of 10 ms
    b"\x0e\2",  # no prediction
    b"\x0f\2",  # no phase inversion
    b"\x10\1",  # SILK
    b"\x11\x65",  # 1 s of DRED
    b"\x12\2",  # QEXT
]
# Encoder layouts of the two codecs of multistream_fuzzer with their channel counts.
MULTISTREAM_LAYOUTS = [
    (b"\1\1\5", 6),  # surround 5.1
    (b"\1\0\1", 2),  # family 0
    (b"\1\4\2", 4),  # first order ambisonics
    (b"\1\6\1\1\1\0\1", 4),  # two streams, one coupled, and an input for two channels
    (b"\1\5\2", 3),  # family 255
]
PROJECTION_LAYOUTS = [(b"\1\0", 4), (b"\1\3", 6), (b"\1\5", 9)]
# Mapping families with channel counts that random inputs rarely have. Family 2 has no layout for
# 226 channels, and family 255 has none for 256.
LARGE_LAYOUTS = [(2, count) for count in (25, 121, 225, 226, 227)]
LARGE_LAYOUTS += [(255, count) for count in (7, 64, 201, 255, 256)]
# Encoder layouts for operations on a single stream: the codec, the layout, and the numbers of
# streams and of coupled streams.
SINGLE_STREAM_LAYOUTS = [
    (0, b"\1\1\5", 4, 2),  # surround 5.1
    (1, b"\1\0", 2, 2),  # first order projection
    (0, b"\1\5\2", 3, 0),  # family 255
    (1, b"\1\5", 5, 4),  # second order projection
]
# Decoder outputs of both for two coupled streams: one channel for each decoded one.
MULTISTREAM_OUTPUT = b"\2\3\0\1\2\3"
PROJECTION_OUTPUT = b"\2\3\1" + b"\xff\x3f\1\x20\0\xe0\0\x10" * 4
# Controls of custom_fuzzer.
CUSTOM_CONTROLS = [
    b"\0\1",  # complexity 0
    b"\0\x0b",  # complexity 10
    b"\1\3\0\xfa\0",  # bitrate 64500
    b"\1\3\5\0\0",  # bitrate 328180
    b"\2\2",  # VBR
    b"\3\1",  # no constraint for VBR
    b"\4\x15",  # 20 percent packet loss
    b"\5\x09",  # samples of 16 bits
    b"\6\1",  # no header
    b"\6\2",  # header
    b"\7\2",  # no phase inversion
    b"\x08\0\x0f",  # 15 bands
    b"\x08\1",  # all bands
    b"\x09\1",  # no prediction
    b"\x0a\1",  # mono
    b"\x0b\2",  # QEXT
]
# The most sample bytes that a frame of multistream_fuzzer and custom_fuzzer takes.
STREAM_FRAME_INPUT = 512
CUSTOM_FRAME_INPUT = 1024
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


def raw_packet(packet):
    """Returns the input that the targets read `packet` from."""
    return (len(packet) - 1).to_bytes(2, "big") + packet


def delimit(packet):
    """Returns a code 0 or 1 packet with a size field for its last frame."""
    size = (len(packet) - 1) >> (packet[0] & 3)
    first = size if size < 252 else 252 + (size & 3)
    field = [first] if size < 252 else [first, (size - first) >> 2]
    return packet[:1] + bytes(field) + packet[1:]


def pair_streams(streams):
    """Returns packets of two streams, made of consecutive packets with the same duration."""
    pairs = []
    for records in streams:
        packets = [r[8:] for r in records if 9 < len(r) < 700]
        for a, b in zip(packets, packets[1:]):
            if a[0] & 3 < 2 and a[0] & 0xFB == b[0] & 0xFB:
                pairs.append(delimit(a) + b)
    return pairs


def draw_signal(kind, pcm, size):
    """Returns the input for a frame of recorded samples, a sine in each channel, or noise."""
    if kind == 0:
        return b"\3" + pcm.read(size)
    if kind == 1:
        return b"\1" + (5000).to_bytes(2, "big") + b"\0\x40"
    return b"\2\0\x20\1\2\3\4"


def stream_seeds(streams, recordings, kind, layouts, output):
    # Decode the packet, conceal it and one more, conceal it, or decode its FEC first.
    receptions = [b"\0\0\0", b"\0\1\0", b"\7\2\0\x0c\1\0", b"\7\1\0", b"\x08\0\0\2\0"]
    for i in range(90):
        rng = random.Random(i)
        rate = rng.randrange(6)
        layout, channels = layouts[i % len(layouts)]
        recording = rng.choice(recordings).read_bytes()
        pcm = io.BytesIO(recording[len(recording) // 4 & ~3 :])
        seed = bytes([kind, rng.randrange(5), rng.randrange(6), 0, rate]) + layout
        seed += bytes([rng.randrange(5), 0])
        # Surround has masks only with a bitrate.
        seed += b"\7" + rng.choice(STREAM_RATES)
        for control in rng.sample(STREAM_CONTROLS, 2):
            seed += b"\x08" + bytes([rng.randrange(2)]) + control
        for _ in range(4):
            seed += b"\7" + rng.choice(STREAM_CONTROLS)
            index, units = rng.choice(DURATIONS)
            size = min(2 * RATES[rate] // 400 * units * channels, STREAM_FRAME_INPUT)
            seed += bytes([0, 1, index]) + draw_signal(rng.randrange(3), pcm, size)
            seed += rng.choice(FORMATS) + b"\1\1" + rng.choice(receptions)
            if rng.randrange(8) == 0:
                seed += b"\x09"
        if i % 6 == 0:
            # A pause in frames of 20 ms. It uses up the work of an input, so it comes last.
            seed += b"\6\1" + 15 * b"\0\0\0"
        yield seed
    # Fill small buffers. The length of a stream in its packet takes two bytes from 252 bytes on.
    for i, (layout, _) in enumerate(layouts):
        seed = bytes([kind, i % 5, 4, 0, 4]) + layout + b"\1\0" + b"\7\0\1"
        for size in range(250, 264):
            # Frames of 5 ms with noise.
            seed += b"\0\1\1" + draw_signal(2, None, 0) + b"\0\1\0" + size.to_bytes(2, "big")
            seed += b"\0\0\0"
        yield seed
    # Decode packets of two streams, with a loss after each fourth one.
    pairs = pair_streams(streams)
    starts = range(0, len(pairs) - 8, max(1, len(pairs) // 30))
    for i, start in enumerate(starts):
        seed = bytes([kind, i % 5, i % 6, 2, 1, 1]) + output
        for n, packet in enumerate(pairs[start : start + 8]):
            seed += b"\x0d" + raw_packet(packet) + bytes([0, n % 3, 0])
            if n % 4 == 3:
                seed += bytes([12, n % 3, 0])
        yield seed


def large_layout_seeds():
    for i, (family, channels) in enumerate(LARGE_LAYOUTS):
        seed = bytes([0, i % 5, 4, 0, 4, 0, 1])
        # The counts start at -1.
        seed += (channels + 1).to_bytes(2, "big") + (family + 1).to_bytes(2, "big") + b"\1\0"
        # A frame of 5 ms with noise. An input with more than 19 streams ends before it.
        yield seed + b"\0\1\1" + draw_signal(2, None, 0) + b"\0\1\1\0\0\0"


def single_stream_seeds(recordings):
    # Decode the packet, conceal it, or decode its FEC first.
    receptions = [b"\0\0\0", b"\7\1\0", b"\x08\0\0\2\0"]
    for i in range(32):
        rng = random.Random(i)
        kind, layout, streams, coupled = SINGLE_STREAM_LAYOUTS[i % len(SINGLE_STREAM_LAYOUTS)]
        rate = rng.randrange(6)
        recording = rng.choice(recordings).read_bytes()
        pcm = io.BytesIO(recording[len(recording) // 4 & ~3 :])
        seed = bytes([kind, rng.randrange(5), rng.randrange(6), 0, rate]) + layout
        seed += bytes([rng.randrange(5), 0]) + b"\7" + STREAM_RATES[2]
        for n in range(4):
            # Encode for all streams first, so the encode of a single stream follows on its state.
            index, units = rng.choice(DURATIONS[:5])
            seed += bytes([0, 1, index]) + draw_signal(1 + n % 2, None, 0)
            seed += b"\0\1\1" + rng.choice(receptions)
            stream = rng.randrange(streams)
            seed += bytes([8, stream]) + rng.choice(STREAM_CONTROLS)
            channels = 2 if stream < coupled else 1
            size = min(2 * RATES[rate] // 400 * units * channels, STREAM_FRAME_INPUT)
            seed += bytes([16, stream, 1, 1, index]) + draw_signal(rng.randrange(3), pcm, size)
            seed += rng.choice(FORMATS) + b"\1\1" + rng.choice(receptions)
            if n % 2 == 1:
                seed += bytes([16, stream, 0])
        yield seed
    # Encode DRED on a single stream, and decode it on the same stream.
    for i in range(12):
        rng = random.Random(i)
        kind, layout, streams, _ = SINGLE_STREAM_LAYOUTS[i % len(SINGLE_STREAM_LAYOUTS)]
        stream = i % streams
        recording = recordings[i % len(recordings)].read_bytes()
        pcm = io.BytesIO(recording[len(recording) // 4 & ~3 :])
        seed = bytes([kind, i % 5, 4, 0, 4]) + layout + b"\1\0"
        # A bitrate, 20 percent packet loss and 1 s of DRED.
        for control in (STREAM_RATES[1], b"\5\x15", b"\x11\x65"):
            seed += bytes([8, stream]) + control
        for n in range(16):
            # Frames of 20 ms, of which the first eight arrive.
            seed += bytes([16, stream, 1, 1, 3]) + draw_signal(0, pcm, STREAM_FRAME_INPUT)
            seed += b"\0\1\1"
            seed += b"\0\0\0" if n < 8 else b"\x09"
        # Parse up to 1 s at 48 kHz, and process it later or at once. Then conceal three frames, each
        # from any sample of the first 100 ms.
        seed += bytes([18, stream, 0, 1]) + (48000).to_bytes(3, "big") + bytes([4, i % 2])
        seed += bytes([18, stream, 2])
        for _ in range(3):
            offset = rng.randrange(4800).to_bytes(3, "big")
            seed += bytes([18, stream, 3, 1]) + offset + bytes([i % 3, 7])
        yield seed


def multistream_seeds(streams, recordings):
    yield from stream_seeds(streams, recordings, 0, MULTISTREAM_LAYOUTS, MULTISTREAM_OUTPUT)
    yield from stream_seeds(streams, recordings, 1, PROJECTION_LAYOUTS, PROJECTION_OUTPUT)
    yield from large_layout_seeds()
    yield from single_stream_seeds(recordings)


def add_extensions(packet, rng):
    """Returns a code 0 packet as a code 3 packet with a short and a long extension.

    Any other packet comes back whole.
    """
    if packet[0] & 3:
        return packet
    size = rng.choice([0, 3, 254, 255])
    # A length byte of 255 means that another one follows.
    lengths = b"\xff\0" if size == 255 else bytes([size])
    padding = b"\x07a" + b"\x51" + lengths + bytes(size)
    count = b"\xff" * ((len(padding) - 1) // 254) + bytes([(len(padding) - 1) % 254 + 1])
    return bytes([packet[0] | 3, 0x41]) + count + packet[1:] + padding


def repacketizer_seeds(streams):
    for i, records in enumerate(streams):
        packets = [r[8:] for r in records if 9 < len(r) < 600]
        for start in (len(packets) // 4, len(packets) // 2):
            rng = random.Random(2 * i + (start > len(packets) // 4))
            same = [p for p in packets[start:] if p[0] & 0xFC == packets[start][0] & 0xFC][:4]
            seed = bytes([same[0][0] >> 2])
            for packet in same:
                if rng.randrange(2):
                    packet = add_extensions(packet, rng)
                # Queue the packet and parse it.
                seed += b"\1\0" + raw_packet(packet) + b"\0\0\x0b"
            # Write all frames, then ranges of them into buffers of about the needed size.
            seed += b"\0\7" + bytes([rng.randrange(3)])
            for begin in range(3):
                seed += b"\0\x09\1" + bytes([begin, rng.randrange(3), rng.randrange(1, 3)])
            # Pad that packet with and without extensions, and unpad it.
            seed += b"\0\x0c\3" + bytes([rng.randrange(256)])
            seed += b"\0\x0d\3\x40" + bytes([i % 2]) + b"\2\1\1\3\5\0abc\1\1\1\x40\0d"
            seed += b"\0\x0e"
            yield seed


def custom_seeds(streams, recordings):
    # Decode the packet, or lose it and one more before the next one.
    receptions = [b"\3\0\2", b"\3\2\2", b"\1\1\2\5\2\2\5\0\2"]
    for i in range(96):
        rng = random.Random(i)
        stereo, rate = rng.randrange(2), i % 2
        recording = rng.choice(recordings).read_bytes()
        pcm = io.BytesIO(recording[len(recording) // 4 & ~3 :])
        seed = bytes([1, rng.randrange(5), rate, stereo, rng.randrange(2), rng.randrange(2)])
        for _ in range(6):
            seed += b"\0" + rng.choice(CUSTOM_CONTROLS) + b"\0"
            index = rng.randrange(4)
            size = min(2 * (120 << rate << index) * (1 + stereo), CUSTOM_FRAME_INPUT)
            seed += bytes([8, 1, index]) + draw_signal(rng.randrange(3), pcm, size)
            seed += rng.choice(FORMATS) + b"\1\1" + rng.choice(receptions)
        yield seed
    # Frames of constant samples around the limit for silence, which is 1 >> depth.
    for i, depth in enumerate((8, 16, 24, 24)):
        rate, exponent = i % 2, 15 - depth + (i == 3)
        seed = bytes([1, i, rate, 0, 0, 1]) + b"\0\5" + bytes([depth - 7, 0])
        for index in range(4):
            size = min(2 * (120 << rate << index), CUSTOM_FRAME_INPUT)
            seed += bytes([8, 1, index, 3]) + size // 2 * b"\1\0"
            seed += b"\5" + (exponent + 149).to_bytes(2, "big") + b"\1\1\3\0\2"
        yield seed
    # Decode CELT packets with a header, and conceal two losses after them.
    for i, records in enumerate(streams):
        packets = [r[8:] for r in records if len(r) > 9 and r[8] & 0x83 == 0x80]
        for start in range(0, len(packets), max(1, len(packets) // 2))[:2]:
            seed = bytes([1, i % 5, 0, 1, 1, 1])
            for n, packet in enumerate(packets[start : start + 8]):
                # The size of the output is the duration of the packet.
                size = bytes([0, packet[0] >> 3 & 3])
                seed += b"\7" + raw_packet(packet) + bytes([3, n % 3]) + size
            yield seed + b"\5\0\2\5\2\2"
        # Frames that run out of bits inside their header.
        seed = bytes([1, i % 5, 0, 1, 1, 1])
        for n, packet in enumerate(spread(packets, 20)):
            size = bytes([0, packet[0] >> 3 & 3])
            seed += b"\7" + raw_packet(packet[: 3 + n % 4]) + bytes([3, n % 3]) + size
        if packets:
            yield seed


def ogg_file(packets, number, segments):
    """Returns pages with up to `segments` segments, without checksums, from page `number` on."""
    lens, ends, body = [], [], b"".join(packets)
    for packet in packets:
        lens += [255] * (len(packet) // 255) + [len(packet) % 255]
        ends += [False] * (len(packet) // 255) + [True]
    pages, start, position = b"", 0, 0
    for i in range(0, len(lens), segments):
        table = lens[i : i + segments]
        position += 960 * sum(ends[i : i + segments])
        # A page continues a packet, or is the first or the last one.
        flags = (i > 0 and not ends[i - 1]) + 2 * (i == 0) + 4 * (i + segments >= len(lens))
        granule = position if any(ends[i : i + segments]) else 2**64 - 1
        pages += b"OggS\0" + bytes([flags]) + granule.to_bytes(8, "little") + b"\7\0\0\0"
        pages += (number % 2**32).to_bytes(4, "little") + bytes(4) + bytes([len(table), *table])
        pages += body[start : start + sum(table)]
        start, number = start + sum(table), number + 1
    return pages


def ogg_seeds(streams):
    for i, records in enumerate(streams):
        rng = random.Random(i)
        packets, size = [b"OpusHead\1\2\x38\1\x80\xbb\0\0\0\0\0", b"OpusTags" + bytes(8)], 0
        for record in records[len(records) // 2 :]:
            size += len(record)
            if size > 3000:
                break
            packets.append(record[8:])
        # The second file has the highest page numbers and wraps to 0, and the third one has damage.
        for number, segments in ((0, 20), (2**32 - 3, 3), (0, 6)):
            pages = ogg_file(packets, number, segments)
            wrong_checksums = 0
            if (number, segments) == (0, 6):
                at = rng.randrange(len(pages))
                pages = pages[:at] + b"OggOggS" + pages[at + rng.randrange(40) : -5]
                wrong_checksums = 1 << rng.randrange(8)
            blocks = b"".join(rng.choice([26, 500, 4095]).to_bytes(2, "little") for _ in range(3))
            yield bytes([0, wrong_checksums, rng.randrange(2), rng.randrange(2)]) + blocks + pages
    # Every byte string is a list of calls in the other parts.
    for i in range(90):
        rng = random.Random(i)
        yield bytes([1 + i % 3]) + rng.randbytes(rng.randrange(50, 1500))


def packet_samples(packet):
    """Returns the samples of a packet at 48 kHz, or 0 if it is empty."""
    if not packet:
        return 0
    config = packet[0] >> 3
    if config < 12:
        frame = (480, 960, 1920, 2880)[config & 3]
    elif config < 16:
        frame = (480, 960)[config & 1]
    else:
        frame = 120 << (config & 3)
    count = (1, 2, 2, packet[1] & 63 if len(packet) > 1 else 0)[packet[0] & 3]
    return frame * count


def ogg_page(flags, position, serial, number, packets):
    """Returns a page without its checksum."""
    table = b"".join(b"\xff" * (len(p) // 255) + bytes([len(p) % 255]) for p in packets)
    header = b"OggS\0" + bytes([flags]) + position.to_bytes(8, "little")
    header += serial.to_bytes(4, "little") + number.to_bytes(4, "little") + bytes(4)
    return header + bytes([len(table)]) + table + b"".join(packets)


def opus_pages(packets, serial, packets_per_page, channels, family, position=0):
    """Returns the pages of an Ogg Opus stream that starts at `position`, without checksums."""
    head = b"OpusHead\1" + bytes([channels]) + b"\x38\1\x80\xbb\0\0\0\0" + bytes([family])
    if family > 0:
        head += bytes([1, channels - 1, *range(channels)])
    pages = [ogg_page(2, 0, serial, 0, [head])]
    pages.append(ogg_page(0, 0, serial, 1, [b"OpusTags" + bytes(8)]))
    for i in range(0, len(packets), packets_per_page):
        group = packets[i : i + packets_per_page]
        # The highest value means that the page has no position.
        position = min(position + sum(map(packet_samples, group)), 2**64 - 1)
        is_last = i + packets_per_page >= len(packets)
        if is_last:
            # The page cuts off 88 samples.
            position = max(position - 88, 0)
        pages.append(ogg_page(4 * is_last, position, serial, len(pages), group))
    return pages


def checksum(bits, polynomial, data):
    """Returns a checksum of FLAC."""
    value, top = 0, 1 << (bits - 1)
    for byte in data:
        value ^= byte << (bits - 8)
        for _ in range(8):
            value = (value << 1 ^ (polynomial if value & top else 0)) & (2 * top - 1)
    return value.to_bytes(bits // 8, "big")


def flac_frame(rng, number, channels, bits):
    """Returns a frame with 192 samples for each channel."""
    code = {8: 1, 12: 2, 16: 4, 20: 5, 24: 6}[bits]
    # Some stereo frames have the difference of the channels, which needs one more bit.
    layout = 8 if channels == 2 and rng.random() < 0.5 else channels - 1
    header = bytes([0xFF, 0xF8, 0x10, layout << 4 | code << 1, number])
    text = ""
    for channel in range(channels):
        width = bits + (layout == 8 and channel == 1)
        kind = rng.randrange(4)
        # A constant, all samples, a fixed predictor or one with a coefficient.
        order = (0, 0, rng.randrange(5), 1)[kind]
        text += f"0{(0, 1, 8 + order, 32)[kind]:06b}0"
        # After a predictor, large samples soon need more bits than the format has.
        size = width - 4 if kind < 2 else 3
        count = (1, 192, order, 1)[kind]
        text += "".join(f"{rng.getrandbits(size):0{width}b}" for _ in range(count))
        if kind == 3:
            # The precision is 5 bits, the shift is 3 and the coefficient is 7.
            text += "0100" + "00011" + "00111"
        if kind >= 2:
            text += "00" + "0001"
            for count in (96 - order, 96):
                text += "0011"
                for _ in range(count):
                    text += "0" * rng.randrange(3) + f"1{rng.getrandbits(3):03b}"
    text += "0" * (-len(text) % 8)
    frame = header + checksum(8, 0x07, header) + int(text, 2).to_bytes(len(text) // 8, "big")
    return frame + checksum(16, 0x8005, frame)


def flac_seeds():
    for i in range(32):
        rng = random.Random(i)
        channels, bits = (1, 2, 2, 3, 6)[i % 5], (16, 24, 8, 12, 20, 16)[i % 6]
        rate = (48_000, 44_100, 96_000, 8000)[i // 2 % 4]
        frames = [flac_frame(rng, number, channels, bits) for number in range(1 + i % 4)]
        if i % 8 == 7:
            # The header of a frame without the rest, many times.
            frames += [frames[0][:6]] * 500
        packed = rate << 44 | channels - 1 << 41 | bits - 1 << 36 | 192 * (1 + i % 4)
        info = b"\0\xc0\0\xc0" + bytes(6) + packed.to_bytes(8, "big") + bytes(16)
        tags = [b"TITLE=a", b"REPLAYGAIN_ALBUM_GAIN=-7.89 dB", b"replaygain_track_gain=1.5"]
        tags = b"".join(len(tag).to_bytes(4, "little") + tag for tag in tags)
        gif = b"GIF89a\x20\0\x20\0\0"
        picture = bytes([0, 0, 0, 3]) + b"\0\0\0\x09image/gif" + bytes(4 + 16)
        picture += len(gif).to_bytes(4, "big") + gif
        blocks = [(4, bytes(4) + b"\3\0\0\0" + tags), (6, picture), (1, bytes(9))][: i % 4]
        blocks = [(0, info), *blocks]
        packets = []
        for number, (kind, block) in enumerate(blocks):
            kind |= 0x80 * (number + 1 == len(blocks))
            packets.append(bytes([kind]) + len(block).to_bytes(3, "big") + block)
        packets[0] = b"fLaC" + packets[0]
        packets += frames
        if i % 3 == 2:
            # The fuzzer sets the checksums of the pages.
            packets[0] = b"\x7fFLAC\1\0\0" + bytes([len(blocks) - 1]) + packets[0]
            packets = [
                ogg_page(2 * (number == 0), 0, 1, number, [packet])
                for number, packet in enumerate(packets[:40])
            ]
        yield b"\2" + b"".join(packets)


def cli_seeds(streams):
    for i, records in enumerate(streams):
        packets, size = [], 0
        for record in records[len(records) // 2 :]:
            size += len(record)
            if size > 3000:
                break
            # An empty packet stands for a lost one.
            packets.append(record[8:])
        family = (0, 0, 1, 255)[i % 4]
        first = opus_pages(packets, 1, 5, 2, family)
        second = opus_pages(packets[:4], 2, 2, 1 + i // 4 % 2, family)
        late = opus_pages(packets, 1, 5, 2, family, 2**64 - 8000)
        # Two frames cannot have an odd length in total.
        damaged = opus_pages([*packets[:-1], b"\xfd\1\2\3"], 1, 5, 2, family)
        # The end of this stream is before its first sample to play, on the first or second page.
        early = opus_pages(packets[: 1 + i % 2], 1, 1, 2, family)
        early[-1] = early[-1][:6] + (100).to_bytes(8, "little") + early[-1][14:]
        for kind, pages in enumerate(
            [
                first,
                first + second,
                # Both streams play at the same time.
                [first[0], second[0], *first[1:3], *second[1:], *first[3:]],
                [*first[:3], *first[4:]],
                [*first[:3], *first[4:], *second],
                late,
                damaged,
                early,
            ]
        ):
            # A quarter of the files also comes through a pipe, in pieces of up to 239 bytes. Two of
            # five have another sample rate.
            start = bytes([0, i % 2, i // 2 % 2, i % 5, (i + kind) % 4, 34 * kind, 0, 0, 0])
            yield start + b"".join(pages)
    # Every byte string is a list of options and samples in the second part.
    for i in range(60):
        rng = random.Random(i)
        yield b"\1" + rng.randbytes(rng.randrange(50, 1500))
    for i in range(6):
        rng = random.Random(i)
        code, bits = ((1, 16), (1, 8), (1, 24), (3, 32), (1, 16), (1, 32))[i]
        channels = (2, 1, 3, 2, 0, 6)[i]
        align = channels * bits // 8
        wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0" + bytes([code, 0, channels, 0])
        wav += b"\x80\xbb\0\0"
        wav += (48_000 * align).to_bytes(4, "little") + bytes([align, 0, bits, 0]) + b"data"
        yield b"\2" + wav + (300 * align).to_bytes(4, "little") + rng.randbytes(300 * align + 10)
    yield from flac_seeds()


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
        "multistream": multistream_seeds(streams, recordings),
        "repacketizer": repacketizer_seeds(streams),
        "custom": custom_seeds(streams, recordings),
        "ogg": ogg_seeds(streams),
        "cli": cli_seeds(streams),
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
