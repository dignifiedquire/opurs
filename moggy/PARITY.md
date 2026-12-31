# Parity with libogg

moggy aims to match libogg 1.3.6 exactly: the same pages, packets, bits and errors for every sequence of calls. The C code is in [`tools/libogg`](https://github.com/dignifiedquire/opurs/tree/main/moggy/tools/libogg), unchanged from the release.

## Functions

| libogg | moggy |
|---|---|
| `ogg_sync_init`, `ogg_sync_reset` | `PageSync::new`, `reset` |
| `ogg_sync_buffer`, `ogg_sync_wrote` | `PageSync::push_bytes` |
| `ogg_sync_pageseek`, `ogg_sync_pageout` | `PageSync::seek_page`, `next_page` |
| `ogg_stream_init`, `ogg_stream_reset`, `ogg_stream_reset_serialno` | `StreamDecoder` and `StreamEncoder`: `new`, `reset`, `reset_with_serial` |
| `ogg_stream_pagein`, `ogg_stream_packetout`, `ogg_stream_packetpeek` | `StreamDecoder::push_page`, `next_packet`, `peek_packet` |
| `ogg_stream_packetin`, `ogg_stream_iovecin` | `StreamEncoder::push_packet`, `push_packet_parts` |
| `ogg_stream_pageout`, `ogg_stream_pageout_fill` | `StreamEncoder::next_page`, `next_page_with_fill` |
| `ogg_stream_flush`, `ogg_stream_flush_fill` | `StreamEncoder::flush_page`, `flush_page_with_fill` |
| `ogg_stream_eos` | `StreamDecoder` and `StreamEncoder`: `has_last_packet` |
| `ogg_page_version`, `ogg_page_continued`, `ogg_page_bos`, `ogg_page_eos` | `Page::version`, `is_continued`, `is_first`, `is_last` |
| `ogg_page_granulepos`, `ogg_page_serialno`, `ogg_page_pageno`, `ogg_page_packets` | `Page::granule_position`, `serial`, `page_number`, `completed_packets` |
| `ogg_page_checksum_set` | `Page::set_checksum` |
| `oggpack_writeinit`, `oggpack_reset` | `BitWriter::new`, `clear` |
| `oggpack_write`, `oggpack_writealign`, `oggpack_writecopy`, `oggpack_writetrunc` | `BitWriter::write_bits`, `align`, `copy_bits`, `set_bit_len` |
| `oggpack_get_buffer` | `BitWriter::as_bytes` |
| `oggpack_readinit` | `BitReader::new` |
| `oggpack_look`, `oggpack_read`, `oggpack_adv` | `BitReader::peek_bits`, `read_bits`, `skip_bits` |
| `oggpack_look1`, `oggpack_read1`, `oggpack_adv1` | The same three with 1 as the number of bits |
| `oggpack_bytes`, `oggpack_bits` | `BitWriter::byte_len`, `bit_len` and `BitReader::consumed_bytes`, `consumed_bits` |
| `oggpackB_*` | The same with `Msb` in place of `Lsb` as the type parameter |
| `ogg_sync_clear`, `ogg_sync_destroy`, `ogg_stream_clear`, `ogg_stream_destroy`, `ogg_packet_clear`, `oggpack_writeclear` | None, Rust frees the memory |
| `ogg_sync_check`, `ogg_stream_check`, `oggpack_writecheck` | None, the failing call returns the error |

## Comparison

- [`tools/tests/lockstep.rs`](https://github.com/dignifiedquire/opurs/blob/main/moggy/tools/tests/lockstep.rs) makes the same random calls in moggy and in libogg, and compares every result. The input is a stream of pages with damaged, missing and inserted bytes, in blocks of any length. For writing, it is packets of up to 200000 bytes with random limits for the pages. Both sides also read back what they have written. The calls that pack bits run in both orders.
- [`ogg_fuzzer.rs`](https://github.com/dignifiedquire/opurs/blob/main/fuzz/fuzz_targets/ogg_fuzzer.rs) does the same with inputs from libFuzzer, on Linux x86-64: files, calls that read, calls that write, and calls that pack bits. It starts from Ogg files with packets of the Opus test vectors. CI runs it for 60 s for each pull request, and for 10 minutes each night.
- `tests/framing.rs` has the self tests of libogg for pages and packets, with the pages that libogg expects.
- `tests/bitwise.rs` has the self tests of libogg for packing bits, with the bytes that libogg expects.
- `tests/io.rs` reads and writes with `std::io`, with errors, short reads and damaged data.

CI runs the tests on Linux, macOS and Windows, on x86-64, x86, aarch64 and 32-bit ARM. All except 32-bit ARM also run them without the feature `std`. On WebAssembly, it runs all but `lockstep.rs`.

These cases are not compared:

- **Big-endian systems:** no test runs there. The code reads and writes all numbers byte by byte, and a lint forbids the byte order of the system.
- **A buffer of almost 2 GB:** the test covers only the first length that both refuse, in a buffer that has to grow.
- **Too little memory:** no test covers these errors.
- **Writing more than 4294967296 pages:** no test writes so many.
- **`BitWriter::set_bit_len` with an end behind all bytes that were ever written:** moggy has zeros there. libogg has uninitialized memory.

## Differences

### With a `long` of 32 bits in C

A `long` has 32 bits on Windows and on 32-bit systems. moggy has the results of a 64-bit `long` on every system.

| Case | moggy, and C with 64 bits | C with 32 bits |
|---|---|---|
| Page 0 follows page 4294967295 | Gap | No gap |
| A page other than 4294967295 follows page 4294967294 | Gap | No gap, and the start of an unfinished packet is dropped silently |
| Number of the page written after page 4294967294 | 4294967295 | 0 |
| Reading the 32 bits of 4294967295 | 4294967295 | -1, as for an error |
| `bit_len` and `consumed_bits` from 256 MiB on | Correct | Overflow |

### Errors

If there is too little memory, `push_page`, `push_packet` and `push_packet_parts` return an error and keep the buffered data. libogg clears the stream.

`push_bytes` with no bytes returns `Ok`, also for a new `PageSync`. For a new state, `ogg_sync_buffer` returns a null pointer in this case, as for an error.

`BitWriter` clears its buffer after an error, as libogg does. Every later write returns the error again.

These calls access memory outside of the buffer in libogg, and are errors of `BitWriter`:

- `copy_bits` with more bits than the source has.
- `set_bit_len` with an end behind the buffer.

### Data of 2 GB and more

`push_packet` and `BitReader::new` take it. libogg stores the length in an `int`, and damages its state in `ogg_stream_packetin`. No test covers this.

`skip_bits` takes any number. In `oggpack_adv`, more than 2147483633 bits at once overflow an `int`.

### Skipping past the end

`skip_bits(1)` stops one bit behind the end, as `oggpack_adv(1)` does. `oggpack_adv1` does not check the end and counts on.

### Not possible in Rust

- **A page whose body has another length than its segment table:** `Page::new` returns an error. libogg reads or writes outside of its memory.
- **More bytes in `ogg_sync_wrote` than were written:** `push_bytes` does both steps. libogg returns the content of uninitialized memory.
- **Reading and writing with the same stream state:** `StreamDecoder` only reads, and `StreamEncoder` only writes. libogg writes outside of its memory.
- **Writing to a buffer for reading:** `BitReader` only reads. libogg calls `realloc` with the memory of the caller.
- **A negative size at which a page is full:** the size is unsigned. With a negative `nfill`, libogg ends a page after four packets, even if they have 0 bytes.
- **Negative numbers of bits:** all numbers are unsigned. After `oggpack_adv` with -8, libogg reads before its buffer.
- **Both orders of bits in one buffer:** the order is a part of the type. In libogg, the bits overlap.

### Additions

- **`PageSync::skip_incomplete_page`:** finds the pages behind a damaged header at the end of the input. libogg needs up to 65307 more bytes for it.
- **`StreamDecoder::set_next_page_number`:** does what a write to the public field `pageno` does in C.
- **`StreamDecoder::buffered_len`:** the difference of the public fields `body_fill` and `body_returned` in C.
- **`StreamDecoder::shrink_to_fit`:** gives back unused memory. A stream in libogg keeps its memory until `ogg_stream_clear`.
- **`PageSync::read_from`:** reads directly into the buffer, as C programs do with `ogg_sync_buffer` and `ogg_sync_wrote`.
- **`Page::write_to`:** writes the header and the body to a `std::io::Write`.
- **`PageReader`:** returns the pages of a `std::io::Read`. At the end of the input it calls `skip_incomplete_page`, so a cut or damaged end is a `Hole`. A program with libogg gets no error there.
- **`std::io::Write` for `PageSync`, and conversions of all errors into `std::io::Error`**
