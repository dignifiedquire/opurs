# Parity with libogg

moggy aims to match libogg 1.3.6 exactly: the same pages, packets and errors for every sequence of calls. The C code is in `tools/libogg`, unchanged from the release.

## Functions

| libogg | moggy |
|---|---|
| `ogg_sync_init`, `ogg_sync_reset` | `PageSync::new`, `reset` |
| `ogg_sync_buffer`, `ogg_sync_wrote` | `PageSync::push_bytes` |
| `ogg_sync_pageseek`, `ogg_sync_pageout` | `PageSync::seek_page`, `next_page` |
| `ogg_stream_init`, `ogg_stream_reset`, `ogg_stream_reset_serialno` | `StreamDecoder::new`, `reset`, `reset_with_serial` |
| `ogg_stream_pagein`, `ogg_stream_packetout`, `ogg_stream_packetpeek` | `StreamDecoder::push_page`, `next_packet`, `peek_packet` |
| `ogg_stream_eos` | `StreamDecoder::has_last_packet` |
| `ogg_page_version`, `ogg_page_continued`, `ogg_page_bos`, `ogg_page_eos` | `Page::version`, `is_continued`, `is_first`, `is_last` |
| `ogg_page_granulepos`, `ogg_page_serialno`, `ogg_page_pageno`, `ogg_page_packets` | `Page::granule_position`, `serial`, `page_number`, `completed_packets` |
| `ogg_page_checksum_set` | `Page::set_checksum` |
| `ogg_sync_clear`, `ogg_sync_destroy`, `ogg_stream_clear`, `ogg_stream_destroy`, `ogg_packet_clear` | None, Rust frees the memory |
| `ogg_sync_check`, `ogg_stream_check` | None, the failing call returns the error |
| `ogg_stream_packetin`, `ogg_stream_iovecin`, `ogg_stream_pageout`, `ogg_stream_pageout_fill`, `ogg_stream_flush`, `ogg_stream_flush_fill` | Not ported yet |
| `oggpack_*`, `oggpackB_*` | Not ported yet |

## Comparison

- `tools/tests/lockstep.rs` makes the same random calls in moggy and in libogg, and compares every result. The input is a stream of pages with damaged, missing and inserted bytes, in blocks of any length.
- `tests/framing.rs` has the self tests of libogg for reading, with the pages that libogg expects.
- `tests/io.rs` reads with `std::io`, with errors, short reads and damaged data.

CI runs them on Linux, macOS and Windows, on x86-64, x86, aarch64 and 32-bit ARM. All except 32-bit ARM also run them without the feature `std`. On WebAssembly, it runs only the last two.

These cases are not compared:

- **Big-endian systems:** no test runs there. The code reads and writes all numbers byte by byte, and a lint forbids the byte order of the system.
- **A buffer of almost 2 GB:** the test covers only the first length that both refuse, in a buffer that has to grow.
- **Too little memory:** no test covers these errors.

## Differences

### With a `long` of 32 bits in C

libogg counts pages in a `long`. It has 32 bits on Windows and on 32-bit systems, and overflows there. moggy has the results of a 64-bit `long` on every system.

| Pages | moggy, and C with 64 bits | C with 32 bits |
|---|---|---|
| Page 0 follows page 4294967295 | Gap | No gap |
| Another page than 4294967295 follows page 4294967294 | Gap | No gap, and the start of an unfinished packet is dropped silently |

### Errors

`push_page` returns an error if there is too little memory, and keeps the buffered data. libogg clears the stream.

### Not possible in Rust

- **A page whose body has another length than its segment table:** `Page::new` returns an error. libogg reads or writes outside of its memory.
- **More bytes in `ogg_sync_wrote` than were written:** `push_bytes` does both steps. libogg returns the content of uninitialized memory.
- **Reading and writing with the same stream state:** `StreamDecoder` only reads. libogg writes outside of its memory.

### Additions

- **`PageSync::skip_incomplete_page`:** finds the pages behind a damaged header at the end of the input. libogg needs up to 65307 more bytes for it.
- **`StreamDecoder::set_next_page_number`:** does what a write to the public field `pageno` does in C.
- **`StreamDecoder::buffered_len`:** the difference of the public fields `body_fill` and `body_returned` in C.
- **`PageSync::read_from`:** reads directly into the buffer, as C programs do with `ogg_sync_buffer` and `ogg_sync_wrote`.
- **`PageReader`:** returns the pages of a `std::io::Read`. At the end of the input it calls `skip_incomplete_page`, so a cut or damaged end is a `Hole`. A program with libogg gets no error there.
- **`std::io::Write` for `PageSync`, and conversions of all errors into `std::io::Error`**
