//! Compares moggy with libogg on the same generated input.
//!
//! `ogg.c` has the loops in C, which `build.rs` compiles together with libogg. Each case compares the
//! results of both sides before it times them.
//!
//! There is no LTO between the loops in C and libogg, as in a program that links libogg. So the
//! compiler can inline moggy into its loops, but not libogg.
//!
//! Run with: `cargo bench -p moggy-tools --bench ogg`

#![allow(unsafe_code, reason = "calls the loops in C")]

use std::{
    ffi::{c_int, c_long, c_uchar},
    hint::black_box,
    iter, ptr,
};

use criterion::{
    BenchmarkGroup, Criterion, Throughput, criterion_group, criterion_main, measurement::WallTime,
};
use moggy::{
    BitOrder, BitReader, BitWriter, EndOfStream, Lsb, Msb, Page, PageSync, StreamDecoder,
    StreamEncoder,
};
use moggy_tools as _;

const DATA_LEN: usize = 1 << 20;
/// The length of the blocks that the example programs of libogg read.
const BLOCK_LEN: usize = 4096;
/// Packets of 20 ms at 64 kbit/s, and packets that fill the largest page.
const PACKETS: [(&str, usize); 2] = [("speech", 160), ("large_pages", 65_024)];
/// The words that a round packs.
const WORDS: usize = 2000;
/// The bytes that a round copies.
const COPY_LEN: usize = 8192;
/// How often an iteration fills the same `BitWriter`.
const ROUNDS: usize = 64;

unsafe extern "C" {
    fn bench_read(file: *const c_uchar, len: c_long, block: c_long, out: *mut c_uchar) -> c_long;
    fn bench_write(
        data: *const c_uchar,
        len: c_long,
        packet_len: c_long,
        out: *mut c_uchar,
    ) -> c_long;
    fn bench_pack(
        msb: c_int,
        words: *const u32,
        bits: *const c_int,
        count: c_long,
        rounds: c_long,
        out: *mut c_uchar,
    ) -> c_long;
    fn bench_copy(
        msb: c_int,
        source: *const c_uchar,
        len: c_long,
        offset: c_int,
        rounds: c_long,
        out: *mut c_uchar,
    ) -> c_long;
    fn bench_unpack(
        msb: c_int,
        packed: *const c_uchar,
        len: c_long,
        bits: *const c_int,
        count: c_long,
        rounds: c_long,
        out: *mut u32,
    ) -> u32;
}

trait Order: BitOrder {
    const LABEL: &str;
    const MSB: c_int;
}

impl Order for Lsb {
    const LABEL: &str = "lsb";
    const MSB: c_int = 0;
}

impl Order for Msb {
    const LABEL: &str = "msb";
    const MSB: c_int = 1;
}

/// Returns the numbers of a linear congruential generator.
fn random() -> impl Iterator<Item = u32> {
    let mut state = 1_u64;
    iter::repeat_with(move || {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        (state >> 32) as u32
    })
}

fn random_bytes(len: usize) -> Vec<u8> {
    random().map(|word| word as u8).take(len).collect()
}

fn long(len: usize) -> c_long {
    len.try_into().unwrap()
}

/// Passes each packet of the file to `out`, and returns the length of all.
fn read(file: &[u8], mut out: impl FnMut(&[u8])) -> usize {
    let mut len = 0;
    let mut sync = PageSync::new();
    let mut stream = StreamDecoder::new(0);
    for block in file.chunks(BLOCK_LEN) {
        sync.push_bytes(block).unwrap();
        while let Ok(Some(page)) = sync.next_page() {
            stream.push_page(&page).unwrap();
            while let Ok(Some(packet)) = stream.next_packet() {
                len += packet.data.len();
                out(packet.data);
            }
        }
    }
    len
}

/// Runs a loop in C and returns the length of its result. A second run writes the result to `out`.
fn run_c(out: Option<&mut Vec<u8>>, run: impl Fn(*mut c_uchar) -> c_long) -> usize {
    let len = run(ptr::null_mut()).try_into().unwrap();
    if let Some(out) = out {
        out.resize(len, 0);
        run(out.as_mut_ptr());
    }
    len
}

fn read_in_c(file: &[u8], out: Option<&mut Vec<u8>>) -> usize {
    let len = long(file.len());
    run_c(out, |out| {
        // SAFETY: `file` has `len` bytes. `out` is null or has the length that C returned for the
        // same input.
        unsafe { bench_read(file.as_ptr(), len, long(BLOCK_LEN), out) }
    })
}

/// Passes each page to `out`, and returns the length of all.
fn write(data: &[u8], packet_len: usize, mut out: impl FnMut(&Page<'_>)) -> usize {
    let mut len = 0;
    let mut put = |page: Page<'_>| {
        len += page.header().len() + page.body().len();
        out(&page);
    };
    let mut stream = StreamEncoder::new(0);
    let mut granule_position = 0;
    for packet in data.chunks_exact(packet_len) {
        let position = Some(granule_position);
        stream
            .push_packet(packet, position, EndOfStream::No)
            .unwrap();
        granule_position += packet_len as i64;
        while let Some(page) = stream.next_page() {
            put(page);
        }
    }
    while let Some(page) = stream.flush_page() {
        put(page);
    }
    len
}

fn write_in_c(data: &[u8], packet_len: usize, out: Option<&mut Vec<u8>>) -> usize {
    assert!(data.len().is_multiple_of(packet_len));
    let len = long(data.len());
    run_c(out, |out| {
        // SAFETY: `data` has `len` bytes, which are whole packets. `out` is null or has the length
        // that C returned for the same input.
        unsafe { bench_write(data.as_ptr(), len, long(packet_len), out) }
    })
}

/// Times both sides on input of `len` bytes.
fn time<A, B>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    label: &str,
    len: usize,
    mut moggy: impl FnMut() -> A,
    mut c: impl FnMut() -> B,
) {
    group.throughput(Throughput::Bytes(len as u64));
    group.bench_function(format!("{label}/moggy"), |b| b.iter(&mut moggy));
    group.bench_function(format!("{label}/c"), |b| b.iter(&mut c));
}

fn reading(c: &mut Criterion) {
    let mut group = c.benchmark_group("reading");
    for (label, packet_len) in PACKETS {
        let mut file = Vec::new();
        let data = random_bytes(DATA_LEN / packet_len * packet_len);
        write(&data, packet_len, |page| {
            file.extend([page.header(), page.body()].concat());
        });

        let mut ours: Vec<u8> = Vec::new();
        read(&file, |packet| ours.extend(packet));
        let mut theirs = Vec::new();
        read_in_c(&file, Some(&mut theirs));
        assert!(ours == data && theirs == data);
        time(
            &mut group,
            label,
            file.len(),
            || {
                read(black_box(&file), |packet| {
                    black_box(packet);
                })
            },
            || read_in_c(black_box(&file), None),
        );
    }
}

fn writing(c: &mut Criterion) {
    let mut group = c.benchmark_group("writing");
    for (label, packet_len) in PACKETS {
        let data = random_bytes(DATA_LEN / packet_len * packet_len);

        let mut ours = Vec::new();
        write(&data, packet_len, |page| {
            ours.extend([page.header(), page.body()].concat());
        });
        let mut theirs = Vec::new();
        write_in_c(&data, packet_len, Some(&mut theirs));
        assert!(ours == theirs);
        time(
            &mut group,
            label,
            data.len(),
            || {
                write(black_box(&data), packet_len, |page| {
                    black_box(page);
                })
            },
            || write_in_c(black_box(&data), packet_len, None),
        );
    }
}

/// Returns words with random numbers of bits from 1 to 32.
fn words() -> (Vec<u32>, Vec<u32>) {
    let bits = random().map(|word| word % 32 + 1);
    (
        random().skip(WORDS).take(WORDS).collect(),
        bits.take(WORDS).collect(),
    )
}

fn pack<O: Order>(writer: &mut BitWriter<O>, words: &[u32], bits: &[u32]) {
    writer.clear();
    for (&word, &bits) in words.iter().zip(bits) {
        writer.write_bits(word, bits).unwrap();
    }
}

fn pack_in_c<O: Order>(words: &[u32], bits: &[c_int], out: Option<&mut Vec<u8>>) -> usize {
    assert_eq!(words.len(), bits.len());
    let (count, rounds) = (long(words.len()), long(ROUNDS));
    run_c(out, |out| {
        // SAFETY: `words` and `bits` have `count` elements. `out` is null or has the length that C
        // returned for the same input.
        unsafe { bench_pack(O::MSB, words.as_ptr(), bits.as_ptr(), count, rounds, out) }
    })
}

fn copy<O: Order>(writer: &mut BitWriter<O>, source: &[u8], offset: u32) {
    writer.clear();
    writer.write_bits(0, offset).unwrap();
    writer.copy_bits(source, 8 * source.len() as u64).unwrap();
}

fn copy_in_c<O: Order>(source: &[u8], offset: c_int, out: Option<&mut Vec<u8>>) -> usize {
    assert!((0..=32).contains(&offset));
    let (len, rounds) = (long(source.len()), long(ROUNDS));
    run_c(out, |out| {
        // SAFETY: `source` has `len` bytes. `out` is null or has the length that C returned for the
        // same input.
        unsafe { bench_copy(O::MSB, source.as_ptr(), len, offset, rounds, out) }
    })
}

fn packing_in_order<O: Order>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let (words, bits) = words();
    let c_bits: Vec<_> = bits.iter().map(|&bits| bits as c_int).collect();
    let mut writer = BitWriter::<O>::new();
    pack(&mut writer, &words, &bits);
    let mut theirs = Vec::new();
    let len = pack_in_c::<O>(&words, &c_bits, Some(&mut theirs));
    assert!(writer.as_bytes() == theirs);
    time(
        group,
        &format!("words/{}", O::LABEL),
        ROUNDS * len,
        || {
            let mut writer = BitWriter::<O>::new();
            for _ in 0..ROUNDS {
                pack(&mut writer, black_box(&words), black_box(&bits));
            }
            writer
        },
        || pack_in_c::<O>(black_box(&words), black_box(&c_bits), None),
    );

    let source = random_bytes(COPY_LEN);
    for (label, offset) in [("copy_aligned", 0), ("copy_shifted", 3)] {
        copy(&mut writer, &source, offset);
        let mut theirs = Vec::new();
        copy_in_c::<O>(&source, offset as c_int, Some(&mut theirs));
        assert!(writer.as_bytes() == theirs);
        time(
            group,
            &format!("{label}/{}", O::LABEL),
            ROUNDS * COPY_LEN,
            || {
                let mut writer = BitWriter::<O>::new();
                for _ in 0..ROUNDS {
                    copy(&mut writer, black_box(&source), offset);
                }
                writer
            },
            || copy_in_c::<O>(black_box(&source), offset as c_int, None),
        );
    }
}

fn packing(c: &mut Criterion) {
    let mut group = c.benchmark_group("packing");
    packing_in_order::<Lsb>(&mut group);
    packing_in_order::<Msb>(&mut group);
}

/// Passes each word to `out`.
fn unpack<O: Order>(packed: &[u8], bits: &[u32], mut out: impl FnMut(u32)) {
    let mut reader = BitReader::<O>::new(packed);
    for &bits in bits {
        out(reader.read_bits(bits).unwrap());
    }
}

/// Returns the sum of the words, and writes them to `out` if there is one.
fn unpack_in_c<O: Order>(packed: &[u8], bits: &[c_int], out: Option<&mut [u32]>) -> u32 {
    let out = out.map_or(ptr::null_mut(), |out| {
        assert!(out.len() >= bits.len());
        out.as_mut_ptr()
    });
    let (len, count, rounds) = (long(packed.len()), long(bits.len()), long(ROUNDS));
    // SAFETY: `packed` has `len` bytes, behind which C does not read. `bits` has `count` elements,
    // and `out` is null or has as many.
    unsafe {
        bench_unpack(
            O::MSB,
            packed.as_ptr(),
            len,
            bits.as_ptr(),
            count,
            rounds,
            out,
        )
    }
}

fn unpacking_in_order<O: Order>(group: &mut BenchmarkGroup<'_, WallTime>) {
    let (words, bits) = words();
    let c_bits: Vec<_> = bits.iter().map(|&bits| bits as c_int).collect();
    let mut writer = BitWriter::<O>::new();
    pack(&mut writer, &words, &bits);
    let packed = writer.as_bytes();
    let mut ours = Vec::new();
    unpack::<O>(packed, &bits, |word| ours.push(word));
    let mut theirs = vec![0; WORDS];
    unpack_in_c::<O>(packed, &c_bits, Some(&mut theirs));
    assert!(ours == theirs);
    time(
        group,
        O::LABEL,
        ROUNDS * packed.len(),
        || {
            let mut sum = 0_u32;
            for _ in 0..ROUNDS {
                unpack::<O>(black_box(packed), black_box(&bits), |word| {
                    sum = sum.wrapping_add(word);
                });
            }
            sum
        },
        || unpack_in_c::<O>(black_box(packed), black_box(&c_bits), None),
    );
}

fn unpacking(c: &mut Criterion) {
    let mut group = c.benchmark_group("unpacking");
    unpacking_in_order::<Lsb>(&mut group);
    unpacking_in_order::<Msb>(&mut group);
}

criterion_group!(benches, reading, writing, packing, unpacking);
criterion_main!(benches);
