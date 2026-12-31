//! The self tests of libogg for packing bits.

use moggy::{BitOrder, BitReader, BitWriteError, BitWriter, Lsb, Msb};

const SMALL: [u32; 43] = [
    18, 12, 103_948, 4325, 543, 76, 432, 52, 3, 65, 4, 56, 32, 42, 34, 21, 1, 23, 32, 546, 456, 7,
    567, 56, 8, 8, 55, 3, 52, 342, 341, 4, 265, 7, 67, 86, 2199, 21, 7, 1, 5, 1, 4,
];
const LARGE: [u32; 21] = [
    216_531_625,
    1_237_861_823,
    56_732_452,
    131,
    3_212_421,
    12_325_343,
    34_547_562,
    12_313_212,
    1_233_432,
    534,
    5,
    346_435_231,
    14_436_467,
    7_869_299,
    76_326_614,
    167_548_585,
    85_525_151,
    0,
    12_321,
    1,
    349_528_352,
];
const SINGLE_BITS: [u32; 56] = [
    1, 0, 14, 0, 1, 0, 12, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1,
    1, 1, 0, 0, 1, 0, 1, 30, 1, 1, 1, 0, 0, 1, 0, 0, 0, 12, 0, 11, 0, 1, 0, 0, 1,
];
const FULL_WORDS: [u32; 21] = [
    2_136_531_625,
    2_137_861_823,
    56_732_452,
    131,
    3_212_421,
    12_325_343,
    34_547_562,
    12_313_212,
    1_233_432,
    534,
    5,
    2_146_435_231,
    14_436_467,
    7_869_299,
    76_326_614,
    167_548_585,
    85_525_151,
    0,
    12_321,
    1,
    2_146_528_352,
];

/// The words with their number of bits, or `None` for as many as each one needs.
const WORDS: [(&[u32], Option<u32>); 6] = [
    (&SMALL, None),
    (&SINGLE_BITS, None),
    (&LARGE, None),
    (&SMALL, Some(7)),
    (&LARGE, Some(17)),
    (&SINGLE_BITS, Some(1)),
];
const LSB: [&[u8]; 6] = [
    &[
        146, 25, 44, 151, 195, 15, 153, 176, 233, 131, 196, 65, 85, 172, 47, 40, 34, 242, 223, 136,
        35, 222, 211, 86, 171, 50, 225, 135, 214, 75, 172, 223, 4,
    ],
    &[61, 255, 255, 251, 231, 29],
    &[
        169, 2, 232, 252, 91, 132, 156, 36, 89, 13, 123, 176, 144, 32, 254, 142, 224, 85, 59, 121,
        144, 79, 124, 23, 67, 90, 90, 216, 79, 23, 83, 58, 135, 196, 61, 55, 129, 183, 54, 101,
        100, 170, 37, 127, 126, 10, 100, 52, 4, 14, 18, 86, 77, 1,
    ],
    &[
        18, 6, 163, 252, 97, 194, 104, 131, 32, 1, 7, 82, 137, 42, 129, 11, 72, 132, 60, 220, 112,
        8, 196, 109, 64, 179, 86, 9, 137, 195, 208, 122, 169, 28, 2, 133, 0, 1,
    ],
    &[
        169, 2, 126, 139, 144, 172, 30, 4, 80, 72, 240, 59, 130, 218, 73, 62, 241, 24, 210, 44, 4,
        20, 0, 248, 116, 49, 135, 100, 110, 130, 181, 169, 84, 75, 159, 2, 1, 0, 132, 192, 8, 0, 0,
        18, 22,
    ],
    &[17, 177, 170, 242, 169, 19, 148],
];
const MSB: [&[u8]; 6] = [
    &[
        150, 101, 131, 33, 203, 15, 204, 216, 105, 193, 156, 65, 84, 85, 222, 8, 139, 145, 227,
        126, 34, 55, 244, 171, 85, 100, 39, 195, 173, 18, 245, 251, 128,
    ],
    &[247, 63, 255, 253, 249, 120],
    &[
        206, 128, 42, 153, 57, 8, 183, 251, 13, 89, 36, 30, 32, 144, 183, 130, 59, 240, 121, 59,
        85, 223, 19, 228, 180, 134, 33, 107, 74, 98, 233, 253, 196, 135, 63, 2, 110, 114, 50, 155,
        90, 127, 37, 170, 104, 200, 20, 254, 4, 58, 106, 176, 144, 0,
    ],
    &[
        36, 48, 102, 83, 243, 24, 52, 7, 4, 35, 132, 10, 145, 21, 2, 93, 2, 41, 1, 219, 184, 16,
        33, 184, 54, 149, 170, 132, 18, 30, 29, 98, 229, 67, 129, 10, 4, 32,
    ],
    &[
        1, 84, 145, 111, 245, 100, 128, 8, 56, 36, 40, 71, 126, 78, 213, 226, 124, 105, 12, 0, 133,
        128, 0, 162, 233, 242, 67, 152, 77, 205, 77, 172, 150, 169, 129, 79, 128, 0, 6, 4, 32, 0,
        27, 9, 0,
    ],
    &[136, 141, 85, 79, 149, 200, 41],
];

// Upstream C: libogg/src/bitwise.c:cliptest, libogg/src/bitwise.c:cliptestB
fn packs_words<O: BitOrder>(expected: [&[u8]; 6]) {
    let mut writer = BitWriter::<O>::new();
    for ((words, bits), expected) in WORDS.into_iter().zip(expected) {
        let bits = |word: u32| bits.unwrap_or_else(|| u32::BITS - word.leading_zeros());
        writer.clear();
        for &word in words {
            writer.write_bits(word, bits(word)).unwrap();
        }
        assert_eq!(writer.as_bytes(), expected);
        assert_eq!(writer.byte_len(), expected.len());

        let mut reader = BitReader::<O>::new(expected);
        for &word in words {
            let clipped = Some(word & u32::MAX.checked_shr(32 - bits(word)).unwrap_or(0));
            assert_eq!(reader.peek_bits(bits(word)), clipped);
            assert_eq!(reader.read_bits(bits(word)), clipped);
        }
        assert_eq!(reader.consumed_bytes(), expected.len());
        assert_eq!(reader.consumed_bits(), writer.bit_len());
    }

    writer.clear();
    for word in FULL_WORDS {
        writer.write_bits(word, 32).unwrap();
    }
    let mut reader = BitReader::<O>::new(writer.as_bytes());
    for word in FULL_WORDS {
        assert_eq!(reader.peek_bits(32), Some(word));
        reader.skip_bits(32);
    }
    assert_eq!(reader.consumed_bytes(), writer.byte_len());
}

#[test]
fn packing_lsb() {
    packs_words::<Lsb>(LSB);
}

#[test]
fn packing_msb() {
    packs_words::<Msb>(MSB);
}

fn reads_past_the_end<O: BitOrder>() {
    let mut reader = BitReader::<O>::new(&[0; 8]);
    for _ in 0..64 {
        assert_eq!(reader.read_bits(1), Some(0));
    }
    assert_eq!(reader.peek_bits(1), None);
    assert_eq!(reader.peek_bits(0), Some(0));
    assert_eq!(reader.read_bits(1), None);
    assert_eq!(reader.read_bits(0), None);
    assert_eq!((reader.consumed_bytes(), reader.consumed_bits()), (9, 65));

    let mut reader = BitReader::<O>::new(&[0; 8]);
    assert_eq!(reader.read_bits(30), Some(0));
    assert_eq!(reader.read_bits(16), Some(0));
    assert_eq!(reader.peek_bits(18), Some(0));
    assert_eq!(reader.peek_bits(19), None);
    assert_eq!(reader.peek_bits(32), None);
    assert_eq!(reader.peek_bits(33), None);
    let mut skipped = reader;
    skipped.skip_bits(18);
    assert_eq!(skipped.consumed_bits(), 64);
    skipped.skip_bits(1);
    assert_eq!((skipped.consumed_bits(), skipped.read_bits(0)), (65, None));
    reader.skip_bits(u64::MAX);
    assert_eq!((reader.consumed_bits(), reader.read_bits(0)), (65, None));
}

#[test]
fn reading_past_the_end() {
    reads_past_the_end::<Lsb>();
    reads_past_the_end::<Msb>();
}

fn reads_more_than_a_word<O: BitOrder>() {
    let mut reader = BitReader::<O>::new(&[0; 8]);
    assert_eq!(reader.peek_bits(33), None);
    assert_eq!(reader.peek_bits(32), Some(0));
    assert_eq!(reader.read_bits(33), None);
    assert_eq!(reader.read_bits(0), None);
}

#[test]
fn reading_more_than_a_word() {
    reads_more_than_a_word::<Lsb>();
    reads_more_than_a_word::<Msb>();
}

/// Returns the next `len` bits in words of 8 bits.
fn read_all<O: BitOrder>(reader: &mut BitReader<'_, O>, len: u32) -> Vec<Option<u32>> {
    let words = (0..len).step_by(8);
    words.map(|i| reader.read_bits((len - i).min(8))).collect()
}

// Upstream C: libogg/src/bitwise.c:copytest, libogg/src/bitwise.c:copytestB
fn copies_bits<O: BitOrder>(prefill: u32, copy: u32) {
    let source: Vec<u8> = (0..(prefill + copy).div_ceil(8))
        .map(|i| i as u8 ^ 0x5a)
        .collect();
    let mut writer = BitWriter::<O>::new();
    let mut expected = Vec::new();
    let mut len = 0;
    for bits in [prefill, copy] {
        writer.copy_bits(&source, bits.into()).unwrap();
        len += bits;
        assert_eq!(writer.bit_len(), len.into());
        assert_eq!(writer.byte_len(), len.div_ceil(8) as usize);

        expected.push((bits, read_all(&mut BitReader::<O>::new(&source), bits)));
        let mut reader = BitReader::<O>::new(writer.as_bytes());
        for (bits, words) in &expected {
            assert_eq!(
                &read_all(&mut reader, *bits),
                words,
                "{prefill} and {copy} bits"
            );
        }
        assert_eq!(reader.read_bits(len.next_multiple_of(8) - len), Some(0));
    }
}

#[test]
fn copying() {
    const BUFFER_BITS: u32 = 256 * 8;
    for copy in (0..71).chain(BUFFER_BITS - 71..BUFFER_BITS + 71) {
        for prefill in 0..40 {
            copies_bits::<Lsb>(prefill, copy);
            copies_bits::<Msb>(prefill, copy);
        }
    }
}

#[test]
fn a_word_across_the_end_of_the_buffer() {
    for prefill in 250 * 8..258 * 8 {
        let mut writer = BitWriter::<Lsb>::new();
        writer.copy_bits(&[0; 258], prefill).unwrap();
        writer.write_bits(u32::MAX, 32).unwrap();
        let mut reader = BitReader::<Lsb>::new(writer.as_bytes());
        reader.skip_bits(prefill);
        assert_eq!(reader.read_bits(32), Some(u32::MAX), "{prefill}");
    }
}

#[test]
fn truncating() {
    let mut writer = BitWriter::<Msb>::new();
    writer.copy_bits(&[0xff; 4], 32).unwrap();
    writer.set_bit_len(11).unwrap();
    assert_eq!(writer.as_bytes(), [0xff, 0xe0]);
    writer.set_bit_len(24).unwrap();
    assert_eq!(writer.as_bytes(), [0xff, 0xe0, 0xff]);
    writer.set_bit_len(48).unwrap();
    assert_eq!(writer.as_bytes(), [0xff, 0xe0, 0xff, 0, 0, 0]);
}

#[test]
fn readers_and_writers_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<(BitWriter<Lsb>, BitWriter<Msb>, BitWriteError)>();
    assert_send_sync::<(BitReader<'_, Lsb>, BitReader<'_, Msb>)>();
}

#[test]
fn an_error_stays() {
    type Call = fn(&mut BitWriter<Lsb>) -> Result<(), BitWriteError>;
    let calls: [Call; 6] = [
        |writer| writer.write_bits(0, 33),
        |writer| writer.copy_bits(&[1, 2], 17),
        |writer| writer.copy_bits(&[1, 2], 24),
        |writer| writer.copy_bits(&[1, 2], u64::MAX),
        |writer| writer.set_bit_len(1 << 20),
        |writer| writer.set_bit_len(u64::MAX),
    ];
    let error = Err(BitWriteError::TooManyBits);
    for call in calls {
        let mut writer = BitWriter::new();
        writer.write_bits(3, 2).unwrap();
        assert_eq!(call(&mut writer), error);
        writer.clear();
        assert_eq!(writer.write_bits(0, 0), error);
        assert_eq!(writer.align(), error);
        assert_eq!(writer.copy_bits(&[], 0), error);
        assert_eq!(writer.set_bit_len(0), error);
        assert_eq!((writer.bit_len(), writer.as_bytes()), (0, &[][..]));
    }
}
