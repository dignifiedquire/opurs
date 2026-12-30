//! Checksum of pages.

/// libogg has the first 8 tables. The others are for steps of 16 bytes.
static CRC_LOOKUP: [[u32; 256]; 16] = crc_init();

// Upstream C: libogg/src/framing.c:_ogg_crc_init
const fn crc_init() -> [[u32; 256]; 16] {
    // The same as the ethernet generator polynomial, although we use an unreflected alg and an
    // init/final of 0, not 0xffffffff.
    let polynomial = 0x04c1_1db7;
    let mut lookup = [[0; 256]; 16];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut j = 0;
        while j < 8 {
            crc = (crc << 1) ^ if crc >> 31 == 1 { polynomial } else { 0 };
            j += 1;
        }
        lookup[0][i] = crc;
        i += 1;
    }
    i = 0;
    while i < 256 {
        let mut j = 1;
        while j < 16 {
            let last = lookup[j - 1][i];
            lookup[j][i] = lookup[0][(last >> 24) as usize] ^ (last << 8);
            j += 1;
        }
        i += 1;
    }
    lookup
}

// Upstream C: libogg/src/framing.c:_os_update_crc
#[must_use]
pub(crate) fn update_crc(mut crc: u32, buffer: &[u8]) -> u32 {
    let table = |table: usize, byte: u8| CRC_LOOKUP[table][usize::from(byte)];
    let (chunks, rest) = buffer.as_chunks();
    for &[a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] in chunks {
        // The swap of bytes applies to the input, because each step waits for `crc`.
        crc ^= u32::from_be_bytes([a, b, c, d]);
        let behind = table(11, e)
            ^ table(10, f)
            ^ table(9, g)
            ^ table(8, h)
            ^ table(7, i)
            ^ table(6, j)
            ^ table(5, k)
            ^ table(4, l)
            ^ table(3, m)
            ^ table(2, n)
            ^ table(1, o)
            ^ table(0, p);
        crc = table(15, (crc >> 24) as u8)
            ^ table(14, (crc >> 16) as u8)
            ^ table(13, (crc >> 8) as u8)
            ^ table(12, crc as u8)
            ^ behind;
    }
    let (chunks, rest) = rest.as_chunks();
    for &[a, b, c, d, e, f, g, h] in chunks {
        crc ^= u32::from_be_bytes([a, b, c, d]);
        crc = table(7, (crc >> 24) as u8)
            ^ table(6, (crc >> 16) as u8)
            ^ table(5, (crc >> 8) as u8)
            ^ table(4, crc as u8)
            ^ table(3, e)
            ^ table(2, f)
            ^ table(1, g)
            ^ table(0, h);
    }
    for &byte in rest {
        crc = (crc << 8) ^ table(0, (crc >> 24) as u8 ^ byte);
    }
    crc
}
