//! Safe wrappers for the vendored libogg.

use std::{
    ffi::{c_char, c_int, c_long, c_uchar, c_ulong, c_void},
    marker::PhantomData,
    mem, ptr, slice,
};

#[repr(C)]
struct RawPage {
    header: *mut c_uchar,
    header_len: c_long,
    body: *mut c_uchar,
    body_len: c_long,
}

#[repr(C)]
#[derive(Debug)]
struct RawStream {
    body_data: *mut c_uchar,
    body_storage: c_long,
    body_fill: c_long,
    body_returned: c_long,
    lacing_vals: *mut c_int,
    granule_vals: *mut i64,
    lacing_storage: c_long,
    lacing_fill: c_long,
    lacing_packet: c_long,
    lacing_returned: c_long,
    header: [c_uchar; 282],
    header_fill: c_int,
    e_o_s: c_int,
    b_o_s: c_int,
    serialno: c_long,
    pageno: c_long,
    packetno: i64,
    granulepos: i64,
}

#[repr(C)]
struct RawIovec {
    base: *mut c_void,
    len: usize,
}

#[repr(C)]
struct RawPacket {
    packet: *mut c_uchar,
    bytes: c_long,
    b_o_s: c_long,
    e_o_s: c_long,
    granulepos: i64,
    packetno: i64,
}

#[repr(C)]
#[derive(Debug)]
struct RawSync {
    data: *mut c_uchar,
    storage: c_int,
    fill: c_int,
    returned: c_int,
    unsynced: c_int,
    headerbytes: c_int,
    bodybytes: c_int,
}

#[repr(C)]
#[derive(Debug)]
struct RawBits {
    endbyte: c_long,
    endbit: c_int,
    buffer: *mut c_uchar,
    ptr: *mut c_uchar,
    storage: c_long,
}

unsafe extern "C" {
    fn ogg_sync_init(oy: *mut RawSync) -> c_int;
    fn ogg_sync_clear(oy: *mut RawSync) -> c_int;
    fn ogg_sync_reset(oy: *mut RawSync) -> c_int;
    fn ogg_sync_buffer(oy: *mut RawSync, size: c_long) -> *mut c_char;
    fn ogg_sync_wrote(oy: *mut RawSync, bytes: c_long) -> c_int;
    fn ogg_sync_pageseek(oy: *mut RawSync, og: *mut RawPage) -> c_long;
    fn ogg_sync_pageout(oy: *mut RawSync, og: *mut RawPage) -> c_int;

    fn ogg_stream_init(os: *mut RawStream, serialno: c_int) -> c_int;
    fn ogg_stream_clear(os: *mut RawStream) -> c_int;
    fn ogg_stream_reset(os: *mut RawStream) -> c_int;
    fn ogg_stream_reset_serialno(os: *mut RawStream, serialno: c_int) -> c_int;
    fn ogg_stream_eos(os: *mut RawStream) -> c_int;
    fn ogg_stream_pagein(os: *mut RawStream, og: *mut RawPage) -> c_int;
    fn ogg_stream_packetout(os: *mut RawStream, op: *mut RawPacket) -> c_int;
    fn ogg_stream_packetpeek(os: *mut RawStream, op: *mut RawPacket) -> c_int;
    fn ogg_stream_packetin(os: *mut RawStream, op: *mut RawPacket) -> c_int;
    fn ogg_stream_iovecin(
        os: *mut RawStream,
        iov: *mut RawIovec,
        count: c_int,
        e_o_s: c_long,
        granulepos: i64,
    ) -> c_int;
    fn ogg_stream_pageout(os: *mut RawStream, og: *mut RawPage) -> c_int;
    fn ogg_stream_pageout_fill(os: *mut RawStream, og: *mut RawPage, nfill: c_int) -> c_int;
    fn ogg_stream_flush(os: *mut RawStream, og: *mut RawPage) -> c_int;
    fn ogg_stream_flush_fill(os: *mut RawStream, og: *mut RawPage, nfill: c_int) -> c_int;

    fn ogg_page_checksum_set(og: *mut RawPage);
    fn ogg_page_version(og: *const RawPage) -> c_int;
    fn ogg_page_continued(og: *const RawPage) -> c_int;
    fn ogg_page_bos(og: *const RawPage) -> c_int;
    fn ogg_page_eos(og: *const RawPage) -> c_int;
    fn ogg_page_granulepos(og: *const RawPage) -> i64;
    fn ogg_page_serialno(og: *const RawPage) -> c_int;
    fn ogg_page_pageno(og: *const RawPage) -> c_long;
    fn ogg_page_packets(og: *const RawPage) -> c_int;

    fn oggpack_writeinit(b: *mut RawBits);
    fn oggpack_writecheck(b: *mut RawBits) -> c_int;
    fn oggpack_writetrunc(b: *mut RawBits, bits: c_long);
    fn oggpack_writealign(b: *mut RawBits);
    fn oggpack_writecopy(b: *mut RawBits, source: *mut c_void, bits: c_long);
    fn oggpack_reset(b: *mut RawBits);
    fn oggpack_writeclear(b: *mut RawBits);
    fn oggpack_readinit(b: *mut RawBits, buf: *mut c_uchar, bytes: c_int);
    fn oggpack_write(b: *mut RawBits, value: c_ulong, bits: c_int);
    fn oggpack_look(b: *mut RawBits, bits: c_int) -> c_long;
    fn oggpack_look1(b: *mut RawBits) -> c_long;
    fn oggpack_adv(b: *mut RawBits, bits: c_int);
    fn oggpack_adv1(b: *mut RawBits);
    fn oggpack_read(b: *mut RawBits, bits: c_int) -> c_long;
    fn oggpack_read1(b: *mut RawBits) -> c_long;
    fn oggpack_bytes(b: *mut RawBits) -> c_long;
    fn oggpack_bits(b: *mut RawBits) -> c_long;
    fn oggpack_get_buffer(b: *mut RawBits) -> *mut c_uchar;

    fn oggpackB_writeinit(b: *mut RawBits);
    fn oggpackB_writecheck(b: *mut RawBits) -> c_int;
    fn oggpackB_writetrunc(b: *mut RawBits, bits: c_long);
    fn oggpackB_writealign(b: *mut RawBits);
    fn oggpackB_writecopy(b: *mut RawBits, source: *mut c_void, bits: c_long);
    fn oggpackB_reset(b: *mut RawBits);
    fn oggpackB_writeclear(b: *mut RawBits);
    fn oggpackB_readinit(b: *mut RawBits, buf: *mut c_uchar, bytes: c_int);
    fn oggpackB_write(b: *mut RawBits, value: c_ulong, bits: c_int);
    fn oggpackB_look(b: *mut RawBits, bits: c_int) -> c_long;
    fn oggpackB_look1(b: *mut RawBits) -> c_long;
    fn oggpackB_adv(b: *mut RawBits, bits: c_int);
    fn oggpackB_adv1(b: *mut RawBits);
    fn oggpackB_read(b: *mut RawBits, bits: c_int) -> c_long;
    fn oggpackB_read1(b: *mut RawBits) -> c_long;
    fn oggpackB_bytes(b: *mut RawBits) -> c_long;
    fn oggpackB_bits(b: *mut RawBits) -> c_long;
    fn oggpackB_get_buffer(b: *mut RawBits) -> *mut c_uchar;
}

/// C casts the length of a packet to an `int`.
const MAX_PACKET_LEN: usize = c_int::MAX as usize;

/// `oggpack_adv` adds up to 14 to the number of bits, which is an `int`.
pub const MAX_SKIP: u32 = c_int::MAX as u32 - 14;

pub const LSB: BitFunctions = BitFunctions {
    writeinit: oggpack_writeinit,
    writecheck: oggpack_writecheck,
    writetrunc: oggpack_writetrunc,
    writealign: oggpack_writealign,
    writecopy: oggpack_writecopy,
    reset: oggpack_reset,
    writeclear: oggpack_writeclear,
    readinit: oggpack_readinit,
    write: oggpack_write,
    look: oggpack_look,
    look1: oggpack_look1,
    adv: oggpack_adv,
    adv1: oggpack_adv1,
    read: oggpack_read,
    read1: oggpack_read1,
    bytes: oggpack_bytes,
    bits: oggpack_bits,
    get_buffer: oggpack_get_buffer,
};

pub const MSB: BitFunctions = BitFunctions {
    writeinit: oggpackB_writeinit,
    writecheck: oggpackB_writecheck,
    writetrunc: oggpackB_writetrunc,
    writealign: oggpackB_writealign,
    writecopy: oggpackB_writecopy,
    reset: oggpackB_reset,
    writeclear: oggpackB_writeclear,
    readinit: oggpackB_readinit,
    write: oggpackB_write,
    look: oggpackB_look,
    look1: oggpackB_look1,
    adv: oggpackB_adv,
    adv1: oggpackB_adv1,
    read: oggpackB_read,
    read1: oggpackB_read1,
    bytes: oggpackB_bytes,
    bits: oggpackB_bits,
    get_buffer: oggpackB_get_buffer,
};

/// What the functions of libogg return for a page.
#[derive(Clone, derive_more::Debug, PartialEq, Eq)]
pub struct PageFacts {
    #[debug("{:?}", header.get(..27))]
    pub header: Vec<u8>,
    #[debug("{} bytes", body.len())]
    pub body: Vec<u8>,
    pub version: c_int,
    pub continued: c_int,
    pub bos: c_int,
    pub eos: c_int,
    pub granulepos: i64,
    pub serialno: c_int,
    pub pageno: u32,
    pub packets: c_int,
}

/// The fields of a packet.
#[derive(Clone, derive_more::Debug, PartialEq, Eq)]
pub struct PacketFacts {
    #[debug("{} bytes", data.len())]
    pub data: Vec<u8>,
    pub b_o_s: c_long,
    pub e_o_s: c_long,
    pub granulepos: i64,
    pub packetno: i64,
}

const NO_PAGE: RawPage = RawPage {
    header: ptr::null_mut(),
    header_len: 0,
    body: ptr::null_mut(),
    body_len: 0,
};

/// Copies `len` bytes.
///
/// # Safety
///
/// `ptr` has to point to `len` initialized bytes, unless `len` is 0.
unsafe fn copy(ptr: *const u8, len: c_long) -> Vec<u8> {
    let len = usize::try_from(len).unwrap();
    if len == 0 {
        return Vec::new();
    }
    // SAFETY: The caller guarantees that `ptr` points to `len` initialized bytes. The slice lives
    // only until they are copied, and nothing writes to them meanwhile.
    unsafe { slice::from_raw_parts(ptr, len) }.to_vec()
}

/// Copies a page.
///
/// # Safety
///
/// `page` has to be a page that libogg just returned.
unsafe fn page_facts(page: &RawPage) -> PageFacts {
    let og = ptr::from_ref(page);
    // SAFETY: The caller guarantees that libogg just returned the page. Its pointers then point to
    // as many initialized bytes as its lengths say, and the header is complete, so the functions
    // read only bytes of the header.
    unsafe {
        PageFacts {
            header: copy(page.header, page.header_len),
            body: copy(page.body, page.body_len),
            version: ogg_page_version(og),
            continued: ogg_page_continued(og),
            bos: ogg_page_bos(og),
            eos: ogg_page_eos(og),
            granulepos: ogg_page_granulepos(og),
            serialno: ogg_page_serialno(og),
            // A `long` of 32 bits is negative above 0x7fffffff.
            pageno: ogg_page_pageno(og) as u32,
            packets: ogg_page_packets(og),
        }
    }
}

/// Sets the checksum of a page with C.
pub fn checksum_set(header: &mut [u8], body: &[u8]) {
    assert!(header.len() >= 26);
    let mut page = RawPage {
        header: header.as_mut_ptr(),
        header_len: header.len().try_into().unwrap(),
        body: body.as_ptr().cast_mut(),
        body_len: body.len().try_into().unwrap(),
    };
    // SAFETY: The pointers come from slices of the given lengths. C writes only to bytes 22 to 25 of
    // the header, which exist as just checked and are mutable here, and it only reads the body.
    unsafe { ogg_page_checksum_set(&raw mut page) }
}

/// An `ogg_sync_state`.
#[derive(Debug)]
pub struct Sync(RawSync);

impl Default for Sync {
    fn default() -> Self {
        // SAFETY: All fields are integers and raw pointers, so zeros are a valid value.
        let mut raw = unsafe { mem::zeroed() };
        // SAFETY: `raw` is a writable `ogg_sync_state`, which the call initializes.
        unsafe { ogg_sync_init(&raw mut raw) };
        Self(raw)
    }
}

impl Sync {
    pub fn reset(&mut self) -> c_int {
        // SAFETY: `default` initialized the state.
        unsafe { ogg_sync_reset(&raw mut self.0) }
    }

    /// Calls `ogg_sync_buffer` and `ogg_sync_wrote`. Returns -1 if one of them fails.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> c_int {
        let len = bytes.len().try_into().unwrap();
        // SAFETY: `default` initialized the state.
        let buffer = unsafe { ogg_sync_buffer(&raw mut self.0, len) };
        // A new state has no memory, and C returns its null pointer for 0 bytes without an error.
        if buffer.is_null() && len > 0 {
            return -1;
        }
        if len > 0 {
            // SAFETY: C returned at least `len` writable bytes of its own memory, so they do not
            // overlap with `bytes`, which has `len` bytes.
            unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast(), bytes.len()) };
        }
        // SAFETY: `default` initialized the state, and the copy initialized the `len` bytes that C
        // now adds.
        unsafe { ogg_sync_wrote(&raw mut self.0, len) }
    }

    pub fn pageseek(&mut self) -> (c_long, Option<PageFacts>) {
        let mut page = NO_PAGE;
        // SAFETY: `default` initialized the state, and `page` is writable.
        let ret = unsafe { ogg_sync_pageseek(&raw mut self.0, &raw mut page) };
        // SAFETY: A positive value means that C just filled in the page.
        (ret, (ret > 0).then(|| unsafe { page_facts(&page) }))
    }

    /// Skips to the next possible capture with the search of `ogg_sync_pageseek`, and returns the
    /// number of skipped bytes.
    ///
    /// C searches only in 27 bytes or more, and only if they do not start with the capture pattern. So
    /// this adds zeros for the call, and overwrites the first byte, which is always skipped.
    pub fn skip_incomplete_page(&mut self) -> usize {
        const ZEROS: [u8; 27] = [0; 27];
        let len = self.0.fill - self.0.returned;
        if len == 0 {
            return 0;
        }
        assert_eq!(self.push_bytes(&ZEROS), 0);
        let first = usize::try_from(self.0.returned).unwrap();
        // SAFETY: C has at least one byte and the zeros behind `returned`, all in its memory at
        // `data`, and nothing else refers to them.
        unsafe { self.0.data.add(first).write(0) };
        self.0.headerbytes = 0;
        self.0.bodybytes = 0;
        let (skipped, _) = self.pageseek();
        self.0.fill -= ZEROS.len() as c_int;
        self.0.returned = self.0.returned.min(self.0.fill);
        (-skipped).min(len.into()).try_into().unwrap()
    }

    pub fn pageout(&mut self) -> (c_int, Option<PageFacts>) {
        let mut page = NO_PAGE;
        // SAFETY: `default` initialized the state, and `page` is writable.
        let ret = unsafe { ogg_sync_pageout(&raw mut self.0, &raw mut page) };
        // SAFETY: A positive value means that C just filled in the page.
        (ret, (ret > 0).then(|| unsafe { page_facts(&page) }))
    }
}

impl Drop for Sync {
    fn drop(&mut self) {
        // SAFETY: `default` initialized the state, and nothing uses it after the drop.
        unsafe { ogg_sync_clear(&raw mut self.0) };
    }
}

/// An `ogg_stream_state` that decodes.
#[derive(Debug)]
pub struct Stream(RawStream);

impl Stream {
    #[must_use]
    pub fn new(serialno: u32) -> Self {
        // SAFETY: All fields are integers and raw pointers, so zeros are a valid value.
        let mut raw = unsafe { mem::zeroed() };
        // SAFETY: `raw` is a writable `ogg_stream_state`, which the call initializes.
        let ret = unsafe { ogg_stream_init(&raw mut raw, serialno.cast_signed()) };
        assert_eq!(ret, 0, "ogg_stream_init");
        Self(raw)
    }

    pub fn reset(&mut self) -> c_int {
        // SAFETY: `new` initialized the state.
        unsafe { ogg_stream_reset(&raw mut self.0) }
    }

    pub fn reset_serialno(&mut self, serialno: u32) -> c_int {
        // SAFETY: `new` initialized the state.
        unsafe { ogg_stream_reset_serialno(&raw mut self.0, serialno.cast_signed()) }
    }

    pub fn eos(&mut self) -> c_int {
        // SAFETY: `new` initialized the state.
        unsafe { ogg_stream_eos(&raw mut self.0) }
    }

    pub fn set_pageno(&mut self, pageno: usize) {
        self.0.pageno = pageno.try_into().unwrap();
    }

    #[must_use]
    pub fn buffered_len(&self) -> c_long {
        self.0.body_fill - self.0.body_returned
    }

    /// Adds a page. The lengths must be those of its segment table.
    pub fn pagein(&mut self, header: &[u8], body: &[u8]) -> c_int {
        let table = &header[27..];
        assert_eq!(table.len(), usize::from(header[26]));
        assert_eq!(body.len(), table.iter().map(|&len| usize::from(len)).sum());
        let mut page = RawPage {
            header: header.as_ptr().cast_mut(),
            header_len: header.len().try_into().unwrap(),
            body: body.as_ptr().cast_mut(),
            body_len: body.len().try_into().unwrap(),
        };
        // SAFETY: `new` initialized the state. C only reads the page. It takes the number of bytes to
        // read from the segment table, and the slices have exactly those, as just checked.
        unsafe { ogg_stream_pagein(&raw mut self.0, &raw mut page) }
    }

    pub fn packetout(&mut self) -> (c_int, Option<PacketFacts>) {
        self.packet(ogg_stream_packetout)
    }

    pub fn packetpeek(&mut self) -> (c_int, Option<PacketFacts>) {
        self.packet(ogg_stream_packetpeek)
    }

    fn packet(
        &mut self,
        next: unsafe extern "C" fn(*mut RawStream, *mut RawPacket) -> c_int,
    ) -> (c_int, Option<PacketFacts>) {
        let mut packet = RawPacket {
            packet: ptr::null_mut(),
            bytes: 0,
            b_o_s: 0,
            e_o_s: 0,
            granulepos: 0,
            packetno: 0,
        };
        // SAFETY: `next` is one of the two functions above. `new` initialized the state, and `packet`
        // is writable.
        let ret = unsafe { next(&raw mut self.0, &raw mut packet) };
        let facts = (ret == 1).then(|| PacketFacts {
            // SAFETY: 1 means that C just filled in the packet with `bytes` bytes from its buffer,
            // which holds only bytes copied from pages.
            data: unsafe { copy(packet.packet, packet.bytes) },
            b_o_s: packet.b_o_s,
            e_o_s: packet.e_o_s,
            granulepos: packet.granulepos,
            packetno: packet.packetno,
        });
        (ret, facts)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: `new` initialized the state, and nothing uses it after the drop.
        unsafe { ogg_stream_clear(&raw mut self.0) };
    }
}

/// An `ogg_stream_state` that encodes. C writes outside of its memory if the same state also decodes.
#[derive(Debug)]
pub struct EncodeStream(Stream);

impl EncodeStream {
    #[must_use]
    pub fn new(serialno: u32) -> Self {
        Self(Stream::new(serialno))
    }

    pub fn reset(&mut self) -> c_int {
        self.0.reset()
    }

    pub fn reset_serialno(&mut self, serialno: u32) -> c_int {
        self.0.reset_serialno(serialno)
    }

    pub fn eos(&mut self) -> c_int {
        self.0.eos()
    }

    pub fn packetin(&mut self, data: &[u8], granulepos: i64, e_o_s: c_long) -> c_int {
        assert!(data.len() <= MAX_PACKET_LEN);
        let mut packet = RawPacket {
            packet: data.as_ptr().cast_mut(),
            bytes: data.len().try_into().unwrap(),
            b_o_s: 0,
            e_o_s,
            granulepos,
            packetno: 0,
        };
        // SAFETY: `new` initialized the state, and only functions that encode use it. C only reads the
        // packet, whose pointer and length come from a slice. The length fits into the `int` to which
        // C casts it, as just checked.
        unsafe { ogg_stream_packetin(&raw mut self.0.0, &raw mut packet) }
    }

    pub fn iovecin(&mut self, parts: &[&[u8]], granulepos: i64, e_o_s: c_long) -> c_int {
        assert!(parts.iter().map(|part| part.len()).sum::<usize>() <= MAX_PACKET_LEN);
        let iov = parts.iter().map(|part| RawIovec {
            base: part.as_ptr().cast_mut().cast(),
            len: part.len(),
        });
        let mut iov = iov.collect::<Vec<_>>();
        let count = iov.len().try_into().unwrap();
        // SAFETY: `new` initialized the state, and only functions that encode use it. `iov` has `count`
        // elements. C only reads the parts, whose pointers and lengths come from slices. Their sum
        // fits into the `int` to which C casts each length, as just checked.
        unsafe {
            ogg_stream_iovecin(
                &raw mut self.0.0,
                iov.as_mut_ptr(),
                count,
                e_o_s,
                granulepos,
            )
        }
    }

    pub fn pageout(&mut self) -> Option<PageFacts> {
        self.page(ogg_stream_pageout)
    }

    pub fn pageout_fill(&mut self, nfill: c_int) -> Option<PageFacts> {
        self.page_fill(ogg_stream_pageout_fill, nfill)
    }

    pub fn flush(&mut self) -> Option<PageFacts> {
        self.page(ogg_stream_flush)
    }

    pub fn flush_fill(&mut self, nfill: c_int) -> Option<PageFacts> {
        self.page_fill(ogg_stream_flush_fill, nfill)
    }

    fn page(
        &mut self,
        next: unsafe extern "C" fn(*mut RawStream, *mut RawPage) -> c_int,
    ) -> Option<PageFacts> {
        let mut page = NO_PAGE;
        // SAFETY: `next` is `ogg_stream_pageout` or `ogg_stream_flush`. `new` initialized the state,
        // only functions that encode use it, and `page` is writable.
        let ret = unsafe { next(&raw mut self.0.0, &raw mut page) };
        // SAFETY: Another value than 0 means that C just filled in the page.
        (ret != 0).then(|| unsafe { page_facts(&page) })
    }

    fn page_fill(
        &mut self,
        next: unsafe extern "C" fn(*mut RawStream, *mut RawPage, c_int) -> c_int,
        nfill: c_int,
    ) -> Option<PageFacts> {
        let mut page = NO_PAGE;
        // SAFETY: `next` is `ogg_stream_pageout_fill` or `ogg_stream_flush_fill`. `new` initialized the
        // state, only functions that encode use it, and `page` is writable.
        let ret = unsafe { next(&raw mut self.0.0, &raw mut page, nfill) };
        // SAFETY: Another value than 0 means that C just filled in the page.
        (ret != 0).then(|| unsafe { page_facts(&page) })
    }
}

/// The functions of libogg for one order of the bits.
#[derive(Clone, Copy, Debug)]
pub struct BitFunctions {
    writeinit: unsafe extern "C" fn(*mut RawBits),
    writecheck: unsafe extern "C" fn(*mut RawBits) -> c_int,
    writetrunc: unsafe extern "C" fn(*mut RawBits, c_long),
    writealign: unsafe extern "C" fn(*mut RawBits),
    writecopy: unsafe extern "C" fn(*mut RawBits, *mut c_void, c_long),
    reset: unsafe extern "C" fn(*mut RawBits),
    writeclear: unsafe extern "C" fn(*mut RawBits),
    readinit: unsafe extern "C" fn(*mut RawBits, *mut c_uchar, c_int),
    write: unsafe extern "C" fn(*mut RawBits, c_ulong, c_int),
    look: unsafe extern "C" fn(*mut RawBits, c_int) -> c_long,
    look1: unsafe extern "C" fn(*mut RawBits) -> c_long,
    adv: unsafe extern "C" fn(*mut RawBits, c_int),
    adv1: unsafe extern "C" fn(*mut RawBits),
    read: unsafe extern "C" fn(*mut RawBits, c_int) -> c_long,
    read1: unsafe extern "C" fn(*mut RawBits) -> c_long,
    bytes: unsafe extern "C" fn(*mut RawBits) -> c_long,
    bits: unsafe extern "C" fn(*mut RawBits) -> c_long,
    get_buffer: unsafe extern "C" fn(*mut RawBits) -> *mut c_uchar,
}

/// An `oggpack_buffer` for writing.
#[derive(Debug)]
pub struct BitWriter {
    raw: RawBits,
    c: BitFunctions,
    /// The index of the last byte that C has written so far. The bytes behind it are uninitialized.
    last_written: usize,
}

impl BitWriter {
    #[must_use]
    pub fn new(c: BitFunctions) -> Self {
        // SAFETY: All fields are integers and raw pointers, so zeros are a valid value.
        let mut raw = unsafe { mem::zeroed() };
        // SAFETY: `raw` is a writable `oggpack_buffer`, which the call initializes.
        unsafe { (c.writeinit)(&raw mut raw) };
        Self {
            raw,
            c,
            last_written: 0,
        }
    }

    pub fn check(&mut self) -> c_int {
        // SAFETY: `new` initialized the state for writing.
        unsafe { (self.c.writecheck)(&raw mut self.raw) }
    }

    pub fn write(&mut self, value: u32, bits: c_int) {
        // SAFETY: `new` initialized the state for writing. C checks the number of bits, and grows its
        // buffer before it writes.
        unsafe { (self.c.write)(&raw mut self.raw, value.into(), bits) }
        self.count_written();
    }

    pub fn writealign(&mut self) {
        // SAFETY: `new` initialized the state for writing. C grows its buffer before it writes.
        unsafe { (self.c.writealign)(&raw mut self.raw) }
        self.count_written();
    }

    /// Copies all bits of `source` except the last `spare_bits`.
    pub fn writecopy(&mut self, source: &[u8], spare_bits: usize) {
        let bits = (source.len() * 8 - spare_bits).try_into().unwrap();
        let source = source.as_ptr().cast_mut().cast();
        // SAFETY: `new` initialized the state for writing. C only reads the source, which has at least
        // `bits` bits and does not overlap with the buffer of C. C grows its buffer before it writes.
        unsafe { (self.c.writecopy)(&raw mut self.raw, source, bits) }
        self.count_written();
    }

    /// Returns the number of bits to which C can cut without uninitialized bytes.
    #[must_use]
    pub const fn max_trunc(&self) -> usize {
        self.last_written * 8 + 7
    }

    pub fn writetrunc(&mut self, bits: usize) {
        assert!(bits <= self.max_trunc());
        let bits = bits.try_into().unwrap();
        // SAFETY: `new` initialized the state for writing. The last remaining byte is in the buffer and
        // initialized, as just checked.
        unsafe { (self.c.writetrunc)(&raw mut self.raw, bits) }
    }

    pub fn reset(&mut self) {
        // SAFETY: `new` initialized the state for writing.
        unsafe { (self.c.reset)(&raw mut self.raw) }
    }

    /// Returns the bytes and the number of bits.
    pub fn content(&mut self) -> (Vec<u8>, c_long) {
        let b = &raw mut self.raw;
        // SAFETY: `new` initialized the state for writing, and these functions only read it.
        let (buffer, bytes, bits) =
            unsafe { ((self.c.get_buffer)(b), (self.c.bytes)(b), (self.c.bits)(b)) };
        // SAFETY: C has written all bytes up to its end, or `writetrunc` has checked that. They are
        // still allocated, and without a buffer the number is 0.
        (unsafe { copy(buffer, bytes) }, bits)
    }

    /// Each call of C that writes also initializes the byte at the new end.
    fn count_written(&mut self) {
        let endbyte = self.raw.endbyte.try_into().unwrap();
        self.last_written = self.last_written.max(endbyte);
    }
}

impl Drop for BitWriter {
    fn drop(&mut self) {
        // SAFETY: `new` initialized the state for writing, and nothing uses it after the drop.
        unsafe { (self.c.writeclear)(&raw mut self.raw) }
    }
}

/// Returns `None` for -1. A `long` of 32 bits is -1 for the word 0xffffffff too.
fn word(ret: c_long) -> Option<u32> {
    (ret != -1).then_some(ret as u32)
}

/// An `oggpack_buffer` for reading.
#[derive(Debug)]
pub struct BitReader<'a> {
    raw: RawBits,
    c: BitFunctions,
    buffer: PhantomData<&'a [u8]>,
}

impl<'a> BitReader<'a> {
    #[must_use]
    pub fn new(c: BitFunctions, buffer: &'a [u8]) -> Self {
        let len = buffer.len().try_into().unwrap();
        // SAFETY: All fields are integers and raw pointers, so zeros are a valid value.
        let mut raw = unsafe { mem::zeroed() };
        // SAFETY: `raw` is a writable `oggpack_buffer`, which the call initializes. The functions for
        // reading never write to the buffer, and the lifetime keeps it alive.
        unsafe { (c.readinit)(&raw mut raw, buffer.as_ptr().cast_mut(), len) };
        Self {
            raw,
            c,
            buffer: PhantomData,
        }
    }

    pub fn look(&mut self, bits: c_int) -> Option<u32> {
        // SAFETY: `new` initialized the state for reading. C checks the number of bits and the end of
        // the buffer before it reads.
        word(unsafe { (self.c.look)(&raw mut self.raw, bits) })
    }

    pub fn look1(&mut self) -> Option<u32> {
        // SAFETY: `new` initialized the state for reading. C checks the end of the buffer before it
        // reads.
        word(unsafe { (self.c.look1)(&raw mut self.raw) })
    }

    pub fn adv(&mut self, bits: u32) {
        assert!(bits <= MAX_SKIP);
        let bits = bits.try_into().unwrap();
        // SAFETY: `new` initialized the state for reading. C stops at the end of the buffer, because its
        // sum of bits does not overflow, as just checked.
        unsafe { (self.c.adv)(&raw mut self.raw, bits) }
    }

    /// Advances by one bit. C does not check the end here, so a bit has to be left.
    pub fn adv1(&mut self) {
        assert!(self.raw.endbyte < self.raw.storage);
        // SAFETY: `new` initialized the state for reading. The location stays in the buffer or at its
        // end, as just checked.
        unsafe { (self.c.adv1)(&raw mut self.raw) }
    }

    pub fn read(&mut self, bits: c_int) -> Option<u32> {
        // SAFETY: `new` initialized the state for reading. C checks the number of bits and the end of
        // the buffer before it reads.
        word(unsafe { (self.c.read)(&raw mut self.raw, bits) })
    }

    pub fn read1(&mut self) -> Option<u32> {
        // SAFETY: `new` initialized the state for reading. C checks the end of the buffer before it
        // reads.
        word(unsafe { (self.c.read1)(&raw mut self.raw) })
    }

    /// Returns the number of bytes and of bits up to the current location.
    pub fn position(&mut self) -> (c_long, c_long) {
        let b = &raw mut self.raw;
        // SAFETY: `new` initialized the state for reading, and these functions only read it.
        unsafe { ((self.c.bytes)(b), (self.c.bits)(b)) }
    }
}
