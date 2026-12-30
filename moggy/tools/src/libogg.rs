//! Safe wrappers for the vendored libogg.

use std::{
    ffi::{c_char, c_int, c_long, c_uchar, c_void},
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
}

/// C casts the length of a packet to an `int`.
const MAX_PACKET_LEN: usize = c_int::MAX as usize;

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
        if buffer.is_null() {
            return -1;
        }
        // SAFETY: C returned at least `len` writable bytes of its own memory, so they do not overlap
        // with `bytes`, which has `len` bytes.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast(), bytes.len()) };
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
