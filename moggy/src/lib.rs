//! Reads and writes the pages and packets of the Ogg container, with the same
//! results as libogg.
//!
//! Decoding is based around the Ogg synchronization layer. [`PageSync`]
//! coordinates between incoming data and the decoder. We read data into the
//! synchronization layer, submit the pages to a [`StreamDecoder`], and output
//! raw packets to the codec. [`PageReader`] reads the pages of a file.
//!
//! When encoding, the encoding engine will output raw packets which must be
//! placed into an Ogg bitstream. Raw packets are inserted into a
//! [`StreamEncoder`], and a [`Page`] is output when enough packets have been
//! written to create a full page.
//!
//! [`BitWriter`] and [`BitReader`] are a basic bitpacking library that is useful
//! for manipulating data within a buffer.
//!
//! # Example
//!
//! ```
//! use moggy::{PageSync, StreamDecoder};
//!
//! // A page with a single packet of three bytes.
//! let file = b"OggS\x00\x06\x07\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\
//!     \x00\x00\x00\x00\x06\xe2\xdc\xf1\x01\x03abc";
//!
//! let mut sync = PageSync::new();
//! let mut stream = None;
//! for block in file.chunks(4096) {
//!     sync.push_bytes(block)?;
//!     while let Some(page) = sync.next_page()? {
//!         let stream = stream.get_or_insert_with(|| StreamDecoder::new(page.serial()));
//!         stream.push_page(&page)?;
//!         while let Some(packet) = stream.next_packet()? {
//!             assert_eq!(packet.data, b"abc");
//!             assert_eq!(packet.granule_position, Some(7));
//!         }
//!     }
//! }
//! assert!(stream.is_some_and(|stream| stream.has_last_packet()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Packets and pages
//!
//! A raw packet is logically divided into segments of 255 bytes and a last
//! segment of less than 255 bytes. A group of contiguous packet segments is
//! wrapped into a page, preceded by a page header. The header contains sizing
//! information and a checksum to determine the page size and data integrity.
//!
//! Packets may span across page boundaries or even multiple pages. This is
//! necessary as pages have a maximum possible size, but packet size is
//! unbounded.
//!
//! Each page has a granule position. It is the total number of samples encoded
//! after including all packets finished on this page. Packets begun on this page
//! but continuing on to the next page do not count. It is up to the specific
//! codec in use to define the meaning of the position. In video it would likely
//! be the frame number. The position must increase or remain equal from page to
//! page, be unset if no packets finish on the page, or be zero for a header page.
//!
//! # Files with several streams
//!
//! A logical bitstream is a stream of sequential pages with the same serial
//! number. A physical bitstream, for example a file, is constructed from one or
//! more logical bitstreams:
//!
//! - Multiplexing interleaves whole pages of several logical bitstreams in time
//!   order.
//! - Chaining concatenates physical bitstreams. They do not overlap. A new one
//!   may not begin until all streams in the preceding one have terminated.
//!
//! Each logical bitstream must have a unique serial number within the full
//! physical bitstream. A decoder recovers the logical bitstreams by taking the
//! pages in order and redirecting them into the appropriate [`StreamDecoder`].
//! Some chained files use a serial number again, so create a new decoder for each
//! first page:
//!
//! ```
//! use std::collections::BTreeMap;
//!
//! use moggy::{PageSync, StreamDecoder};
//! # use moggy::{EndOfStream, StreamEncoder};
//!
//! # let mut file = Vec::new();
//! # let mut encoders = [StreamEncoder::new(1), StreamEncoder::new(2)];
//! # for (data, end) in [("header", EndOfStream::No), ("data", EndOfStream::Yes)] {
//! #     for encoder in &mut encoders {
//! #         encoder.push_packet(data.as_bytes(), Some(0), end)?;
//! #         while let Some(page) = encoder.next_page() {
//! #             file.extend_from_slice(page.header());
//! #             file.extend_from_slice(page.body());
//! #         }
//! #     }
//! # }
//! # file.extend_from_within(..);
//! # let mut packets = Vec::new();
//! let mut sync = PageSync::new();
//! sync.push_bytes(&file)?;
//! let mut streams = BTreeMap::new();
//! while let Some(page) = sync.next_page()? {
//!     let serial = page.serial();
//!     if page.is_first() {
//!         streams.insert(serial, StreamDecoder::new(serial));
//!     }
//!     let Some(stream) = streams.get_mut(&serial) else {
//!         continue;
//!     };
//!     stream.push_page(&page)?;
//!     while let Some(packet) = stream.next_packet()? {
//!         println!("stream {serial}: {} bytes", packet.data.len());
//! #         packets.push((serial, packet.data.len()));
//!     }
//!     if page.is_last() {
//!         streams.remove(&serial);
//!     }
//! }
//! # assert_eq!(packets, [(1, 6), (2, 6), (1, 4), (2, 4)].repeat(2));
//! # assert!(streams.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! To multiplex streams, write their pages in this order:
//!
//! 1. The initial header of each stream, a single packet on a single page. All of
//!    them must appear with no intervening data. Their order is unspecified.
//!    [`StreamEncoder::next_page`] returns this page right after the first packet.
//! 2. All auxiliary headers for all streams. The last one of each stream finishes
//!    its page, so call [`StreamEncoder::flush_page`] after it until it returns
//!    `None`.
//! 3. The data pages for each stream, interleaved in order of the time specified
//!    by the granule position. Audio and video pages are stamped by end-time, and
//!    discontinuous pages such as captions by begin-time. The final page of each
//!    stream sets the 'end of stream' flag.
#![no_std]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![forbid(unsafe_code)]
#![deny(clippy::host_endian_bytes)]
#![warn(missing_docs)]

#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
mod readme {}

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod bits;
mod decoder;
mod encoder;
mod error;
#[cfg(feature = "std")]
mod io;
mod packet;
mod page;
mod segment;
mod sync;

pub use bits::{BitOrder, BitReader, BitWriter, Lsb, Msb};
pub use decoder::StreamDecoder;
pub use encoder::{EndOfStream, StreamEncoder};
pub use error::{BitWriteError, BufferFull, Hole, InvalidPage, OutOfMemory, PushPageError};
#[cfg(feature = "std")]
pub use io::{PageReader, ReadPageError};
pub use packet::Packet;
pub use page::Page;
pub use sync::{PageSeek, PageSync};
