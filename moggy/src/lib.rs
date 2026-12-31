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
