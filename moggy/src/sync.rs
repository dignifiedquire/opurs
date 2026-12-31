//! Finds the pages in a stream of bytes.

use alloc::vec::Vec;

use crate::{
    BufferFull, Hole, Page,
    page::{FIXED_LEN, body_len},
};

const MAX_STORAGE: usize = i32::MAX as usize;

/// The result of [`PageSync::seek_page`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageSeek<'a> {
    /// The page was synced at the current location.
    Page(Page<'a>),
    /// The page isn't ready and we need more data. No bytes have been skipped.
    NeedMoreData,
    /// We skipped this number of bytes within the bitstream.
    Skipped(usize),
}

/// Tracks the synchronization of the current page.
///
/// It is used during decoding to track the status of data as it is read in,
/// synchronized, verified, and parsed into pages belonging to the various
/// logical bitstreams in the current physical bitstream.
// Upstream C: libogg/include/ogg/ogg.h:ogg_sync_state
#[derive(Clone, Default, derive_more::Debug)]
#[doc(alias = "ogg_sync_state")]
pub struct PageSync {
    /// The buffered bytes, and behind them initialized space for more.
    #[debug("{} bytes", data.len())]
    data: Vec<u8>,
    /// The number of valid bytes in `data`.
    fill: usize,
    /// The number of bytes at the head of `data` that have already been returned.
    returned: usize,
    /// Set if a skip was reported since the last page.
    is_unsynced: bool,
    header_len: usize,
    body_len: usize,
}

/// The place of a page in the buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Located {
    start: usize,
    header_len: usize,
    body_len: usize,
}

/// The result of a search, without a borrow of the buffer.
#[derive(Clone, Copy, Debug)]
enum Search {
    Page(Located),
    NeedMoreData,
    Skipped(usize),
}

impl PageSync {
    /// Creates an empty buffer.
    // Upstream C: libogg/src/framing.c:ogg_sync_init
    #[doc(alias = "ogg_sync_init")]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            data: Vec::new(),
            fill: 0,
            returned: 0,
            is_unsynced: false,
            header_len: 0,
            body_len: 0,
        }
    }

    /// Drops the buffered bytes and resets the internal counters to initial values.
    ///
    /// It is a good idea to call this before seeking within a bitstream.
    // Upstream C: libogg/src/framing.c:ogg_sync_reset
    #[doc(alias = "ogg_sync_reset")]
    pub fn reset(&mut self) {
        self.fill = 0;
        self.returned = 0;
        self.is_unsynced = false;
        self.header_len = 0;
        self.body_len = 0;
    }

    /// Adds new input behind the buffered bytes.
    ///
    /// Call [`next_page`](Self::next_page) or [`seek_page`](Self::seek_page) before,
    /// until they need more data. Otherwise the buffer keeps growing.
    ///
    /// # Errors
    ///
    /// Returns [`BufferFull`] if the buffer would exceed 2 GB or the memory runs
    /// out. The buffer is empty then.
    // Upstream C: libogg/src/framing.c:ogg_sync_buffer, libogg/src/framing.c:ogg_sync_wrote
    #[doc(alias = "ogg_sync_buffer")]
    #[doc(alias = "ogg_sync_wrote")]
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), BufferFull> {
        self.reserve(bytes.len())?.copy_from_slice(bytes);
        self.add_fill(bytes.len());
        Ok(())
    }

    /// Provides `size` initialized bytes behind the buffered ones.
    // Upstream C: libogg/src/framing.c:ogg_sync_buffer
    pub(crate) fn reserve(&mut self, size: usize) -> Result<&mut [u8], BufferFull> {
        // First, clear out any space that has been previously returned.
        if self.returned > 0 {
            self.data.copy_within(self.returned..self.fill, 0);
            self.fill -= self.returned;
            self.returned = 0;
        }
        if size > self.data.len() - self.fill {
            // An extra page to be nice.
            let storage = size
                .checked_add(self.fill + 4096)
                .filter(|&storage| storage <= MAX_STORAGE);
            let is_extended = storage.is_some_and(|storage| {
                let additional = storage - self.data.len();
                let is_reserved = self.data.try_reserve(additional).is_ok();
                if is_reserved {
                    self.data.resize(storage, 0);
                }
                is_reserved
            });
            if !is_extended {
                *self = Self::new();
                return Err(BufferFull);
            }
        }
        let space = self.data.get_mut(self.fill..self.fill + size);
        space.ok_or(BufferFull)
    }

    /// Adds bytes that were written to the space of [`reserve`](Self::reserve). There must not be
    /// more of them than that.
    // Upstream C: libogg/src/framing.c:ogg_sync_wrote
    pub(crate) const fn add_fill(&mut self, bytes: usize) {
        self.fill += bytes;
    }

    /// Synchronizes to the next page.
    ///
    /// This is useful when seeking within a bitstream. It returns information
    /// about how many bytes we skipped in order to do so.
    // Upstream C: libogg/src/framing.c:ogg_sync_pageseek
    #[doc(alias = "ogg_sync_pageseek")]
    #[must_use = "the page is removed from the buffer"]
    pub fn seek_page(&mut self) -> PageSeek<'_> {
        match self.search() {
            Search::Page(located) => self
                .page(located)
                .map_or(PageSeek::NeedMoreData, PageSeek::Page),
            Search::NeedMoreData => PageSeek::NeedMoreData,
            Search::Skipped(bytes) => PageSeek::Skipped(bytes),
        }
    }

    /// Synchronizes to the next page and returns it, or `None` if more data is needed.
    ///
    /// # Errors
    ///
    /// Returns [`Hole`] if the stream has not yet captured sync (bytes were
    /// skipped). The next call goes on with the search, and errors are suppressed
    /// after reporting the first until a page follows.
    // Upstream C: libogg/src/framing.c:ogg_sync_pageout
    #[doc(alias = "ogg_sync_pageout")]
    pub fn next_page(&mut self) -> Result<Option<Page<'_>>, Hole> {
        let located = self.locate_page()?;
        Ok(located.and_then(|located| self.page(located)))
    }

    /// Skips an incomplete page at the end of the input, and returns the number of skipped bytes.
    ///
    /// A damaged header can announce more data than the input has, and hide the
    /// pages behind it. When no more input follows and
    /// [`seek_page`](Self::seek_page) needs more data, call this and then
    /// `seek_page` again, until this returns 0.
    ///
    /// libogg does not have this function.
    #[must_use = "0 means that no bytes are left"]
    pub fn skip_incomplete_page(&mut self) -> usize {
        self.skip()
    }

    /// Finds the next page and advances past it. [`page`](Self::page) returns it, as long as no bytes
    /// were added.
    // Upstream C: libogg/src/framing.c:ogg_sync_pageout
    pub(crate) fn locate_page(&mut self) -> Result<Option<Located>, Hole> {
        // All we need to do is verify a page at the head of the stream buffer. If it doesn't
        // verify, we look for the next potential frame.
        loop {
            match self.search() {
                Search::Page(located) => return Ok(Some(located)),
                Search::NeedMoreData => return Ok(None),
                Search::Skipped(_) => self.report_skip()?,
            }
        }
    }

    /// Returns [`Hole`] for the first skip since the last page.
    pub(crate) fn report_skip(&mut self) -> Result<(), Hole> {
        if self.is_unsynced {
            return Ok(());
        }
        self.is_unsynced = true;
        Err(Hole)
    }

    #[must_use]
    pub(crate) fn page(&self, located: Located) -> Option<Page<'_>> {
        let data = self.data.get(located.start..)?;
        let (header, rest) = data.split_at_checked(located.header_len)?;
        Page::new(header, rest.get(..located.body_len)?).ok()
    }

    // Upstream C: libogg/src/framing.c:ogg_sync_pageseek
    fn search(&mut self) -> Search {
        let data = self.data.get(self.returned..self.fill).unwrap_or_default();
        if self.header_len == 0 {
            let Some((fixed, rest)) = data.split_first_chunk::<FIXED_LEN>() else {
                return Search::NeedMoreData;
            };
            // Verify capture pattern.
            if !fixed.starts_with(b"OggS") {
                return Search::Skipped(self.skip());
            }
            let Some(segments) = rest.get(..usize::from(fixed[26])) else {
                return Search::NeedMoreData;
            };
            self.body_len = body_len(segments);
            self.header_len = FIXED_LEN + segments.len();
        }
        let located = Located {
            start: self.returned,
            header_len: self.header_len,
            body_len: self.body_len,
        };
        let len = self.header_len + self.body_len;
        if len > data.len() {
            return Search::NeedMoreData;
        }
        // The whole test page is buffered. Verify the checksum.
        let is_valid = self
            .page(located)
            .is_some_and(|page| page.has_valid_checksum());
        if !is_valid {
            return Search::Skipped(self.skip());
        }
        self.returned += len;
        self.is_unsynced = false;
        self.header_len = 0;
        self.body_len = 0;
        Search::Page(located)
    }

    /// Searches for possible capture behind the current position.
    // Upstream C: libogg/src/framing.c:ogg_sync_pageseek
    fn skip(&mut self) -> usize {
        self.header_len = 0;
        self.body_len = 0;
        let data = self.data.get(self.returned..self.fill).unwrap_or_default();
        let Some((_, rest)) = data.split_first() else {
            return 0;
        };
        let next = rest.iter().position(|&byte| byte == b'O');
        let skipped = 1 + next.unwrap_or(rest.len());
        self.returned += skipped;
        skipped
    }
}
