//! Reads pages from the readers of `std`.

use std::io::{self, ErrorKind, Read, Write};

use thiserror::Error;

use crate::{
    BitWriteError, BufferFull, Hole, InvalidPage, OutOfMemory, Page, PageSync, PushPageError,
};

const BLOCK_LEN: usize = 32_768;

/// The reason why [`PageReader`] returns no page.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ReadPageError {
    /// Bytes were skipped. The next call goes on behind them.
    #[error(transparent)]
    Hole(#[from] Hole),
    /// The reader returned an error. The next call tries again.
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Reads the pages of a file or of another reader.
///
/// It reads in large blocks, so the reader needs no buffer of its own.
///
/// libogg does not have this type.
///
/// # Example
///
/// ```no_run
/// use std::fs::File;
///
/// use moggy::{PageReader, ReadPageError};
///
/// let mut pages = PageReader::new(File::open("speech.opus")?);
/// loop {
///     match pages.next_page() {
///         Ok(Some(page)) => println!("page {}", page.page_number()),
///         Ok(None) => break,
///         Err(ReadPageError::Hole(_)) => println!("damaged data"),
///         Err(error) => return Err(error.into()),
///     }
/// }
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct PageReader<R> {
    reader: R,
    sync: PageSync,
}

impl<R> PageReader<R> {
    /// Creates a reader of pages without reading from `reader`.
    pub const fn new(reader: R) -> Self {
        Self {
            reader,
            sync: PageSync::new(),
        }
    }

    /// Returns the underlying reader. It can be far behind the last page.
    pub const fn get_ref(&self) -> &R {
        &self.reader
    }

    /// Returns the underlying reader. It can be far behind the last page.
    ///
    /// It is inadvisable to directly read from the underlying reader, or to seek
    /// in it. To seek, take the reader with [`into_inner`](Self::into_inner) and
    /// create a new `PageReader`.
    pub const fn get_mut(&mut self) -> &mut R {
        &mut self.reader
    }

    /// Returns the underlying reader and drops the buffered bytes.
    pub fn into_inner(self) -> R {
        self.reader
    }
}

impl<R: Read> PageReader<R> {
    /// Reads the next page, or returns `None` at the end of the input.
    ///
    /// This does not return while an endless reader delivers bytes without a page.
    ///
    /// # Errors
    ///
    /// Returns [`ReadPageError::Hole`] if bytes were skipped, also those of an
    /// incomplete page at the end of the input. It is returned once per gap, and
    /// the next call goes on with the search. Returns [`ReadPageError::Io`] if the
    /// reader fails, and keeps the bytes that were already read.
    pub fn next_page(&mut self) -> Result<Option<Page<'_>>, ReadPageError> {
        let located = loop {
            if let Some(located) = self.sync.locate_page()? {
                break located;
            }
            if self.sync.read_from(&mut self.reader)? > 0 {
                continue;
            }
            if self.sync.skip_incomplete_page() == 0 {
                return Ok(None);
            }
            self.sync.report_skip()?;
        };
        Ok(self.sync.page(located))
    }
}

impl Page<'_> {
    /// Writes the header and the body.
    ///
    /// Each is a write of its own, so a file is best wrapped in a
    /// [`BufWriter`](std::io::BufWriter).
    ///
    /// # Errors
    ///
    /// Returns the error of the writer. A part of the page can be written then.
    pub fn write_to(&self, mut writer: impl Write) -> io::Result<()> {
        writer.write_all(self.header())?;
        writer.write_all(self.body())
    }
}

impl PageSync {
    /// Reads new input behind the buffered bytes, and returns their number. It is 0 at the end of the
    /// input.
    ///
    /// Unlike [`push_bytes`](Self::push_bytes), this needs no buffer of the caller.
    /// It reads once, and tries again only after [`ErrorKind::Interrupted`].
    ///
    /// # Errors
    ///
    /// Returns the error of the reader and keeps the buffered bytes. If the buffer
    /// is full, the error has the kind [`ErrorKind::OutOfMemory`] and the buffer is
    /// empty, as for [`push_bytes`](Self::push_bytes).
    ///
    /// # Example
    ///
    /// ```no_run
    /// use std::fs::File;
    ///
    /// let mut file = File::open("speech.opus")?;
    /// let mut sync = moggy::PageSync::new();
    /// while sync.read_from(&mut file)? > 0 {
    ///     while let Some(page) = sync.next_page()? {
    ///         println!("page {}", page.page_number());
    ///     }
    /// }
    /// # Ok::<(), std::io::Error>(())
    /// ```
    // Upstream C: libogg/src/framing.c:ogg_sync_buffer, libogg/src/framing.c:ogg_sync_wrote
    #[doc(alias = "ogg_sync_buffer")]
    #[doc(alias = "ogg_sync_wrote")]
    pub fn read_from(&mut self, mut reader: impl Read) -> io::Result<usize> {
        let bytes = loop {
            match reader.read(self.reserve(BLOCK_LEN)?) {
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                result => break result?,
            }
        };
        if bytes > BLOCK_LEN {
            return Err(io::Error::other(
                "the reader reports more bytes than it can",
            ));
        }
        self.add_fill(bytes);
        Ok(bytes)
    }
}

/// Adds the written bytes with [`push_bytes`](PageSync::push_bytes).
///
/// The buffer grows until a call takes out the pages. After
/// [`std::io::copy`], it holds the whole input. To read a file with little
/// memory, use [`PageReader`].
impl Write for PageSync {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.push_bytes(bytes)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl From<Hole> for io::Error {
    fn from(error: Hole) -> Self {
        Self::new(ErrorKind::InvalidData, error)
    }
}

impl From<InvalidPage> for io::Error {
    fn from(error: InvalidPage) -> Self {
        Self::new(ErrorKind::InvalidData, error)
    }
}

impl From<BufferFull> for io::Error {
    fn from(error: BufferFull) -> Self {
        Self::new(ErrorKind::OutOfMemory, error)
    }
}

/// The original error is not available, because storing it would allocate.
impl From<OutOfMemory> for io::Error {
    fn from(_: OutOfMemory) -> Self {
        ErrorKind::OutOfMemory.into()
    }
}

impl From<PushPageError> for io::Error {
    fn from(error: PushPageError) -> Self {
        match error {
            PushPageError::OutOfMemory(error) => error.into(),
            error => Self::new(ErrorKind::InvalidData, error),
        }
    }
}

impl From<BitWriteError> for io::Error {
    fn from(error: BitWriteError) -> Self {
        match error {
            BitWriteError::OutOfMemory(error) => error.into(),
            error => Self::new(ErrorKind::InvalidInput, error),
        }
    }
}

impl From<ReadPageError> for io::Error {
    fn from(error: ReadPageError) -> Self {
        match error {
            ReadPageError::Hole(error) => error.into(),
            ReadPageError::Io(error) => error,
        }
    }
}
