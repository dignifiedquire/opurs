#![cfg(feature = "std")]
//! Readers that return few bytes, errors and damaged data.

use std::{
    collections::VecDeque,
    error::Error,
    fs::File,
    io::{self, ErrorKind, Read},
};

use moggy::{
    BitWriteError, BufferFull, Hole, InvalidPage, OutOfMemory, Page, PageReader, PageSync,
    PushPageError, ReadPageError,
};

#[derive(Debug)]
enum Step {
    Bytes(Vec<u8>),
    Fail(ErrorKind),
}

/// Takes at most one step per call.
#[derive(Debug)]
struct Steps(VecDeque<Step>);

impl Steps {
    fn new(steps: impl IntoIterator<Item = Step>) -> Self {
        Self(steps.into_iter().collect())
    }

    fn blocks(bytes: &[u8], len: usize) -> Self {
        Self::new(bytes.chunks(len).map(|block| Step::Bytes(block.to_vec())))
    }
}

impl Read for Steps {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        match self.0.pop_front() {
            None => Ok(0),
            Some(Step::Fail(kind)) => Err(kind.into()),
            Some(Step::Bytes(bytes)) => {
                buffer[..bytes.len()].copy_from_slice(&bytes);
                Ok(bytes.len())
            }
        }
    }
}

fn page(number: u8) -> Vec<u8> {
    let body = vec![number; 200];
    let mut header = b"OggS".to_vec();
    header.extend([0; 14]);
    header.extend([number, 0, 0, 0]);
    header.extend([0; 4]);
    header.extend([1, 200]);
    Page::set_checksum(&mut header, &body).unwrap();
    [header, body].concat()
}

fn bytes(page: &Page<'_>) -> Vec<u8> {
    [page.header(), page.body()].concat()
}

/// Reads to the end and returns the pages, with `None` for each hole.
fn read_all(reader: impl Read) -> Vec<Option<Vec<u8>>> {
    let mut reader = PageReader::new(reader);
    let mut pages = Vec::new();
    loop {
        match reader.next_page() {
            Ok(Some(page)) => pages.push(Some(bytes(&page))),
            Ok(None) => return pages,
            Err(ReadPageError::Hole(Hole)) => pages.push(None),
            Err(error) => panic!("{error}"),
        }
    }
}

#[test]
fn blocks_of_any_length() {
    let input = [page(0), page(1), page(2)];
    let expected = input.clone().map(Some);
    for len in 1..=input.concat().len() {
        assert_eq!(read_all(Steps::blocks(&input.concat(), len)), expected);
    }
}

#[test]
fn read_from_reads_once() {
    let page = page(0);
    let mut steps = Steps::blocks(&page, 100);
    let mut sync = PageSync::new();
    assert_eq!(sync.read_from(&mut steps).unwrap(), 100);
    assert_eq!(steps.0.len(), 2);
    assert_eq!(sync.read_from(&mut steps).unwrap(), 100);
    assert_eq!(sync.read_from(&mut steps).unwrap(), page.len() - 200);
    assert_eq!(sync.read_from(&mut steps).unwrap(), 0);
    assert_eq!(bytes(&sync.next_page().unwrap().unwrap()), page);
}

#[test]
fn an_interrupted_read_is_tried_again() {
    let page = page(0);
    let steps = Steps::new([
        Step::Fail(ErrorKind::Interrupted),
        Step::Bytes(page[..50].to_vec()),
        Step::Fail(ErrorKind::Interrupted),
        Step::Fail(ErrorKind::Interrupted),
        Step::Bytes(page[50..].to_vec()),
    ]);
    assert_eq!(read_all(steps), [Some(page)]);
}

#[test]
fn reading_goes_on_after_an_error() {
    let page = page(0);
    let mut reader = PageReader::new(Steps::new([
        Step::Bytes(page[..50].to_vec()),
        Step::Fail(ErrorKind::WouldBlock),
        Step::Bytes(page[50..100].to_vec()),
        Step::Fail(ErrorKind::ConnectionReset),
        Step::Bytes(page[100..].to_vec()),
    ]));
    for expected in [ErrorKind::WouldBlock, ErrorKind::ConnectionReset] {
        match reader.next_page() {
            Err(ReadPageError::Io(error)) => assert_eq!(error.kind(), expected),
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(bytes(&reader.next_page().unwrap().unwrap()), page);
    assert!(reader.next_page().unwrap().is_none());
}

#[test]
fn a_reader_with_a_wrong_length() {
    struct WrongLen;

    impl Read for WrongLen {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            buffer.fill(b'O');
            Ok(buffer.len() + 1)
        }
    }

    let page = page(0);
    let mut sync = PageSync::new();
    sync.push_bytes(&page[..50]).unwrap();
    assert!(sync.read_from(WrongLen).is_err());
    sync.push_bytes(&page[50..]).unwrap();
    assert_eq!(bytes(&sync.next_page().unwrap().unwrap()), page);
}

#[test]
fn a_cut_end() {
    let input = [page(0), page(1)].concat();
    for missing in [1, 199, 200, 227] {
        let input = &input[..input.len() - missing];
        assert_eq!(read_all(input), [Some(page(0)), None], "{missing}");
    }
}

#[test]
fn pages_behind_a_damaged_header() {
    let mut damaged = page(1);
    damaged[26] = 255;
    let input = [page(0), damaged, page(2), page(3)].concat();
    assert_eq!(
        read_all(&input[..]),
        [Some(page(0)), None, Some(page(2)), Some(page(3))]
    );
}

#[test]
fn a_hole_per_gap() {
    let input = [&b"OOO"[..], &page(0), b"OggS and more O", &page(1), b"end"].concat();
    assert_eq!(
        read_all(&input[..]),
        [None, Some(page(0)), None, Some(page(1)), None]
    );
}

#[test]
fn a_copy_into_the_sync_state() {
    let input = [page(0), page(1)].concat();
    let mut sync = PageSync::new();
    let copied = io::copy(&mut &input[..], &mut sync).unwrap();
    assert_eq!(copied, input.len() as u64);
    assert_eq!(bytes(&sync.next_page().unwrap().unwrap()), page(0));
    assert_eq!(bytes(&sync.next_page().unwrap().unwrap()), page(1));
    assert!(sync.next_page().unwrap().is_none());
}

#[test]
fn the_reader_can_be_taken_back() {
    let input = [page(0), page(1)].concat();
    let mut reader = PageReader::new(Steps::blocks(&input, 300));
    reader.next_page().unwrap();
    assert_eq!(reader.get_ref().0.len(), 1);
    reader.get_mut().0.clear();
    assert!(reader.into_inner().0.is_empty());
}

#[test]
fn the_reader_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<(PageReader<File>, ReadPageError)>();
}

#[test]
fn a_written_page() {
    let expected = page(1);
    let (header, body) = expected.split_at(28);
    let page = Page::new(header, body).unwrap();
    let mut file = Vec::new();
    page.write_to(&mut file).unwrap();
    assert_eq!(file, expected);

    let mut full = [0; 100];
    let error = page.write_to(&mut full[..]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::WriteZero);
    assert_eq!(full, expected[..100]);
}

#[test]
fn conversions_into_io_errors() {
    fn original<E: Error + 'static>(error: &io::Error) -> Option<&E> {
        error.get_ref()?.downcast_ref()
    }

    let error = io::Error::from(Hole);
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(original(&error), Some(&Hole));

    let error = io::Error::from(InvalidPage);
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(original(&error), Some(&InvalidPage));

    let error = io::Error::from(PushPageError::WrongSerial);
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(original(&error), Some(&PushPageError::WrongSerial));

    let error = io::Error::from(BufferFull);
    assert_eq!(error.kind(), ErrorKind::OutOfMemory);
    assert_eq!(original(&error), Some(&BufferFull));

    let error = io::Error::from(BitWriteError::TooManyBits);
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(original(&error), Some(&BitWriteError::TooManyBits));
    let error = io::Error::from(BitWriteError::from(OutOfMemory));
    assert_eq!(error.kind(), ErrorKind::OutOfMemory);

    let error = io::Error::from(PushPageError::from(OutOfMemory));
    assert_eq!(error.kind(), ErrorKind::OutOfMemory);
    assert!(error.get_ref().is_none());

    let error = io::Error::from(ReadPageError::from(Hole));
    assert_eq!(original(&error), Some(&Hole));
    let error = ReadPageError::from(io::Error::from(ErrorKind::TimedOut));
    assert!(error.source().is_none());
    assert_eq!(io::Error::from(error).kind(), ErrorKind::TimedOut);
}
