# moggy

A Rust port of [libogg](https://xiph.org/ogg/) 1.3.6, the reference library for the Ogg container. It returns the same pages and packets as libogg.

It has no `unsafe` code and needs no C compiler.

## Installation

```bash
cargo add moggy
```

## Usage

```rust,no_run
use std::{error::Error, fs::File};

use moggy::{PageReader, StreamDecoder};

fn main() -> Result<(), Box<dyn Error>> {
    let mut pages = PageReader::new(File::open("speech.opus")?);
    let mut stream = None;
    while let Some(page) = pages.next_page()? {
        let stream = stream.get_or_insert_with(|| StreamDecoder::new(page.serial()));
        stream.push_page(&page)?;
        while let Some(packet) = stream.next_packet()? {
            println!("{} bytes", packet.data.len());
        }
    }
    Ok(())
}
```

`PageReader` takes any `std::io::Read`. For input from elsewhere, `PageSync` takes the bytes.

`StreamEncoder` builds pages from packets:

```rust,no_run
use std::{
    error::Error,
    fs::File,
    io::{BufWriter, Write},
};

use moggy::{EndOfStream, StreamEncoder};

fn main() -> Result<(), Box<dyn Error>> {
    let mut file = BufWriter::new(File::create("packets.ogg")?);
    let mut stream = StreamEncoder::new(1);
    for (packet, position, end) in [
        (&b"header"[..], 0, EndOfStream::No),
        (b"first", 960, EndOfStream::No),
        (b"second", 1920, EndOfStream::Yes),
    ] {
        stream.push_packet(packet, Some(position), end)?;
        while let Some(page) = stream.next_page() {
            page.write_to(&mut file)?;
        }
    }
    file.flush()?;
    Ok(())
}
```

Without the default feature `std`, moggy needs only `alloc`, and has no `PageReader` and no `write_to`.

`BitWriter` and `BitReader` pack words of up to 32 bits, in the order of Vorbis or in that of Theora.

[PARITY.md](PARITY.md) lists the functions of libogg with their counterparts, how the two are compared, and the differences.

## MSRV

Rust 1.89.

## License

BSD 3-Clause, as libogg. See [LICENSE](LICENSE).
