use crate::{
    files::{PACKET, SERIAL, head, stream_with, tags},
    info::info,
};

const PNG: &str = "image/png";

/// 11x9 pixels. A segment, a marker without a length, a fill byte, and a table are in front of the
/// frame.
pub(crate) const JPEG: &[u8] =
    b"\xff\xd8\xff\xe0\0\x04ab\xff\xd0\xff\xff\xc4\0\x02\xff\xc2\0\x0b\x08\0\x09\0\x0b\x03abc";

/// 7x261 pixels with 2 colors.
pub(crate) const GIF: &[u8] = b"GIF87a\x07\0\x05\x01\0\0\0;";

pub(crate) fn encode_base64(data: &[u8]) -> Vec<u8> {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let chunks = data.chunks(3).flat_map(|chunk| {
        let byte = |i: usize| u32::from(chunk.get(i).copied().unwrap_or(0));
        let value = byte(0) << 16 | byte(1) << 8 | byte(2);
        [18, 12, 6, 0]
            .into_iter()
            .enumerate()
            .map(move |(i, shift)| match value >> shift & 63 {
                _ if i > chunk.len() => b'=',
                digit => DIGITS[digit as usize],
            })
    });
    chunks.collect()
}

pub(crate) struct Picture<'a> {
    pub(crate) kind: u32,
    pub(crate) mime_type: &'a str,
    pub(crate) description: &'a str,
    pub(crate) size: [u32; 4],
    pub(crate) data: &'a [u8],
}

pub(crate) const COVER: Picture<'static> = Picture {
    kind: 3,
    mime_type: PNG,
    description: "",
    size: [0; 4],
    data: b"",
};

impl Picture<'_> {
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut block = self.kind.to_be_bytes().to_vec();
        for text in [self.mime_type, self.description] {
            block.extend(u32::try_from(text.len()).unwrap().to_be_bytes());
            block.extend(text.as_bytes());
        }
        block.extend(self.size.map(u32::to_be_bytes).concat());
        block.extend(u32::try_from(self.data.len()).unwrap().to_be_bytes());
        block.extend(self.data);
        block
    }
}

pub(crate) fn png(size: [u32; 2], bits: u8, color_type: u8, more: &[u8]) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
    png.extend(size.map(u32::to_be_bytes).concat());
    png.extend([bits, color_type, 0, 0, 0]);
    png.extend([0; 4]);
    png.extend(more);
    png
}

/// Returns what the report has for a picture, and its problems.
fn shown(comment: &[u8]) -> (String, String) {
    let comment = [b"METADATA_BLOCK_PICTURE=", comment].concat();
    let pages = stream_with(SERIAL, &head(2, 0, &[]), &tags(&[&comment]), &PACKET);
    let report = info(&pages.concat());
    let picture = report.values("METADATA_BLOCK_PICTURE").concat();
    (picture, report.values("Problem").concat())
}

#[track_caller]
fn assert_shown(picture: &Picture<'_>, expected: &str) {
    let shown = shown(&encode_base64(&picture.encode()));
    assert_eq!(shown, (expected.to_owned(), String::new()));
}

#[track_caller]
fn assert_invalid(picture: &Picture<'_>) {
    let comment = encode_base64(&picture.encode());
    let expected = String::from_utf8(comment.clone()).unwrap();
    assert_eq!(
        shown(&comment),
        (expected, "invalid pictures (1)".to_owned())
    );
}

#[test]
fn the_size_comes_from_the_image() {
    let palette = b"\0\0\0\x04tRNSabcd\0\0\0\0\0\0\0\x0cPLTE0123456789ab\0\0\0\0";
    for (mime_type, data, size) in [
        (PNG, &png([20, 10], 8, 2, b"")[..], "20x10, 24 bits"),
        (PNG, &png([20, 10], 16, 0, b""), "20x10, 16 bits"),
        (PNG, &png([20, 10], 8, 4, b""), "20x10, 16 bits"),
        (PNG, &png([20, 10], 8, 6, b""), "20x10, 32 bits"),
        (PNG, &png([7, 5], 4, 3, palette), "7x5, 24 bits, 4 colors"),
        ("image/jpeg", JPEG, "11x9, 24 bits"),
        (
            "image/gif",
            b"GIF89a\x07\0\x05\0\x82\0\0;",
            "7x5, 24 bits, 8 colors",
        ),
        ("IMAGE/", GIF, "7x261, 24 bits, 2 colors"),
    ] {
        let picture = Picture {
            mime_type,
            data,
            ..COVER
        };
        let expected = format!("type 3, {mime_type}, {size}, {} bytes", data.len());
        assert_shown(&picture, &expected);
    }
}

#[test]
fn an_unknown_image_has_the_size_next_to_it() {
    let picture = Picture {
        mime_type: "image/webp",
        description: "Front, a\nb",
        size: [5, 6, 24, 0],
        data: b"RIFF",
        ..COVER
    };
    assert_shown(
        &picture,
        "type 3, image/webp, 5x6, 24 bits, 4 bytes, Front, a b",
    );
    let picture = Picture {
        mime_type: "",
        ..COVER
    };
    assert_shown(&picture, "type 3, 0 bytes");
}

#[test]
fn a_picture_can_be_an_address() {
    let picture = Picture {
        kind: 1,
        mime_type: "-->",
        data: b"https://example.org/a.png",
        ..COVER
    };
    assert_shown(&picture, "type 1, -->, https://example.org/a.png");
}

#[test]
fn a_wrong_size_next_to_the_image_is_a_problem() {
    let data = &png([20, 10], 8, 3, b"\0\0\0\x03PLTEabc\0\0\0\0");
    let shown_with = |size| {
        let picture = Picture {
            size,
            data,
            ..COVER
        };
        shown(&encode_base64(&picture.encode())).1
    };
    assert_eq!(shown_with([20, 10, 24, 1]), "");
    // Many programs leave the colors out.
    assert_eq!(shown_with([20, 10, 24, 0]), "");
    for size in [[21, 10, 24, 0], [20, 11, 24, 0], [20, 10, 32, 0]] {
        assert_eq!(shown_with(size), "pictures with a wrong size (1)");
    }
}

#[test]
fn an_icon_is_a_png_with_32_pixels() {
    let icon = png([32, 32], 8, 6, b"");
    let picture = Picture {
        kind: 1,
        data: &icon,
        ..COVER
    };
    assert_shown(&picture, "type 1, image/png, 32x32, 32 bits, 33 bytes");
    let large = png([33, 32], 8, 6, b"");
    assert_invalid(&Picture {
        data: &large,
        ..picture
    });
    assert_invalid(&Picture {
        mime_type: "image/gif",
        size: [32, 32, 24, 0],
        ..picture
    });
    assert_invalid(&Picture {
        mime_type: "-->",
        size: [16, 32, 24, 0],
        ..picture
    });
}

#[test]
fn an_invalid_picture_is_a_problem() {
    for size in [[1, 0, 0, 0], [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 0, 2]] {
        assert_invalid(&Picture { size, ..COVER });
    }
    let block = COVER.encode();
    for len in [0, 4, 20, block.len() - 1] {
        let comment = encode_base64(&block[..len]);
        assert_eq!(shown(&comment).1, "invalid pictures (1)");
    }
    let comment = encode_base64(&block);
    let without_padding = comment.strip_suffix(b"=").unwrap();
    assert_eq!(shown(without_padding).1, "invalid pictures (1)");
    for digit in *b"=- " {
        let mut comment = comment.clone();
        comment[4] = digit;
        assert_eq!(shown(&comment).1, "invalid pictures (1)");
    }
}
