//! Pictures in the comments of a stream.

use crate::headers::until_nul;

/// The MIME type of a picture somewhere else.
const ADDRESS_TYPE: &[u8] = b"-->";

const PNG_START: &[u8] = b"\x89PNG\r\n\x1a\n";
const JPEG_START: &[u8] = b"\xff\xd8\xff";

const BASE64_DIGITS: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// The size of a picture in pixels, with its bits per pixel and the number of colors in its palette.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Size {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) colors: u32,
}

impl Size {
    /// Compares what every program writes. Many leave the colors out.
    fn is_equal_without_colors(self, other: Self) -> bool {
        (self.width, self.height, self.depth) == (other.width, other.height, other.depth)
    }
}

/// The parts of a block with a picture.
#[derive(Debug)]
pub(crate) struct Fields<'a> {
    /// The purpose, for example 3 for the front cover.
    pub(crate) kind: u32,
    mime_type: &'a [u8],
    description: &'a [u8],
    size: Size,
    data: &'a [u8],
}

impl<'a> Fields<'a> {
    /// Removes the parts from the start of `block`.
    pub(crate) fn split(block: &mut &'a [u8]) -> Option<Self> {
        Some(Self {
            kind: split_u32(block)?,
            mime_type: split_bytes(block)?,
            description: split_bytes(block)?,
            size: Size {
                width: split_u32(block)?,
                height: split_u32(block)?,
                depth: split_u32(block)?,
                colors: split_u32(block)?,
            },
            data: split_bytes(block)?,
        })
    }
}

/// A picture as FLAC describes it.
#[derive(Debug)]
pub(crate) struct Picture<'a> {
    /// The purpose, for example 3 for the front cover.
    pub(crate) kind: u32,
    pub(crate) mime_type: &'a [u8],
    pub(crate) description: &'a [u8],
    /// The size in the image, or the one next to it if the format is unknown.
    pub(crate) size: Size,
    /// The size next to the image differs from the one in it.
    pub(crate) has_wrong_size: bool,
    /// The image, or its address.
    pub(crate) data: &'a [u8],
}

impl<'a> Picture<'a> {
    pub(crate) const KEY: &'static [u8] = b"METADATA_BLOCK_PICTURE";

    /// Decodes the block from [`decode_base64`].
    // Upstream C: opusfile/src/info.c:opus_picture_tag_parse_impl
    pub(crate) fn decode(block: &'a [u8]) -> Option<Self> {
        let mut rest = block;
        let Fields {
            kind,
            mime_type,
            description,
            size: declared,
            data,
        } = Fields::split(&mut rest)?;
        let is_declared = declared != Size::default();
        if is_declared && [declared.width, declared.height, declared.depth].contains(&0) {
            return None;
        }
        let is_address = mime_type == ADDRESS_TYPE;
        let has_type = |mime: &[u8]| {
            let mut types = [&b""[..], b"image/", mime].into_iter();
            types.any(|mime| mime_type.eq_ignore_ascii_case(mime))
        };
        let is_png = has_type(b"image/png") && data.starts_with(PNG_START);
        let found = if is_png {
            png_size(data)
        } else if has_type(b"image/jpeg") && data.starts_with(JPEG_START) {
            jpeg_size(data)
        } else if has_type(b"image/gif") {
            gif_size(data)
        } else {
            None
        };
        let size = found.unwrap_or(declared);
        // This is the icon of a file.
        let is_icon_size = (size.width, size.height) == (32, 32);
        if kind == 1 && !(is_png && is_icon_size || is_address && (is_icon_size || !is_declared)) {
            return None;
        }
        Some(Self {
            kind,
            mime_type,
            description,
            size,
            has_wrong_size: is_declared && !declared.is_equal_without_colors(size),
            data,
        })
    }

    pub(crate) fn is_address(&self) -> bool {
        self.mime_type == ADDRESS_TYPE
    }
}

/// Decodes the value of a comment with a picture. A picture can be large, so [`Picture`] only
/// borrows from the result.
// Upstream C: opusfile/src/info.c:opus_picture_tag_parse, opusfile/src/info.c:opus_picture_tag_parse_impl
pub(crate) fn decode_base64(text: &[u8]) -> Option<Vec<u8>> {
    let end = text.iter().rev().take(2).take_while(|&&byte| byte == b'=');
    let padding = end.count();
    if !text.len().is_multiple_of(4) {
        return None;
    }
    let digits = text.get(..text.len() - padding)?;
    let mut data = Vec::with_capacity(text.len() / 4 * 3);
    for digits in digits.chunks(4) {
        let mut value = 0;
        for &digit in digits {
            let digit = match digit {
                b'A'..=b'Z' => digit - b'A',
                b'a'..=b'z' => digit - b'a' + 26,
                b'0'..=b'9' => digit - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            value = value << 6 | u32::from(digit);
        }
        value <<= 6 * (4 - digits.len()) + 8;
        data.extend(value.to_be_bytes().iter().take(digits.len() - 1));
    }
    Some(data)
}

/// Returns the comment with a picture, or `None` if a player would refuse the picture.
// Upstream C: libopusenc/src/picture.c:opeint_parse_picture_specification_impl
pub(crate) fn encode_comment(picture: &Fields<'_>) -> Option<Vec<u8>> {
    let data = picture.data;
    let (mime_type, size) = if data.starts_with(JPEG_START) {
        ("image/jpeg", jpeg_size(data))
    } else if data.starts_with(PNG_START) {
        ("image/png", png_size(data))
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        ("image/gif", gif_size(data))
    } else {
        return None;
    };
    let is_known = |size: &Size| ![size.width, size.height, size.depth].contains(&0);
    let size = size.filter(is_known).unwrap_or_default();
    let is_icon = mime_type == "image/png" && (size.width, size.height) == (32, 32);
    let is_valid = picture.kind <= 20 && (picture.kind != 1 || is_icon);
    if !is_valid || picture.mime_type == ADDRESS_TYPE {
        return None;
    }
    let mut block = picture.kind.to_be_bytes().to_vec();
    for text in [mime_type.as_bytes(), until_nul(picture.description)] {
        block.extend((text.len() as u32).to_be_bytes());
        block.extend(text);
    }
    for number in [size.width, size.height, size.depth, size.colors] {
        block.extend(number.to_be_bytes());
    }
    block.extend((data.len() as u32).to_be_bytes());
    block.extend(data);
    let mut comment = [Picture::KEY, b"="].concat();
    encode_base64(&block, &mut comment);
    Some(comment)
}

/// Adds `data` to `text`.
// Upstream C: libopusenc/src/picture.c:base64_encode
fn encode_base64(data: &[u8], text: &mut Vec<u8>) {
    text.reserve(data.len().div_ceil(3) * 4);
    for bytes in data.chunks(3) {
        let mut value = [0; 4];
        value
            .iter_mut()
            .skip(1)
            .zip(bytes)
            .for_each(|(to, &byte)| *to = byte);
        let value = u32::from_be_bytes(value);
        for i in 0..4 {
            let digit = BASE64_DIGITS.get((value >> (18 - 6 * i) & 63) as usize);
            let digit = digit.filter(|_| i <= bytes.len());
            text.push(digit.copied().unwrap_or(b'='));
        }
    }
}

// Upstream C: opusfile/src/info.c:op_extract_jpeg_params
fn jpeg_size(image: &[u8]) -> Option<Size> {
    let mut rest = image.get(2..)?;
    loop {
        let marker = rest.iter().position(|&byte| byte == 0xff)?;
        rest = rest.get(marker..)?;
        let kind = rest.iter().position(|&byte| byte != 0xff)?;
        let (&kind, after) = rest.get(kind..)?.split_first()?;
        rest = after;
        match kind {
            0xd0..=0xd7 => continue,
            0xd8..=0xda => return None,
            _ => {}
        }
        let len = u16::from_be_bytes(*rest.first_chunk()?);
        let (segment, after) = rest.split_at_checked(len.into())?;
        // These are the starts of a frame.
        if matches!(kind, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            let &[_, _, bits, h0, h1, w0, w1, channels, ..] = segment else {
                return None;
            };
            return Some(Size {
                width: u16::from_be_bytes([w0, w1]).into(),
                height: u16::from_be_bytes([h0, h1]).into(),
                depth: u32::from(bits) * u32::from(channels),
                colors: 0,
            });
        }
        if len < 2 {
            return None;
        }
        rest = after;
    }
}

// Upstream C: opusfile/src/info.c:op_extract_png_params
fn png_size(image: &[u8]) -> Option<Size> {
    let mut rest = image.strip_prefix(PNG_START)?;
    let mut size: Option<Size> = None;
    while let Some(len) = split_u32(&mut rest) {
        // The checksum is behind the data.
        let len = usize::try_from(len).ok()?;
        let Some((kind, after)) = rest.split_first_chunk::<4>() else {
            break;
        };
        let Some((data, after)) = after.split_at_checked(len) else {
            break;
        };
        let Some(after) = after.get(4..) else {
            break;
        };
        rest = after;
        match (kind, data) {
            (b"IHDR", &[w0, w1, w2, w3, h0, h1, h2, h3, bits, color_type, _, _, _]) => {
                let channels = match color_type {
                    0 => 1,
                    2 => 3,
                    4 => 2,
                    6 => 4,
                    _ => 0,
                };
                let is_indexed = color_type == 3;
                size = Some(Size {
                    width: u32::from_be_bytes([w0, w1, w2, w3]),
                    height: u32::from_be_bytes([h0, h1, h2, h3]),
                    depth: if is_indexed {
                        24
                    } else {
                        u32::from(bits) * channels
                    },
                    colors: 0,
                });
                if !is_indexed {
                    break;
                }
            }
            (b"PLTE", _) => {
                if let Some(size) = &mut size {
                    size.colors = u32::try_from(len / 3).ok()?;
                    break;
                }
            }
            _ => {}
        }
    }
    size
}

// Upstream C: opusfile/src/info.c:op_extract_gif_params
fn gif_size(image: &[u8]) -> Option<Size> {
    let screen = image
        .strip_prefix(b"GIF87a")
        .or_else(|| image.strip_prefix(b"GIF89a"))?;
    let &[w0, w1, h0, h1, flags, _, _, _, ..] = screen else {
        return None;
    };
    Some(Size {
        width: u16::from_le_bytes([w0, w1]).into(),
        height: u16::from_le_bytes([h0, h1]).into(),
        depth: 24,
        colors: 2 << (flags & 7),
    })
}

/// Removes a number from the start of `data`.
fn split_u32(data: &mut &[u8]) -> Option<u32> {
    let (number, rest) = data.split_first_chunk()?;
    *data = rest;
    Some(u32::from_be_bytes(*number))
}

/// Removes bytes with their length from the start of `data`.
fn split_bytes<'a>(data: &mut &'a [u8]) -> Option<&'a [u8]> {
    let len = usize::try_from(split_u32(data)?).ok()?;
    let (bytes, rest) = data.split_at_checked(len)?;
    *data = rest;
    Some(bytes)
}
