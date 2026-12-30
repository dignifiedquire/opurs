//! Builds packets from their parts, also malformed ones.

/// The end of a packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delimiter {
    /// The packet ends with its buffer.
    BufferEnd,
    /// A size field for the last frame, as every stream but the last of a multistream packet has.
    LastFrameSize,
}

/// The frame count code of a packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCode {
    /// Code 0, one frame.
    Single,
    /// Code 1, two frames of equal size.
    EqualPair,
    /// Code 2, two frames of any sizes.
    Pair,
    /// Code 3 with frames of equal size.
    Equal,
    /// Code 3 with frames of any sizes.
    Varied,
}

/// The parts of a packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketParts {
    /// The configuration and stereo bits of the TOC byte.
    pub config: u8,
    /// The frame count code.
    pub code: FrameCode,
    /// The frames. Missing ones are empty, and codes 0 to 2 drop those that they cannot hold.
    pub frames: Vec<Vec<u8>>,
    /// The padding of a code 3 packet. The other codes drop it.
    pub padding: Option<Vec<u8>>,
}

impl PacketParts {
    /// Returns the number of frames that the packet has.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        match self.code {
            FrameCode::Single => 1,
            FrameCode::EqualPair | FrameCode::Pair => 2,
            FrameCode::Equal | FrameCode::Varied => self.frames.len(),
        }
    }

    /// Returns the bytes of the packet.
    #[must_use]
    pub fn encode(&self, delimiter: Delimiter) -> Vec<u8> {
        let count = self.frame_count();
        let mut frames = self.frames.clone();
        frames.resize(count, Vec::new());
        if matches!(self.code, FrameCode::EqualPair | FrameCode::Equal) {
            let len = frames.first().map_or(0, Vec::len);
            for frame in &mut frames {
                frame.resize(len, 0);
            }
        }
        let code_bits = match self.code {
            FrameCode::Single => 0,
            FrameCode::EqualPair => 1,
            FrameCode::Pair => 2,
            FrameCode::Equal | FrameCode::Varied => 3,
        };
        let sizes = frames.iter().map(Vec::len);
        let mut packet = vec![self.config << 2 | code_bits];
        let mut padding = None;
        match self.code {
            FrameCode::Single | FrameCode::EqualPair => {}
            FrameCode::Pair => sizes
                .take(1)
                .for_each(|size| encode_size(size, &mut packet)),
            FrameCode::Equal | FrameCode::Varied => {
                padding = self.padding.as_deref();
                let varied = if self.code == FrameCode::Varied {
                    0x80
                } else {
                    0
                };
                let padded = if padding.is_some() { 0x40 } else { 0 };
                packet.push(count as u8 | varied | padded);
                if let Some(padding) = padding {
                    encode_lacing_length(padding.len(), 254, &mut packet);
                }
                if self.code == FrameCode::Varied {
                    let sizes = sizes.take(count.saturating_sub(1));
                    sizes.for_each(|size| encode_size(size, &mut packet));
                }
            }
        }
        if delimiter == Delimiter::LastFrameSize {
            encode_size(frames.last().map_or(0, Vec::len), &mut packet);
        }
        packet.extend(frames.concat());
        packet.extend_from_slice(padding.unwrap_or_default());
        packet
    }
}

/// Appends a frame size as RFC 6716 section 3.2.1 encodes it.
fn encode_size(size: usize, packet: &mut Vec<u8>) {
    if size < 252 {
        packet.push(size as u8);
    } else {
        let first = 252 + (size & 3);
        packet.push(first as u8);
        packet.push(((size - first) >> 2) as u8);
    }
}

/// Appends a length as runs of 255, each worth `run`, and a smaller final byte.
pub fn encode_lacing_length(mut len: usize, run: usize, packet: &mut Vec<u8>) {
    while len >= run {
        packet.push(255);
        len -= run;
    }
    packet.push(len as u8);
}
