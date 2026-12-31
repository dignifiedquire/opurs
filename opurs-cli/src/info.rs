//! Shows the headers and packets of a file.

use std::{
    collections::BTreeMap,
    io::{self, Read, Write},
};

use opurs::{
    Bandwidth, Mode, SampleRate,
    packet::{Packet, count_samples},
};

use crate::{
    error::Error,
    picture::{Picture, Size, decode_base64},
    reader::{AudioPage, Event, Reader, Start},
    terminal_text,
};

/// Values above this length appear only as their length.
const MAX_VALUE_LEN: usize = 1000;

/// Writes a report on all Opus streams in `input` and returns the number of problems.
pub(crate) fn info(input: impl Read, out: &mut impl Write) -> Result<u64, Error> {
    let mut reader = Reader::new(input);
    let mut summaries = Vec::new();
    let (mut streams, mut problems) = (0u64, 0);
    loop {
        let event = reader.next_event();
        match event {
            Ok(Some(Event::Start(start))) => {
                summaries.push(Summary::new(start));
                continue;
            }
            Ok(Some(Event::Audio(number, page))) => {
                if let Some(summary) = summaries.get_mut(number) {
                    summary.add(&page);
                }
                continue;
            }
            _ => {}
        }
        // The streams before a broken one are still shown.
        for summary in summaries.drain(..) {
            streams += 1;
            writeln!(out, "Stream {streams}").map_err(Error::Write)?;
            problems += summary.write(out).map_err(Error::Write)?;
        }
        if event?.is_none() {
            break;
        }
    }
    if streams == 0 {
        return Err(Error::NoStream);
    }
    problems += write_rest(&reader, out).map_err(Error::Write)?;
    Ok(problems)
}

/// Writes what belongs to no Opus stream and returns the number of problems.
fn write_rest<R: Read>(reader: &Reader<R>, out: &mut impl Write) -> io::Result<u64> {
    if !reader.other_codecs().is_empty() {
        let codecs = reader.other_codecs().iter();
        let codecs = codecs.map(|(codec, count)| format!("{codec} ({count})"));
        let codecs = codecs.collect::<Vec<_>>().join(", ");
        writeln!(out, "Other streams:   {codecs}")?;
    }
    let (skipped, total) = (reader.skipped_bytes(), reader.total_bytes());
    let problems = reader.problems();
    let count = write_problems(
        out,
        "Problem:         ",
        &[
            (problems.lost_pages, "pages of a stream without a start"),
            (
                problems.refused_streams,
                "Opus streams with invalid headers",
            ),
            (problems.repeated_starts, "repeated starts of a stream"),
            (
                problems.reused_serials,
                "streams with the serial number of an earlier one",
            ),
        ],
    )?;
    if skipped > 0 {
        writeln!(
            out,
            "Problem:         bytes outside of intact pages ({skipped} of {total})"
        )?;
    }
    Ok(count + u64::from(skipped > 0))
}

/// Writes the problems that exist and returns their number.
fn write_problems(out: &mut impl Write, label: &str, problems: &[(u64, &str)]) -> io::Result<u64> {
    for (count, problem) in problems.iter().filter(|(count, _)| *count > 0) {
        writeln!(out, "{label}{problem} ({count})")?;
    }
    Ok(problems.iter().map(|(count, _)| count).sum())
}

/// The smallest and the largest value.
#[derive(Clone, Copy, Debug)]
struct Range {
    min: u64,
    max: u64,
}

impl Range {
    const EMPTY: Self = Self {
        min: u64::MAX,
        max: 0,
    };

    fn add(&mut self, value: u64) {
        self.min = self.min.min(value);
        self.max = self.max.max(value);
    }
}

/// The packets of a single stream.
#[derive(Debug)]
struct Summary {
    start: Start,
    /// The length of all pages.
    page_bytes: u64,
    pages: u64,
    /// The samples of a page, with those that the last page cuts off.
    page_samples: Range,
    packets: u64,
    bytes: u64,
    packet_len: Range,
    /// The number of packets for each duration in samples at 48 kHz.
    durations: BTreeMap<u64, u64>,
    modes: BTreeMap<(&'static str, &'static str), u64>,
    /// The samples up to here, without those that the last page cuts off.
    samples: u64,
    /// The samples of lost and invalid packets, as far as the positions show them.
    missing_samples: u64,
    /// The position at the end of the last page.
    granule: Option<u64>,
    /// The start of the first page with audio.
    first_granule: Option<u64>,
    /// The last position in a page header.
    last_granule: Option<u64>,
    has_end: bool,
    gaps: u64,
    invalid_packets: u64,
    wrong_positions: u64,
    unused_positions: u64,
    long_trims: u64,
    pages_after_end: u64,
}

impl Summary {
    fn new(start: Start) -> Self {
        Self {
            page_bytes: start.page_bytes,
            start,
            pages: 0,
            page_samples: Range::EMPTY,
            packets: 0,
            bytes: 0,
            packet_len: Range::EMPTY,
            durations: BTreeMap::new(),
            modes: BTreeMap::new(),
            samples: 0,
            missing_samples: 0,
            granule: None,
            first_granule: None,
            last_granule: None,
            has_end: false,
            gaps: 0,
            invalid_packets: 0,
            wrong_positions: 0,
            unused_positions: 0,
            long_trims: 0,
            pages_after_end: 0,
        }
    }

    // Upstream C: opusfile/src/opusfile.c:op_collect_audio_packets
    fn add(&mut self, page: &AudioPage) {
        self.pages += 1;
        self.page_bytes += page.len;
        self.gaps += u64::from(page.has_gap);
        self.pages_after_end += u64::from(self.has_end);
        self.has_end |= page.is_last;
        self.last_granule = page.granule.or(self.last_granule);
        // A player counts invalid packets too.
        let len = page.packets.iter().map(|packet| packet_samples(packet));
        let len = len.sum::<u64>();
        if len > 0 && self.first_granule.is_none() {
            self.first_granule = page.granule.map(|end| end.saturating_sub(len));
        }
        let invalid_packets = self.invalid_packets;
        let packets = page.packets.iter();
        let samples = packets
            .map(|packet| self.add_packet(packet))
            .collect::<Vec<_>>();
        self.page_samples.add(samples.iter().sum());
        if !page.has_packet_end {
            // A position belongs to the end of a packet.
            self.unused_positions += u64::from(page.granule.is_some());
        }
        if page.packets.is_empty() {
            return;
        }
        let is_complete = !page.has_gap && self.invalid_packets == invalid_packets;
        self.advance(page, &samples, is_complete);
    }

    /// Counts a packet and returns its samples at 48 kHz.
    fn add_packet(&mut self, packet: &[u8]) -> u64 {
        self.packets += 1;
        self.bytes += packet.len() as u64;
        self.packet_len.add(packet.len() as u64);
        let samples = packet_samples(packet);
        // The first stream of several has a framing of its own, so only its first byte is read. A
        // packet with this byte and the frame count 1 is always valid.
        let toc = [packet.first().copied().unwrap_or_default() & !3];
        let packet = if self.start.head.streams == 1 {
            packet
        } else {
            &toc
        };
        let Some(packet) = Packet::parse(packet).ok().filter(|_| samples > 0) else {
            self.invalid_packets += 1;
            return 0;
        };
        *self.durations.entry(samples).or_default() += 1;
        let mode = (mode_text(packet.mode()), bandwidth_text(packet.bandwidth()));
        *self.modes.entry(mode).or_default() += 1;
        samples
    }

    /// Moves to the end of `page` and counts the samples of its packets that a player keeps.
    // Upstream C: opusfile/src/opusfile.c:op_fetch_and_process_page
    fn advance(&mut self, page: &AudioPage, packets: &[u64], is_complete: bool) {
        let samples = packets.iter().sum::<u64>();
        let Some(end) = page.granule else {
            self.wrong_positions += 1;
            self.granule = self.granule.map(|start| start.saturating_add(samples));
            self.samples += samples;
            return;
        };
        // A stream can start later than 0, for example the recording of a live stream.
        let start = self
            .granule
            .replace(end)
            .unwrap_or_else(|| end.saturating_sub(samples));
        let len = end.saturating_sub(start);
        let kept = if page.is_last {
            samples.min(len)
        } else {
            samples
        };
        self.samples += kept;
        if !is_complete {
            let missing = len - kept.min(len);
            self.missing_samples = self.missing_samples.saturating_add(missing);
        } else if start.checked_add(kept) != Some(end) {
            self.wrong_positions += 1;
        } else {
            let last = packets.last().copied().unwrap_or_default();
            self.long_trims += u64::from(samples - kept > last);
        }
    }

    /// Returns whether the stream ends before its first sample to play.
    // Upstream C: opusfile/src/opusfile.c:op_find_final_pcm_offset
    fn ends_too_early(&self) -> bool {
        let len = self.last_granule.zip(self.first_granule);
        let len = len.map(|(end, start)| end.saturating_sub(start));
        len.is_some_and(|len| len < self.start.head.pre_skip.into())
    }

    /// Writes the report and returns the number of problems.
    fn write(&self, out: &mut impl Write) -> io::Result<u64> {
        let Start {
            serial, head, tags, ..
        } = &self.start;
        writeln!(out, "  Serial number: {serial:#010x}")?;
        writeln!(
            out,
            "  Channels:      {} (family {}, streams {}, coupled {})",
            head.channels, head.family, head.streams, head.coupled_streams
        )?;
        if !head.mapping.is_empty() {
            let mapping = head.mapping.iter().map(u8::to_string);
            let mapping = mapping.collect::<Vec<_>>().join(", ");
            writeln!(out, "  Channel map:   {mapping}")?;
        }
        match head.input_rate {
            0 => writeln!(out, "  Original rate: unknown")?,
            rate => writeln!(out, "  Original rate: {rate} Hz")?,
        }
        writeln!(out, "  Pre-skip:      {} samples", head.pre_skip)?;
        writeln!(out, "  Gain:          {} dB", f64::from(head.gain) / 256.0)?;
        self.write_packets(out)?;
        writeln!(out, "  Written by:    {}", short_text(tags.vendor()))?;
        writeln!(out, "  Tags:          {} bytes", tags.packet_len())?;
        let mut problems = CommentProblems::default();
        for comment in tags.comments() {
            problems.write_comment(comment, out)?;
        }
        let problems = [
            (problems.without_value, "comments without a value"),
            (
                problems.invalid_fields,
                "comments with an invalid field name",
            ),
            (problems.invalid_texts, "comments with invalid UTF-8"),
            (problems.invalid_pictures, "invalid pictures"),
            (problems.wrong_sizes, "pictures with a wrong size"),
            (
                u64::from(self.start.has_gap),
                "missing pages between the headers",
            ),
            (self.gaps, "pages after missing packets"),
            (self.invalid_packets, "invalid packets"),
            (self.wrong_positions, "pages with a wrong position"),
            (
                self.unused_positions,
                "pages with a position but no end of a packet",
            ),
            (self.long_trims, "more than one packet cut off at the end"),
            (
                u64::from(self.ends_too_early()),
                "end before the first sample to play",
            ),
            (self.pages_after_end, "pages after the end of the stream"),
            (u64::from(!self.has_end), "end of the stream is missing"),
            (u64::from(self.packets == 0), "no audio packets"),
        ];
        write_problems(out, "  Problem:       ", &problems)
    }

    fn write_packets(&self, out: &mut impl Write) -> io::Result<()> {
        let samples = self.samples.saturating_sub(self.start.head.pre_skip.into());
        writeln!(out, "  Duration:      {}", duration_text(samples))?;
        if self.missing_samples > 0 {
            let missing = duration_text(self.missing_samples);
            writeln!(out, "  Missing:       {missing}")?;
        }
        let overhead = 100.0 * (self.page_bytes - self.bytes) as f64 / self.page_bytes as f64;
        writeln!(
            out,
            "  Size:          {} bytes, {overhead:.2}% overhead",
            self.page_bytes
        )?;
        if samples > 0 {
            let kbps = |bytes: u64| bytes as f64 * 8.0 * 48.0 / samples as f64;
            let is_constant =
                self.packet_len.min == self.packet_len.max && self.durations.len() == 1;
            let constant = if is_constant { " constant" } else { "" };
            writeln!(
                out,
                "  Bitrate:       {:.1} kb/s{constant}, {:.1} kb/s with overhead",
                kbps(self.bytes),
                kbps(self.page_bytes)
            )?;
        }
        if self.packets == 0 {
            return writeln!(out, "  Packets:       0");
        }
        let Range { min, max } = self.packet_len;
        writeln!(
            out,
            "  Packets:       {} on {} pages, {min} to {max} bytes",
            self.packets, self.pages
        )?;
        if self.modes.is_empty() {
            return Ok(());
        }
        let Range { min, max } = self.page_samples;
        let all = self
            .durations
            .iter()
            .map(|(samples, count)| samples * count);
        writeln!(
            out,
            "  Page duration: {} to {} ms, {:.1} ms on average",
            millis(min),
            millis(max),
            millis(all.sum()) / self.pages as f64
        )?;
        let durations = self.durations.iter();
        let durations =
            durations.map(|(&samples, &count)| (format!("{} ms", millis(samples)), count));
        writeln!(out, "  Durations:     {}", self.shares(durations))?;
        let modes = self.modes.iter();
        let modes =
            modes.map(|(&(mode, bandwidth), &count)| (format!("{mode} {bandwidth}"), count));
        let modes = self.shares(modes);
        if self.start.head.streams == 1 {
            writeln!(out, "  Modes:         {modes}")
        } else {
            writeln!(out, "  Modes:         {modes} (first stream only)")
        }
    }

    /// Formats the shares of all packets that `counts` have.
    fn shares(&self, counts: impl Iterator<Item = (String, u64)>) -> String {
        let share = |count: u64| 100.0 * count as f64 / self.packets as f64;
        let shares = counts.map(|(kind, count)| format!("{kind} {:.1}%", share(count)));
        shares.collect::<Vec<_>>().join(", ")
    }
}

/// The number of comments with each problem.
#[derive(Debug, Default)]
struct CommentProblems {
    without_value: u64,
    invalid_fields: u64,
    invalid_texts: u64,
    invalid_pictures: u64,
    wrong_sizes: u64,
}

impl CommentProblems {
    fn write_comment(&mut self, comment: &[u8], out: &mut impl Write) -> io::Result<()> {
        let Some(end) = comment.iter().position(|&byte| byte == b'=') else {
            self.without_value += 1;
            return writeln!(out, "    {}", short_text(comment));
        };
        let (field, value) = comment.split_at(end);
        let value = value.strip_prefix(b"=").unwrap_or_default();
        let is_valid = field.iter().all(|byte| matches!(byte, b' '..=b'}'));
        self.invalid_fields += u64::from(!is_valid);
        self.invalid_texts += u64::from(str::from_utf8(value).is_err());
        let text = if field.eq_ignore_ascii_case(Picture::KEY) {
            self.picture_text(value)
        } else {
            short_text(value)
        };
        writeln!(out, "    {}: {text}", short_text(field))
    }

    fn picture_text(&mut self, value: &[u8]) -> String {
        let block = decode_base64(value).unwrap_or_default();
        let Some(picture) = Picture::decode(&block) else {
            self.invalid_pictures += 1;
            return short_text(value);
        };
        self.wrong_sizes += u64::from(picture.has_wrong_size);
        let Size {
            width,
            height,
            depth,
            colors,
        } = picture.size;
        let mut parts = vec![format!("type {}", picture.kind)];
        if !picture.mime_type.is_empty() {
            parts.push(short_text(picture.mime_type));
        }
        if width > 0 {
            parts.push(format!("{width}x{height}"));
            parts.push(format!("{depth} bits"));
        }
        if colors > 0 {
            parts.push(format!("{colors} colors"));
        }
        parts.push(if picture.is_address() {
            short_text(picture.data)
        } else {
            format!("{} bytes", picture.data.len())
        });
        if !picture.description.is_empty() {
            parts.push(short_text(picture.description));
        }
        parts.join(", ")
    }
}

/// Converts text for the terminal, or only its length if it is long.
pub(crate) fn short_text(text: &[u8]) -> String {
    if text.len() > MAX_VALUE_LEN {
        format!("{} bytes", text.len())
    } else {
        terminal_text(text)
    }
}

/// Returns the samples of a packet at 48 kHz, 0 if its first bytes are invalid.
// Upstream C: opusfile/src/opusfile.c:op_get_packet_duration
fn packet_samples(packet: &[u8]) -> u64 {
    count_samples(packet, SampleRate::Hz48000).unwrap_or(0) as u64
}

fn duration_text(samples: u64) -> String {
    let millis = samples.saturating_add(24) / 48;
    let (minutes, seconds) = (millis / 60_000, millis % 60_000 / 1000);
    let millis = millis % 1000;
    format!("{minutes}:{seconds:02}.{millis:03} ({samples} samples at 48 kHz)")
}

fn millis(samples: u64) -> f64 {
    samples as f64 / 48.0
}

fn mode_text(mode: Mode) -> &'static str {
    match mode {
        Mode::SilkOnly => "SILK",
        Mode::Hybrid => "hybrid",
        Mode::CeltOnly => "CELT",
    }
}

fn bandwidth_text(bandwidth: Bandwidth) -> &'static str {
    match bandwidth {
        Bandwidth::Narrowband => "narrowband",
        Bandwidth::Mediumband => "mediumband",
        Bandwidth::Wideband => "wideband",
        Bandwidth::Superwideband => "superwideband",
        Bandwidth::Fullband => "fullband",
    }
}
