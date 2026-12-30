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
    reader::{AudioPage, Event, Link, Reader},
    terminal_text,
};

/// Values above this length, such as pictures, appear only as their length.
const MAX_VALUE_LEN: usize = 1000;

/// Writes a report on all Opus streams in `input` and returns the number of problems.
pub(crate) fn info(input: impl Read, out: &mut impl Write) -> Result<u64, Error> {
    let mut reader = Reader::new(input);
    let mut summary: Option<Summary> = None;
    let (mut streams, mut problems) = (0u64, 0);
    loop {
        let event = reader.next_event();
        if let Ok(Some(Event::Audio(page))) = &event {
            if let Some(summary) = &mut summary {
                summary.add(page);
            }
            continue;
        }
        // The stream before a broken one is still shown.
        if let Some(summary) = summary.take() {
            streams += 1;
            writeln!(out, "Stream {streams}").map_err(Error::Write)?;
            problems += summary.write(out).map_err(Error::Write)?;
        }
        match event? {
            Some(Event::Link(link)) => summary = Some(Summary::new(link)),
            _ => break,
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
    let pages = reader.pages();
    if reader.other_streams() > 0 {
        writeln!(out, "Other streams:   {}", reader.other_streams())?;
    }
    if reader.lost_pages() > 0 {
        writeln!(
            out,
            "Problem:         pages of a stream without a start ({})",
            reader.lost_pages()
        )?;
    }
    if pages.skipped_bytes() > 0 {
        let (skipped, total) = (pages.skipped_bytes(), pages.total_bytes());
        writeln!(
            out,
            "Problem:         bytes outside of intact pages ({skipped} of {total})"
        )?;
    }
    Ok(reader.lost_pages() + u64::from(pages.skipped_bytes() > 0))
}

/// The packets of a single stream.
#[derive(Debug)]
struct Summary {
    link: Link,
    pages: u64,
    packets: u64,
    bytes: u64,
    min_len: usize,
    max_len: usize,
    /// The number of packets for each duration in samples at 48 kHz.
    durations: BTreeMap<usize, u64>,
    modes: BTreeMap<(&'static str, &'static str), u64>,
    /// The samples up to here, without those that the last page cuts off.
    samples: u64,
    /// The position at the end of the last page.
    granule: Option<u64>,
    gaps: u64,
    invalid_packets: u64,
    wrong_positions: u64,
    has_end: bool,
}

impl Summary {
    fn new(link: Link) -> Self {
        Self {
            link,
            pages: 0,
            packets: 0,
            bytes: 0,
            min_len: usize::MAX,
            max_len: 0,
            durations: BTreeMap::new(),
            modes: BTreeMap::new(),
            samples: 0,
            granule: None,
            gaps: 0,
            invalid_packets: 0,
            wrong_positions: 0,
            has_end: false,
        }
    }

    fn add(&mut self, page: &AudioPage) {
        self.pages += 1;
        self.gaps += u64::from(page.has_gap);
        self.has_end = page.is_last;
        let invalid_packets = self.invalid_packets;
        let samples = page
            .packets
            .iter()
            .map(|packet| self.add_packet(packet))
            .sum();
        if page.packets.is_empty() {
            return;
        }
        let is_complete = !page.has_gap && self.invalid_packets == invalid_packets;
        let kept = self.advance(page, samples, is_complete);
        self.samples += kept;
    }

    /// Counts a packet and returns its samples at 48 kHz.
    fn add_packet(&mut self, packet: &[u8]) -> u64 {
        self.packets += 1;
        self.bytes += packet.len() as u64;
        self.min_len = self.min_len.min(packet.len());
        self.max_len = self.max_len.max(packet.len());
        let samples = count_samples(packet, SampleRate::Hz48000).unwrap_or(0);
        // The first stream of several has a framing of its own, so only its first byte is read. A
        // packet with this byte and the frame count 1 is always valid.
        let toc = [packet.first().copied().unwrap_or_default() & !3];
        let packet = if self.link.head.streams == 1 {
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
        samples as u64
    }

    /// Moves to the end of `page` and returns how many of its `samples` a player keeps.
    // Upstream C: opusfile/src/opusfile.c:op_fetch_and_process_page
    fn advance(&mut self, page: &AudioPage, samples: u64, is_complete: bool) -> u64 {
        let Some(end) = page.granule else {
            self.wrong_positions += 1;
            self.granule = self.granule.map(|start| start.saturating_add(samples));
            return samples;
        };
        // A stream can start later than 0, for example the recording of a live stream.
        let start = self
            .granule
            .replace(end)
            .unwrap_or_else(|| end.saturating_sub(samples));
        if !is_complete {
            return samples;
        }
        let kept = if page.is_last {
            samples.min(end.saturating_sub(start))
        } else {
            samples
        };
        self.wrong_positions += u64::from(start.checked_add(kept) != Some(end));
        kept
    }

    /// Writes the report and returns the number of problems.
    fn write(&self, out: &mut impl Write) -> io::Result<u64> {
        let Link { serial, head, tags } = &self.link;
        writeln!(out, "  Serial number: {serial:#010x}")?;
        writeln!(
            out,
            "  Channels:      {} (family {}, streams {}, coupled {})",
            head.channels, head.family, head.streams, head.coupled_streams
        )?;
        match head.input_rate {
            0 => writeln!(out, "  Original rate: unknown")?,
            rate => writeln!(out, "  Original rate: {rate} Hz")?,
        }
        writeln!(out, "  Pre-skip:      {} samples", head.pre_skip)?;
        writeln!(out, "  Gain:          {} dB", f64::from(head.gain) / 256.0)?;
        self.write_packets(out)?;
        writeln!(out, "  Written by:    {}", terminal_text(tags.vendor()))?;
        writeln!(out, "  Tags:          {} bytes", tags.packet_len())?;
        for comment in tags.comments() {
            let end = comment.iter().position(|&byte| byte == b'=');
            let (name, value) = comment.split_at(end.unwrap_or(comment.len()));
            let value = value.strip_prefix(b"=").unwrap_or_default();
            if value.len() > MAX_VALUE_LEN {
                writeln!(out, "    {}: {} bytes", terminal_text(name), value.len())?;
            } else {
                writeln!(out, "    {}: {}", terminal_text(name), terminal_text(value))?;
            }
        }
        let problems = [
            (self.gaps, "pages after missing packets"),
            (self.invalid_packets, "invalid packets"),
            (self.wrong_positions, "pages with a wrong position"),
            (u64::from(!self.has_end), "end of the stream is missing"),
        ];
        for (count, problem) in problems.iter().filter(|(count, _)| *count > 0) {
            writeln!(out, "  Problem:       {problem} ({count})")?;
        }
        Ok(problems.iter().map(|(count, _)| count).sum())
    }

    fn write_packets(&self, out: &mut impl Write) -> io::Result<()> {
        let samples = self.samples.saturating_sub(self.link.head.pre_skip.into());
        let millis = (samples + 24) / 48;
        let (minutes, seconds) = (millis / 60_000, millis % 60_000 / 1000);
        let millis = millis % 1000;
        writeln!(
            out,
            "  Duration:      {minutes}:{seconds:02}.{millis:03} ({samples} samples at 48 kHz)"
        )?;
        if samples > 0 {
            let kbps = self.bytes as f64 * 8.0 * 48.0 / samples as f64;
            writeln!(out, "  Bitrate:       {kbps:.1} kb/s")?;
        }
        if self.packets == 0 {
            return writeln!(out, "  Packets:       0");
        }
        let Self {
            packets,
            pages,
            min_len,
            max_len,
            ..
        } = self;
        writeln!(
            out,
            "  Packets:       {packets} on {pages} pages, {min_len} to {max_len} bytes"
        )?;
        if self.modes.is_empty() {
            return Ok(());
        }
        let durations = self.durations.iter();
        let durations =
            durations.map(|(&samples, &count)| (format!("{} ms", samples as f64 / 48.0), count));
        writeln!(out, "  Durations:     {}", self.shares(durations))?;
        let modes = self.modes.iter();
        let modes =
            modes.map(|(&(mode, bandwidth), &count)| (format!("{mode} {bandwidth}"), count));
        let modes = self.shares(modes);
        if self.link.head.streams == 1 {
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
