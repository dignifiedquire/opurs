//! Finds the samples to play, RFC 7845 section 4.

use std::ops::Range;

use crate::{error::Error, reader::AudioPage};

/// The samples that the decoder needs after a gap, 80 ms.
const GAP_SKIP: u64 = 80 * 48;

/// The place in a link, in samples at 48 kHz.
#[derive(Debug)]
pub(crate) struct Position {
    pre_skip: u64,
    /// The start of the first packet, `None` before the first audio.
    start: Option<u64>,
    /// The end of the last page, `None` after a gap.
    end: Option<u64>,
    /// The samples to drop before the next one to play.
    skip: u64,
    /// The rest of this page, without the samples that are cut off at the end.
    rest: u64,
    /// The last position in a page header.
    last_granule: Option<u64>,
    gaps: u64,
}

impl Position {
    pub(crate) fn new(pre_skip: u16) -> Self {
        let pre_skip = pre_skip.into();
        Self {
            pre_skip,
            start: None,
            end: None,
            skip: pre_skip,
            rest: 0,
            last_granule: None,
            gaps: 0,
        }
    }

    /// Returns the number of gaps. A gap before the first audio does not count.
    pub(crate) fn gaps(&self) -> u64 {
        self.gaps
    }

    /// Goes to a page with packets of `samples` in total, and returns whether to decode them.
    ///
    /// # Errors
    ///
    /// If the first position of the link is missing or too small.
    // Upstream C: opusfile/src/opusfile.c:op_find_initial_pcm_offset, opusfile/src/opusfile.c:op_fetch_and_process_page
    pub(crate) fn start_page(&mut self, page: &AudioPage, samples: u64) -> Result<bool, Error> {
        if page.has_gap && self.start.is_some() {
            self.end = None;
            self.gaps += 1;
        }
        self.last_granule = page.granule.or(self.last_granule);
        if samples == 0 {
            return Ok(false);
        }
        let start_of_page = page
            .granule
            .and_then(|granule| granule.checked_sub(samples));
        let start = if let Some(start) = self.start {
            start
        } else {
            let is_cut = page.is_last && page.granule >= Some(self.pre_skip);
            let start = start_of_page.or(if is_cut { Some(0) } else { None });
            let start = start.ok_or(Error::Position)?;
            self.start = Some(start);
            self.end = Some(start);
            start
        };
        let end = if let Some(end) = self.end {
            end
        } else {
            // Nobody knows how much to cut off.
            if page.is_last {
                return Ok(false);
            }
            let end = start_of_page.unwrap_or(start);
            self.skip = match end.checked_sub(start) {
                Some(played) if played <= self.pre_skip.saturating_sub(GAP_SKIP) => {
                    self.pre_skip - played
                }
                _ => GAP_SKIP,
            };
            end
        };
        let granule = page.granule.unwrap_or_else(|| end.saturating_add(samples));
        self.rest = samples;
        if page.is_last {
            let Some(rest) = granule.checked_sub(end) else {
                return Ok(false);
            };
            self.rest = rest.min(samples);
        }
        self.end = Some(granule);
        Ok(true)
    }

    /// Returns the samples to play from the next packet.
    // Upstream C: opusfile/src/opusfile.c:op_read_native
    pub(crate) fn next_packet(&mut self, samples: u64) -> Range<u64> {
        let end = samples.min(self.rest);
        self.rest -= end;
        let start = end.min(self.skip);
        self.skip -= start;
        start..end
    }

    /// Drops the samples after a packet that could not be decoded, as after a gap.
    pub(crate) fn skip_after_loss(&mut self) {
        self.skip = self.skip.max(GAP_SKIP);
    }

    /// Returns whether the link ends before its first sample to play.
    // Upstream C: opusfile/src/opusfile.c:op_find_final_pcm_offset
    pub(crate) fn ends_too_early(&self) -> bool {
        let len = self.last_granule.zip(self.start);
        let len = len.map(|(end, start)| end.saturating_sub(start));
        len.is_some_and(|len| len < self.pre_skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(granule: Option<u64>) -> AudioPage {
        AudioPage {
            packets: Vec::new(),
            granule,
            is_last: false,
            has_gap: false,
            has_packet_end: true,
            len: 0,
        }
    }

    /// Returns the samples to drop on a page of 2000 samples behind a gap.
    fn skipped_after_gap(granule: Option<u64>) -> u64 {
        let mut position = Position::new(10_000);
        assert!(position.start_page(&page(Some(2000)), 2000).unwrap());
        assert_eq!(position.next_packet(2000), 2000..2000);
        let page = AudioPage {
            has_gap: true,
            ..page(granule)
        };
        assert!(position.start_page(&page, 2000).unwrap());
        assert_eq!(position.gaps(), 1);
        position.skip
    }

    #[test]
    fn a_gap_before_the_first_sample_to_play_only_costs_the_pre_skip() {
        assert_eq!(skipped_after_gap(Some(2000 + 6160)), 10_000 - 6160);
        assert_eq!(skipped_after_gap(Some(2000 + 6161)), GAP_SKIP);
        assert_eq!(skipped_after_gap(Some(1_000_000)), GAP_SKIP);
    }

    #[test]
    fn without_a_position_a_gap_counts_from_the_start() {
        assert_eq!(skipped_after_gap(None), 10_000);
    }

    #[test]
    fn the_last_position_counts_on_a_page_without_packets_too() {
        let mut position = Position::new(312);
        assert!(position.start_page(&page(Some(960)), 960).unwrap());
        assert!(!position.ends_too_early());
        assert!(!position.start_page(&page(Some(311)), 0).unwrap());
        assert!(position.ends_too_early());
    }

    #[test]
    fn a_missing_position_continues_from_the_last_page() {
        let mut position = Position::new(0);
        assert!(position.start_page(&page(Some(960)), 960).unwrap());
        assert_eq!(position.next_packet(960), 0..960);
        assert!(position.start_page(&page(None), 960).unwrap());
        assert_eq!(position.next_packet(960), 0..960);
        let last = AudioPage {
            is_last: true,
            ..page(Some(2000))
        };
        assert!(position.start_page(&last, 960).unwrap());
        assert_eq!(position.next_packet(960), 0..80);
        assert_eq!(position.next_packet(960), 0..0);
    }
}
