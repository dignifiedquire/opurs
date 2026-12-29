//! Medians and their uncertainty.

use std::iter;

use crate::random::Random;

const RESAMPLES: usize = 2000;

/// A result of all rounds, with its 95 percent range.
///
/// The range covers the differences between the rounds. [`widen`](Self::widen) adds the difference
/// between two sessions, as far as the controls show it. Other machines, other audio and the
/// position of the codec's state on the heap are not covered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Estimate {
    pub(crate) value: f64,
    pub(crate) low: f64,
    pub(crate) high: f64,
}

impl Estimate {
    /// Computes the median of the rounds, or `None` without rounds.
    pub(crate) fn median(rounds: &[u64]) -> Option<Self> {
        Self::new(|median| median(rounds))
    }

    /// Divides the median of some rounds by the median of others, or returns `None` if there are
    /// no rounds.
    pub(crate) fn ratio(dividend: &[u64], divisor: &[u64]) -> Option<Self> {
        Self::new(|median| Some(median(dividend)? / median(divisor)?))
    }

    /// Computes a result from the medians of rounds.
    ///
    /// The range is a percentile bootstrap: in place of a median, `compute` gets the median of as
    /// many rounds as there are, drawn with replacement. This repeats with a fixed seed.
    fn new(compute: impl Fn(&mut dyn FnMut(&[u64]) -> Option<f64>) -> Option<f64>) -> Option<Self> {
        let mut random = Random::new(1);
        let mut draw = |rounds: &[u64]| {
            let drawn = iter::repeat_with(|| random.choose(rounds).copied());
            median(drawn.take(rounds.len()).flatten())
        };
        let mut resampled = iter::repeat_with(|| compute(&mut draw))
            .take(RESAMPLES)
            .collect::<Option<Vec<f64>>>()?;
        resampled.sort_by(f64::total_cmp);
        let outside = RESAMPLES / 40;
        Some(Self {
            value: compute(&mut |rounds| median(rounds.iter().copied()))?,
            low: *resampled.get(outside)?,
            high: *resampled.get(RESAMPLES - 1 - outside)?,
        })
    }

    /// Widens the range by `factor`, the difference between the speeds of two sessions.
    pub(crate) fn widen(self, factor: f64) -> Self {
        Self {
            low: self.low / factor,
            high: self.high * factor,
            ..self
        }
    }

    /// Converts the value and its range.
    pub(crate) fn map(self, convert: impl Fn(f64) -> f64) -> Self {
        Self {
            value: convert(self.value),
            low: convert(self.low),
            high: convert(self.high),
        }
    }
}

pub(crate) fn median(values: impl IntoIterator<Item = u64>) -> Option<f64> {
    let mut values: Vec<u64> = values.into_iter().collect();
    values.sort_unstable();
    let upper = *values.get(values.len() / 2)?;
    let lower = *values.get((values.len() - 1) / 2)?;
    Some((lower as f64 + upper as f64) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_is_the_middle_value() {
        assert_eq!(median([]), None);
        assert_eq!(median([9, 1, 4]), Some(4.0));
        assert_eq!(median([10, 1, 4, 7]), Some(5.5));
    }

    #[test]
    fn estimate_of_a_median_has_its_range() {
        // A draw from two rounds gives 1, 2 and 3, with chances of 25, 50 and 25 percent.
        let time = Estimate::median(&[1, 3]).unwrap();
        assert_eq!((time.low, time.value, time.high), (1.0, 2.0, 3.0));
        assert_eq!(Estimate::median(&[]), None);
    }

    #[test]
    fn ratio_divides_the_medians() {
        // The medians are 30 and 40. The median of the ratios of the rounds would be 0.5.
        let ratio = Estimate::ratio(&[10, 30, 90], &[40, 60, 20]).unwrap();
        assert_eq!(ratio.value, 0.75);
        assert_eq!(Estimate::ratio(&[], &[1]), None);
        assert_eq!(Estimate::ratio(&[1], &[]), None);
    }

    #[test]
    fn ratio_takes_unequal_numbers_of_rounds() {
        let ratio = Estimate::ratio(&[3; 8], &[4; 16]).unwrap();
        assert_eq!((ratio.low, ratio.value, ratio.high), (0.75, 0.75, 0.75));
    }

    #[test]
    fn range_spans_every_draw_that_is_likely_enough() {
        // Two draws from two rounds give 1/2, 2/2 and 3/2, with chances of 25, 50 and 25 percent.
        let ratio = Estimate::ratio(&[1, 3], &[2, 2]).unwrap();
        assert_eq!((ratio.low, ratio.value, ratio.high), (0.5, 1.0, 1.5));
    }

    #[test]
    fn range_treats_the_rounds_of_both_builds_as_independent() {
        // Each median is 1 or 3 with a chance of 25 percent, so 1/3 and 3/1 have 6 percent each.
        // Draws of the same rounds for both would always give 1.
        let ratio = Estimate::ratio(&[1, 3], &[1, 3]).unwrap();
        assert_eq!((ratio.low, ratio.value, ratio.high), (1.0 / 3.0, 1.0, 3.0));
    }

    #[test]
    fn range_leaves_out_the_rarest_draws_at_each_end() {
        // The median of a draw is 1 or 9 if at least half of its rounds are. With 2 of 9 rounds
        // that has a chance of 3.0 percent, and with 3 of 13 rounds 1.6 percent.
        let range = |rare: usize, rounds: usize| {
            let ends = [1, 9].map(|value| {
                let values = [vec![value; rare], vec![3; rounds - rare]].concat();
                let ratio = Estimate::ratio(&values, &[3]).unwrap();
                assert_eq!(ratio.value, 1.0);
                (ratio.low, ratio.high)
            });
            (ends[0].0, ends[1].1)
        };
        assert_eq!(range(2, 9), (1.0 / 3.0, 3.0));
        assert_eq!(range(3, 13), (1.0, 1.0));
    }
}
