//! Medians and their uncertainty.

use std::iter;

use crate::random::Random;

const RESAMPLES: usize = 2000;

/// The median of opurs divided by the median of C, with its 95 percent range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ratio {
    pub(crate) value: f64,
    pub(crate) low: f64,
    pub(crate) high: f64,
}

impl Ratio {
    /// Computes the ratio from the cycles of opurs and C in each round, or `None` without rounds.
    ///
    /// The range is a percentile bootstrap: it draws as many rounds of opurs and of C as there are,
    /// with replacement, computes the ratio of the medians, and repeats that with a fixed seed.
    pub(crate) fn new(opurs: &[u64], c: &[u64]) -> Option<Self> {
        let mut random = Random::new(1);
        let mut draw = |rounds: &[u64]| {
            let drawn = iter::repeat_with(|| random.choose(rounds).copied());
            median(drawn.take(rounds.len()).flatten())
        };
        let mut resampled = iter::repeat_with(|| Some(draw(opurs)? / draw(c)?))
            .take(RESAMPLES)
            .collect::<Option<Vec<f64>>>()?;
        resampled.sort_by(f64::total_cmp);
        let outside = RESAMPLES / 40;
        Some(Self {
            value: median(opurs.iter().copied())? / median(c.iter().copied())?,
            low: *resampled.get(outside)?,
            high: *resampled.get(RESAMPLES - 1 - outside)?,
        })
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
    fn ratio_divides_the_medians() {
        // The medians are 30 and 40. The median of the ratios of the rounds would be 0.5.
        let ratio = Ratio::new(&[10, 30, 90], &[40, 60, 20]).unwrap();
        assert_eq!(ratio.value, 0.75);
        assert_eq!(Ratio::new(&[], &[1]), None);
        assert_eq!(Ratio::new(&[1], &[]), None);
    }

    #[test]
    fn ratio_takes_unequal_numbers_of_rounds() {
        let ratio = Ratio::new(&[3; 8], &[4; 16]).unwrap();
        assert_eq!((ratio.low, ratio.value, ratio.high), (0.75, 0.75, 0.75));
    }

    #[test]
    fn range_spans_every_draw_that_is_likely_enough() {
        // Two draws from two rounds give 1/2, 2/2 and 3/2, with chances of 25, 50 and 25 percent.
        let ratio = Ratio::new(&[1, 3], &[2, 2]).unwrap();
        assert_eq!((ratio.low, ratio.value, ratio.high), (0.5, 1.0, 1.5));
    }

    #[test]
    fn range_treats_the_rounds_of_opurs_and_c_as_independent() {
        // Each median is 1 or 3 with a chance of 25 percent, so 1/3 and 3/1 have 6 percent each.
        // Draws of the same rounds for both would always give 1.
        let ratio = Ratio::new(&[1, 3], &[1, 3]).unwrap();
        assert_eq!((ratio.low, ratio.value, ratio.high), (1.0 / 3.0, 1.0, 3.0));
    }

    #[test]
    fn range_leaves_out_draws_that_are_too_rare() {
        // Nine of ten rounds are 1/2. Another median needs the tenth round in five or more of ten
        // draws, with a chance of 0.16 percent.
        let ratio = Ratio::new(&[1, 1, 1, 1, 1, 1, 1, 1, 1, 9], &[2; 10]).unwrap();
        assert_eq!((ratio.low, ratio.high), (0.5, 0.5));
    }
}
