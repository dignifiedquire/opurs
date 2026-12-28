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
    /// The range is a percentile bootstrap: it draws as many rounds as there are, with
    /// replacement, computes the ratio of the medians, and repeats that with a fixed seed.
    pub(crate) fn new(rounds: &[(u64, u64)]) -> Option<Self> {
        let mut random = Random::new(1);
        let mut resampled = iter::repeat_with(|| {
            let drawn: Option<Vec<_>> = iter::repeat_with(|| random.choose(rounds).copied())
                .take(rounds.len())
                .collect();
            ratio_of_medians(&drawn?)
        })
        .take(RESAMPLES)
        .collect::<Option<Vec<f64>>>()?;
        resampled.sort_by(f64::total_cmp);
        let outside = RESAMPLES / 40;
        Some(Self {
            value: ratio_of_medians(rounds)?,
            low: *resampled.get(outside)?,
            high: *resampled.get(RESAMPLES - 1 - outside)?,
        })
    }
}

fn ratio_of_medians(rounds: &[(u64, u64)]) -> Option<f64> {
    let opurs = median(rounds.iter().map(|round| round.0))?;
    let c = median(rounds.iter().map(|round| round.1))?;
    Some(opurs / c)
}

fn median(values: impl IntoIterator<Item = u64>) -> Option<f64> {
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
        let rounds = [(10, 40), (30, 60), (90, 20)];
        assert_eq!(Ratio::new(&rounds).unwrap().value, 0.75);
        assert_eq!(Ratio::new(&[]), None);
    }

    #[test]
    fn range_is_empty_if_all_rounds_are_equal() {
        let ratio = Ratio::new(&[(3, 4); 8]).unwrap();
        assert_eq!((ratio.low, ratio.high), (0.75, 0.75));
    }

    #[test]
    fn range_spans_every_draw_that_is_likely_enough() {
        // Two draws from two rounds give 1/2, 2/2 and 3/2, with chances of 25, 50 and 25 percent.
        let ratio = Ratio::new(&[(1, 2), (3, 2)]).unwrap();
        assert_eq!((ratio.low, ratio.value, ratio.high), (0.5, 1.0, 1.5));
    }

    #[test]
    fn range_leaves_out_draws_that_are_too_rare() {
        // Nine of ten rounds are 1/2. Another median needs the tenth round in five or more of ten
        // draws, with a chance of 0.16 percent.
        let mut rounds = [(1, 2); 10];
        rounds[9] = (9, 2);
        let ratio = Ratio::new(&rounds).unwrap();
        assert_eq!((ratio.low, ratio.high), (0.5, 0.5));
    }
}
