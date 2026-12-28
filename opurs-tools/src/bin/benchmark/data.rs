//! The file with the measured runs.

use std::{collections::HashMap, fmt, fs, path::Path};

use crate::{
    error::{Error, Problem},
    plan::Platform,
};

const COLUMNS: &str = "round,build,case,passes,cycles,instructions,output";

/// The runs of a platform, and lines that describe how they were made.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Data {
    pub(crate) setup: Vec<(String, String)>,
    /// Rounds that were measured again, with the reason.
    pub(crate) replaced: Vec<String>,
    pub(crate) runs: Vec<Run>,
}

/// A single process of `codec_cycles`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Run {
    pub(crate) round: u32,
    pub(crate) build: String,
    pub(crate) case: String,
    pub(crate) passes: u32,
    pub(crate) cycles: u64,
    pub(crate) instructions: u64,
    /// A hash of the packets or samples.
    pub(crate) output: String,
}

impl Data {
    pub(crate) fn read(path: &Path) -> Result<Self, Error> {
        let text = fs::read_to_string(path).map_err(Error::file(path))?;
        Self::parse(&text)
    }

    fn parse(text: &str) -> Result<Self, Error> {
        let mut data = Self::default();
        for (i, line) in text.lines().enumerate() {
            if let Some(reason) = line.strip_prefix("# replaced: ") {
                data.replaced.push(reason.to_owned());
            } else if let Some((key, value)) =
                line.strip_prefix("# ").and_then(|l| l.split_once(": "))
            {
                data.setup.push((key.to_owned(), value.to_owned()));
            } else if line != COLUMNS {
                let run = Run::parse(line).ok_or_else(|| Error::Row {
                    line: i + 1,
                    text: line.to_owned(),
                })?;
                data.runs.push(run);
            }
        }
        Ok(data)
    }

    pub(crate) fn write(&self, path: &Path) -> Result<(), Error> {
        let new = path.with_extension("new");
        fs::write(&new, self.to_string()).map_err(Error::file(&new))?;
        fs::rename(&new, path).map_err(Error::file(path))
    }

    pub(crate) fn setting(&self, key: &'static str) -> Result<&str, Error> {
        let value = self.setup.iter().find(|(k, _)| k == key);
        value
            .map(|(_, value)| value.as_str())
            .ok_or(Error::Header(key))
    }

    pub(crate) fn platform(&self) -> Result<Platform, Error> {
        Platform::new(self.setting("target")?)
    }

    /// Returns the cycles of a build in each round of a case.
    pub(crate) fn cycles(&self, build: &str, case: &str) -> Vec<u64> {
        let mut runs: Vec<&Run> = self.runs_of(build, case).collect();
        runs.sort_by_key(|run| run.round);
        runs.iter().map(|run| run.cycles).collect()
    }

    pub(crate) fn output(&self, build: &str, case: &str) -> Option<&str> {
        self.runs_of(build, case)
            .next()
            .map(|run| run.output.as_str())
    }

    fn runs_of(&self, build: &str, case: &str) -> impl Iterator<Item = &Run> {
        let is_same = move |run: &&Run| run.build == build && run.case == case;
        self.runs.iter().filter(is_same)
    }

    /// Checks that each round has every planned run once, and that no output changes.
    ///
    /// # Errors
    ///
    /// If a run is missing, repeated or not in the plan, or if a build has another output than in
    /// an earlier row.
    pub(crate) fn check(&self) -> Result<(), Error> {
        let platform = self.platform()?;
        let mut planned = HashMap::new();
        for round in 0..self.rounds() {
            for build in platform.builds() {
                for case in platform.cases().filter(|case| (build.covers)(case)) {
                    planned.insert((round, build.label, case.arguments), (case.passes, 0));
                }
            }
        }
        let mut outputs = HashMap::new();
        for run in &self.runs {
            let output = outputs
                .entry((&run.build, &run.case))
                .or_insert(&run.output);
            if *output != &run.output {
                return Err(run.error(Problem::ChangedOutput));
            }
            match planned.get_mut(&(run.round, run.build.as_str(), run.case.as_str())) {
                Some((passes, rows)) if *passes == run.passes => *rows += 1,
                _ => return Err(run.error(Problem::Unplanned)),
            }
        }
        let wrong = planned.iter().filter(|(_, (_, rows))| *rows != 1).min();
        wrong.map_or(Ok(()), |((round, build, case), (_, rows))| {
            Err(Error::Run {
                round: *round,
                build: (*build).to_owned(),
                case: (*case).to_owned(),
                problem: if *rows == 0 {
                    Problem::Missing
                } else {
                    Problem::Repeated
                },
            })
        })
    }

    /// Returns the number of rounds, from the last one in the file.
    pub(crate) fn rounds(&self) -> u32 {
        self.runs.iter().map(|run| run.round + 1).max().unwrap_or(0)
    }
}

impl fmt::Display for Data {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (key, value) in &self.setup {
            writeln!(f, "# {key}: {value}")?;
        }
        for reason in &self.replaced {
            writeln!(f, "# replaced: {reason}")?;
        }
        writeln!(f, "{COLUMNS}")?;
        self.runs.iter().try_for_each(|run| writeln!(f, "{run}"))
    }
}

impl Run {
    fn parse(line: &str) -> Option<Self> {
        let mut fields = line.split(',');
        let run = Self {
            round: fields.next()?.parse().ok()?,
            build: fields.next()?.to_owned(),
            case: fields.next()?.to_owned(),
            passes: fields.next()?.parse().ok()?,
            cycles: fields.next()?.parse().ok()?,
            instructions: fields.next()?.parse().ok()?,
            output: fields.next()?.to_owned(),
        };
        fields.next().is_none().then_some(run)
    }

    fn error(&self, problem: Problem) -> Error {
        Error::Run {
            round: self.round,
            build: self.build.clone(),
            case: self.case.clone(),
            problem,
        }
    }
}

impl fmt::Display for Run {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            round,
            build,
            case,
            passes,
            cycles,
            instructions,
            output,
        } = self;
        write!(
            f,
            "{round},{build},{case},{passes},{cycles},{instructions},{output}"
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::plan::ORDERS;

    /// Returns complete rounds for i686, where opurs takes 3 cycles for 4 of C.
    pub(crate) fn setup_data() -> Data {
        let mut data = Data {
            setup: vec![("target".into(), "i686-unknown-linux-gnu".into())],
            ..Data::default()
        };
        for round in 0..ORDERS {
            for build in Platform::I686.builds() {
                for case in Platform::I686.cases() {
                    data.runs.push(Run {
                        round,
                        build: build.label.into(),
                        case: case.arguments.into(),
                        passes: case.passes,
                        cycles: if build.label == "opurs" { 300 } else { 400 },
                        instructions: 1000,
                        output: format!("{} of {}", case.arguments, build.label),
                    });
                }
            }
        }
        data
    }

    fn problem(data: &Data) -> Problem {
        match data.check() {
            Err(Error::Run { problem, .. }) => problem,
            result => panic!("{result:?}"),
        }
    }

    #[test]
    fn text_keeps_everything() {
        let mut data = setup_data();
        data.replaced.push("round 1, a copy ran".into());
        assert_eq!(Data::parse(&data.to_string()).unwrap(), data);
    }

    #[test]
    fn check_accepts_complete_rounds() {
        setup_data().check().unwrap();
    }

    #[test]
    fn check_rejects_a_missing_row() {
        let mut data = setup_data();
        data.runs.remove(3);
        assert_eq!(problem(&data), Problem::Missing);
    }

    #[test]
    fn check_rejects_a_repeated_row() {
        let mut data = setup_data();
        data.runs.push(data.runs[3].clone());
        assert_eq!(problem(&data), Problem::Repeated);
    }

    #[test]
    fn check_rejects_a_changed_output() {
        let mut data = setup_data();
        data.runs.last_mut().unwrap().output = "other".into();
        assert_eq!(problem(&data), Problem::ChangedOutput);
    }

    #[test]
    fn check_rejects_runs_with_another_number_of_passes() {
        let mut data = setup_data();
        data.runs[3].passes += 1;
        assert_eq!(problem(&data), Problem::Unplanned);
    }
}
