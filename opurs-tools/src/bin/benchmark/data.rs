//! The files with the measured runs.

use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    path::Path,
};

use crate::{
    error::{Error, Problem},
    plan::{Build, CONTROL, CONTROL_CASES, Case, OPURS_FILE, ORDERS, Platform},
    statistics::median,
};

const COLUMNS: &str = "round,build,case,passes,input,cycles,instructions,output";
/// The highest difference of the medians of a control.
///
/// Two medians of eight rounds on the same machine differ by up to 0.6 percent.
const MAX_DRIFT: f64 = 0.01;

/// The runs of a build, and lines that describe how they were made.
///
/// The file of opurs has all its builds. Every file also has the runs of the control.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Data {
    /// The file, without its extension.
    pub(crate) file: String,
    pub(crate) setup: Vec<(String, String)>,
    /// Rounds that were measured again, with the reason.
    pub(crate) replaced: Vec<String>,
    pub(crate) runs: Vec<Run>,
}

impl Data {
    pub(crate) fn read(path: &Path) -> Result<Self, Error> {
        let text = fs::read_to_string(path).map_err(Error::file(path))?;
        let file = path.file_stem().unwrap_or_default();
        Self::parse(&file.to_string_lossy(), &text)
    }

    fn parse(file: &str, text: &str) -> Result<Self, Error> {
        let mut data = Self {
            file: file.to_owned(),
            ..Self::default()
        };
        for (i, line) in text.lines().enumerate() {
            if let Some(reason) = line.strip_prefix("# replaced: ") {
                data.replaced.push(reason.to_owned());
            } else if let Some((key, value)) =
                line.strip_prefix("# ").and_then(|l| l.split_once(": "))
            {
                data.setup.push((key.to_owned(), value.to_owned()));
            } else if line != COLUMNS {
                let run = Run::parse(line).ok_or_else(|| Error::Row {
                    file: file.to_owned(),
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

    /// Returns the values of a line, joined if the runs were made in more than one way.
    pub(crate) fn setting(&self, key: &'static str) -> Result<String, Error> {
        let lines = self.setup.iter().filter(|(other, _)| other == key);
        let values: Vec<_> = lines.map(|(_, value)| value.as_str()).collect();
        if values.is_empty() {
            return Err(Error::Header {
                file: self.file.clone(),
                key,
            });
        }
        Ok(values.join(", "))
    }

    pub(crate) fn platform(&self) -> Result<Platform, Error> {
        Platform::new(&self.setting("target")?)
    }

    /// Compares the setup with that of new runs.
    ///
    /// Later runs of C may come from another commit or kernel, for example for a new case. The
    /// setup then lists both.
    ///
    /// # Errors
    ///
    /// If something else differs, or anything for opurs.
    pub(crate) fn merge_setup(&mut self, new: Vec<(String, String)>) -> Result<(), Error> {
        for (key, new) in new {
            let mut old = self.setup.iter().filter(|(other, _)| *other == key);
            if old.clone().any(|(_, old)| *old == new) {
                continue;
            }
            if self.file == OPURS_FILE || !matches!(key.as_str(), "commit" | "system") {
                return Err(Error::OtherSetup {
                    file: self.file.clone(),
                    old: old.next().map(|(_, old)| old.clone()).unwrap_or_default(),
                    key,
                    new,
                });
            }
            self.setup.push((key, new));
        }
        Ok(())
    }

    /// Returns the cycles of a build in each round of a case.
    pub(crate) fn cycles(&self, build: &str, case: &str) -> Vec<u64> {
        self.runs_of(build, case).map(|run| run.cycles).collect()
    }

    pub(crate) fn runs_of(&self, build: &str, case: &str) -> impl Iterator<Item = &Run> {
        let is_same = move |run: &&Run| run.build == build && run.case == case;
        self.runs.iter().filter(is_same)
    }

    /// Returns true if the plan has a run and the file does not.
    pub(crate) fn lacks(&self, round: u32, build: &Build, case: &Case) -> bool {
        let mut runs = self.runs_of(build.label, case.arguments);
        build.is_in(&self.file, case) && runs.all(|run| run.round != round)
    }

    /// Adds the runs missing in the file.
    pub(crate) fn add(&mut self, platform: Platform, runs: &[Run]) {
        let is_missing = |run: &&Run| {
            let mut plan = self.plan(platform);
            plan.any(|(build, case)| run.is(build, case) && self.lacks(run.round, build, case))
        };
        let missing: Vec<_> = runs.iter().filter(is_missing).cloned().collect();
        self.runs.extend(missing);
        self.runs.sort_by_key(|run| run.round);
    }

    /// Removes a round, to measure it again.
    pub(crate) fn remove_round(&mut self, round: u32, reason: &str) -> Result<(), Error> {
        if round >= self.rounds() {
            return Err(Error::NoRound {
                file: self.file.clone(),
                round,
            });
        }
        self.runs.retain(|run| run.round != round);
        self.replaced.push(format!("round {round}: {reason}"));
        Ok(())
    }

    /// Removes runs outside of the plan, or with other input than opurs.
    pub(crate) fn remove_stale(&mut self, platform: Platform, opurs: Option<&Self>) {
        let plan: Vec<_> = self.plan(platform).collect();
        self.runs.retain(|run| {
            let mut others = opurs.iter().flat_map(|opurs| &opurs.runs);
            let other = others.find(|other| other.case == run.case);
            let has_input = other.is_none_or(|other| other.input == run.input);
            has_input && plan.iter().any(|(build, case)| run.is(build, case))
        });
    }

    /// Checks the rows: each one is planned, exists once, and has the input and output of the
    /// other rounds.
    pub(crate) fn check_rows(&self) -> Result<(), Error> {
        let plan: Vec<_> = self.plan(self.platform()?).collect();
        let mut first = HashMap::new();
        let mut rows = HashSet::new();
        for run in &self.runs {
            let first = first.entry((&run.build, &run.case)).or_insert(run);
            let problem = if !plan.iter().any(|(build, case)| run.is(build, case)) {
                Problem::Unplanned
            } else if !rows.insert((run.round, &run.build, &run.case)) {
                Problem::Repeated
            } else if run.input != first.input {
                Problem::ChangedInput
            } else if run.output != first.output {
                Problem::ChangedOutput
            } else {
                continue;
            };
            return Err(Error::Run {
                file: self.file.clone(),
                round: run.round,
                build: run.build.clone(),
                case: run.case.clone(),
                problem,
            });
        }
        Ok(())
    }

    /// Checks the rows, and that every round is complete.
    ///
    /// # Errors
    ///
    /// Also if the rounds do not use each function order equally often.
    pub(crate) fn check(&self) -> Result<(), Error> {
        self.check_rows()?;
        for round in 0..self.rounds() {
            let mut plan = self.plan(self.platform()?);
            if let Some((build, case)) = plan.find(|(build, case)| self.lacks(round, build, case)) {
                return Err(Error::Run {
                    file: self.file.clone(),
                    round,
                    build: build.label.to_owned(),
                    case: case.arguments.to_owned(),
                    problem: Problem::Missing,
                });
            }
        }
        if !self.has_all_orders() {
            return Err(Error::Rounds {
                file: self.file.clone(),
                rounds: self.rounds(),
            });
        }
        Ok(())
    }

    /// Returns true if the rounds use each function order equally often.
    pub(crate) fn has_all_orders(&self) -> bool {
        self.rounds() > 0 && self.rounds().is_multiple_of(ORDERS)
    }

    /// Compares the runs of the control with those in another file.
    ///
    /// # Errors
    ///
    /// If the medians of a case differ by more than a percent.
    pub(crate) fn check_control(&self, opurs: &Self) -> Result<(), Error> {
        for case in CONTROL_CASES {
            let of = |data: &Self| median(data.cycles(CONTROL, case)).unwrap_or(f64::NAN);
            let drift = of(self) / of(opurs) - 1.0;
            if drift.is_nan() || drift.abs() > MAX_DRIFT {
                return Err(Error::Drift {
                    file: self.file.clone(),
                    case: case.to_owned(),
                    percent: 100.0 * drift.abs(),
                });
            }
        }
        Ok(())
    }

    /// Returns the number of rounds, from the last one in the file.
    pub(crate) fn rounds(&self) -> u32 {
        self.runs.iter().map(|run| run.round + 1).max().unwrap_or(0)
    }

    /// Returns the runs of each round.
    fn plan(&self, platform: Platform) -> impl Iterator<Item = (&'static Build, &'static Case)> {
        platform.cases().flat_map(move |case| {
            let builds = platform.builds().iter();
            builds
                .filter(|build| build.is_in(&self.file, case))
                .map(move |build| (build, case))
        })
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

/// A single process of `codec_cycles`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Run {
    pub(crate) round: u32,
    pub(crate) build: String,
    pub(crate) case: String,
    pub(crate) passes: u32,
    /// A hash of the samples or packets for the codec.
    pub(crate) input: String,
    pub(crate) cycles: u64,
    pub(crate) instructions: u64,
    /// A hash of the packets or samples from the codec.
    pub(crate) output: String,
}

impl Run {
    fn parse(line: &str) -> Option<Self> {
        let mut fields = line.split(',');
        let run = Self {
            round: fields.next()?.parse().ok()?,
            build: fields.next()?.to_owned(),
            case: fields.next()?.to_owned(),
            passes: fields.next()?.parse().ok()?,
            input: fields.next()?.to_owned(),
            cycles: fields.next()?.parse().ok()?,
            instructions: fields.next()?.parse().ok()?,
            output: fields.next()?.to_owned(),
        };
        fields.next().is_none().then_some(run)
    }

    fn is(&self, build: &Build, case: &Case) -> bool {
        self.build == build.label && self.case == case.arguments && self.passes == case.passes
    }
}

impl fmt::Display for Run {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            round,
            build,
            case,
            passes,
            input,
            cycles,
            instructions,
            output,
        } = self;
        write!(
            f,
            "{round},{build},{case},{passes},{input},{cycles},{instructions},{output}"
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::plan::RELEASE_TAG;

    /// Returns complete rounds for i686, where opurs takes 3 cycles for 4 of C.
    pub(crate) fn setup_data(file: &str) -> Data {
        let lines = [
            ("target", "i686-unknown-linux-gnu"),
            ("cpu", "a CPU"),
            ("system", "Linux 1"),
            ("core", "2"),
            ("commit", "first"),
            ("rustc", "a compiler"),
            ("version", "libopus 1.6.1"),
            ("tag", RELEASE_TAG),
            ("scripts/shipped_flags.sh", "blob"),
        ];
        let lines = lines.map(|(key, value)| (key.to_owned(), value.to_owned()));
        let mut data = Data {
            file: file.into(),
            setup: lines.into(),
            ..Data::default()
        };
        for round in 0..ORDERS {
            data.add(Platform::I686, &setup_round(round));
        }
        data
    }

    pub(crate) fn setup_round(round: u32) -> Vec<Run> {
        let run = |build: &Build, case: &Case| Run {
            round,
            build: build.label.into(),
            case: case.arguments.into(),
            passes: case.passes,
            input: format!("input of {}", case.arguments),
            cycles: if build.label == "opurs" { 3000 } else { 4000 },
            instructions: 10_000,
            output: format!("output of {} from {}", case.arguments, build.label),
        };
        let builds = Platform::I686.builds().iter();
        builds
            .flat_map(|build| Platform::I686.cases().map(move |case| run(build, case)))
            .collect()
    }

    fn problem(data: &Data) -> Problem {
        match data.check() {
            Err(Error::Run { problem, .. }) => problem,
            result => panic!("{result:?}"),
        }
    }

    #[test]
    fn text_keeps_everything() {
        let mut data = setup_data("opurs");
        data.replaced.push("round 1: a copy ran".into());
        assert_eq!(Data::parse("opurs", &data.to_string()).unwrap(), data);
    }

    #[test]
    fn check_accepts_complete_rounds() {
        setup_data("opurs").check().unwrap();
        setup_data("chromium").check().unwrap();
    }

    #[test]
    fn check_rejects_wrong_rows() {
        let data = setup_data("opurs");
        let last = data.runs.len() - 1;
        let problem = |change: fn(&mut Vec<Run>, usize)| {
            let mut data = data.clone();
            change(&mut data.runs, last);
            problem(&data)
        };
        assert_eq!(
            problem(|runs, last| drop(runs.remove(last))),
            Problem::Missing
        );
        assert_eq!(
            problem(|runs, last| runs.push(runs[last].clone())),
            Problem::Repeated
        );
        assert_eq!(
            problem(|runs, last| runs[last].output = "other".into()),
            Problem::ChangedOutput
        );
        assert_eq!(
            problem(|runs, last| runs[last].input = "other".into()),
            Problem::ChangedInput
        );
        assert_eq!(
            problem(|runs, last| runs[last].passes += 1),
            Problem::Unplanned
        );
    }

    #[test]
    fn check_rejects_unequal_use_of_the_function_orders() {
        let mut data = setup_data("opurs");
        for round in 0..ORDERS / 2 {
            data.add(Platform::I686, &setup_round(ORDERS + round));
        }
        assert!(matches!(
            data.check(),
            Err(Error::Rounds { rounds: 12, .. })
        ));
        data.runs.clear();
        assert!(matches!(data.check(), Err(Error::Rounds { rounds: 0, .. })));
    }

    #[test]
    fn check_control_rejects_a_changed_machine() {
        let opurs = setup_data("opurs");
        let with_control = |cycles| {
            let mut c = setup_data("chromium");
            for run in c.runs.iter_mut().filter(|run| run.case == CONTROL_CASES[1]) {
                run.cycles = cycles;
            }
            c
        };
        for cycles in [3961, 4039] {
            with_control(cycles).check_control(&opurs).unwrap();
        }
        for cycles in [3950, 4050] {
            let result = with_control(cycles).check_control(&opurs);
            assert!(matches!(result, Err(Error::Drift { .. })), "{cycles}");
        }
    }

    #[test]
    fn remove_stale_keeps_the_cases_with_the_input_of_opurs() {
        let mut opurs = setup_data("opurs");
        for run in &mut opurs.runs {
            if run.case == "decode voice12k 0" {
                run.input = "other packets".into();
            }
        }
        let old = setup_data("chromium");
        let mut c = old.clone();
        c.remove_stale(Platform::I686, Some(&opurs));
        let mut expected = old.clone();
        expected.runs.retain(|run| run.case != "decode voice12k 0");
        assert_eq!(c, expected);
    }

    #[test]
    fn add_fills_a_new_case_without_changing_other_rows() {
        let complete = setup_data("chromium");
        let mut data = complete.clone();
        data.runs.retain(|run| run.case != "encode music-cbr 5");
        let old = data.runs.clone();
        for round in 0..ORDERS {
            data.add(Platform::I686, &setup_round(round));
        }
        data.check().unwrap();
        data.runs.retain(|run| run.case != "encode music-cbr 5");
        assert_eq!(data.runs, old);
    }

    #[test]
    fn merge_setup_adds_a_commit_only_to_c() {
        let commit = vec![("commit".to_owned(), "second".to_owned())];
        let mut c = setup_data("chromium");
        c.merge_setup(commit.clone()).unwrap();
        assert_eq!(c.setting("commit").unwrap(), "first, second");
        let result = setup_data("opurs").merge_setup(commit);
        assert!(matches!(result, Err(Error::OtherSetup { .. })));
        let tag = vec![("tag".to_owned(), "other".to_owned())];
        assert!(matches!(c.merge_setup(tag), Err(Error::OtherSetup { .. })));
    }

    #[test]
    fn remove_round_keeps_the_reason() {
        let mut data = setup_data("opurs");
        data.remove_round(1, "a copy ran").unwrap();
        assert_eq!(problem(&data), Problem::Missing);
        data.add(Platform::I686, &setup_round(1));
        data.check().unwrap();
        assert_eq!(data.replaced, ["round 1: a copy ran"]);
        let result = data.remove_round(ORDERS, "");
        assert!(matches!(result, Err(Error::NoRound { .. })));
    }
}
