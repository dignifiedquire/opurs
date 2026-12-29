//! The files with the measured runs.

use std::{
    collections::{HashMap, HashSet},
    fmt, fs,
    path::Path,
};

use crate::{
    error::{Error, Problem},
    plan::{Build, Case, ORDERS, Platform},
    statistics::median,
};

const COLUMNS: &str = "round,build,case,passes,input,nanoseconds,cycles,instructions,output";
/// The highest factor between the medians of a control in two files.
const MAX_DRIFT: f64 = 1.01;

/// The runs of a build, and lines that describe how they were made.
///
/// The file of opurs has all its builds. Every file also has the runs of the controls. A round is
/// measured as a whole, so its controls ran in the same session as its other runs.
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
                if data.setting(key).is_ok() {
                    return Err(Error::RepeatedHeader {
                        file: file.to_owned(),
                        key: key.to_owned(),
                    });
                }
                data.setup.push((key.to_owned(), value.to_owned()));
            } else if line.starts_with("round,") {
                if line != COLUMNS {
                    return Err(Error::Columns {
                        file: file.to_owned(),
                        columns: line.to_owned(),
                        expected: COLUMNS,
                    });
                }
            } else {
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

    pub(crate) fn setting(&self, key: &str) -> Result<&str, Error> {
        let line = self.setup.iter().find(|(other, _)| other == key);
        let value = line.map(|(_, value)| value.as_str());
        value.ok_or_else(|| Error::Header {
            file: self.file.clone(),
            key: key.to_owned(),
        })
    }

    pub(crate) fn platform(&self) -> Result<Platform, Error> {
        Platform::new(self.setting("target")?)
    }

    /// Checks that new runs have the setup of the file.
    pub(crate) fn check_setup(&self, new: &[(String, String)]) -> Result<(), Error> {
        for (key, new) in new {
            let old = self.setting(key).unwrap_or_default();
            if old != new {
                return Err(Error::OtherSetup {
                    file: self.file.clone(),
                    key: key.clone(),
                    old: old.to_owned(),
                    new: new.clone(),
                });
            }
        }
        Ok(())
    }

    pub(crate) fn runs_of(&self, build: &str, case: &str) -> impl Iterator<Item = &Run> {
        let is_same = move |run: &&Run| run.build == build && run.case == case;
        self.runs.iter().filter(is_same)
    }

    pub(crate) fn has_round(&self, round: u32) -> bool {
        self.runs.iter().any(|run| run.round == round)
    }

    /// Adds the runs of a round, except for those of other files.
    pub(crate) fn add(&mut self, platform: Platform, round: &[Run]) {
        let plan: Vec<_> = self.plan(platform).collect();
        let is_planned = |run: &&Run| plan.iter().any(|(build, case)| run.is(build, case));
        self.runs.extend(round.iter().filter(is_planned).cloned());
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

    /// Checks that the rounds have all runs of the plan and no others, and that each run has the
    /// input and output of the other rounds.
    pub(crate) fn check_rows(&self) -> Result<(), Error> {
        let plan: Vec<_> = self.plan(self.platform()?).collect();
        let mut first = HashMap::new();
        let mut rows = HashSet::new();
        for run in &self.runs {
            let first = first.entry((&run.build, &run.case)).or_insert(run);
            let problem = if !plan.iter().any(|(build, case)| run.is(build, case)) {
                Problem::Unplanned
            } else if !rows.insert((run.round, run.build.as_str(), run.case.as_str())) {
                Problem::Repeated
            } else if run.input != first.input {
                Problem::ChangedInput
            } else if run.output != first.output {
                Problem::ChangedOutput
            } else {
                continue;
            };
            return Err(self.problem(run.round, &run.build, &run.case, problem));
        }
        for round in 0..self.rounds() {
            let mut plan = plan.iter();
            let is_missing = |(build, case): &&(&Build, &Case)| {
                !rows.contains(&(round, build.label, case.arguments))
            };
            if let Some((build, case)) = plan.find(is_missing) {
                return Err(self.problem(round, build.label, case.arguments, Problem::Missing));
            }
        }
        Ok(())
    }

    fn problem(&self, round: u32, build: &str, case: &str, problem: Problem) -> Error {
        Error::Run {
            file: self.file.clone(),
            round,
            build: build.to_owned(),
            case: case.to_owned(),
            problem,
        }
    }

    /// Checks the rows, and that the rounds use each function order equally often.
    pub(crate) fn check(&self) -> Result<(), Error> {
        self.check_rows()?;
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

    /// Returns the median of each control divided by its median in the file of opurs.
    ///
    /// Files from the same session have the same runs of the controls, so each ratio is 1.
    ///
    /// # Errors
    ///
    /// If the files have runs with other input or from other builds of a control, or if the
    /// medians of a control differ by more than 1 percent.
    pub(crate) fn compare_controls(&self, opurs: &Self) -> Result<Vec<f64>, Error> {
        let inputs: HashMap<_, _> = opurs.runs.iter().map(|r| (&r.case, &r.input)).collect();
        let is_other = |run: &&Run| inputs.get(&run.case) != Some(&&run.input);
        if let Some(run) = self.runs.iter().find(is_other) {
            return Err(Error::OtherInput {
                file: self.file.clone(),
                case: run.case.clone(),
            });
        }
        let controls = self.platform()?.controls();
        controls
            .map(|(build, case)| self.compare_control(opurs, build, case))
            .collect()
    }

    fn compare_control(&self, opurs: &Self, build: &Build, case: &Case) -> Result<f64, Error> {
        for fact in build.facts() {
            let key = build.setup_key(fact);
            if self.setting(&key)? != opurs.setting(&key)? {
                return Err(Error::OtherControl {
                    file: self.file.clone(),
                    key,
                });
            }
        }
        let median = |data: &Self| {
            let runs = data.runs_of(build.label, case.arguments);
            let median = median(runs.map(|run| run.nanoseconds));
            median.ok_or_else(|| data.problem(0, build.label, case.arguments, Problem::Missing))
        };
        let ratio = median(self)? / median(opurs)?;
        if drift(&[ratio]) > MAX_DRIFT {
            return Err(Error::Drift {
                file: self.file.clone(),
                build: build.label.to_owned(),
                case: case.arguments.to_owned(),
                percent: 100.0 * (drift(&[ratio]) - 1.0),
            });
        }
        Ok(ratio)
    }

    /// Returns the number of rounds, from the last one in the file.
    pub(crate) fn rounds(&self) -> u32 {
        self.runs.iter().map(|run| run.round + 1).max().unwrap_or(0)
    }

    /// Returns the builds and cases of each round.
    fn plan(&self, platform: Platform) -> impl Iterator<Item = (&'static Build, &'static Case)> {
        let plan = platform.plan();
        plan.filter(|(build, case)| build.is_in(&self.file, case))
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

/// Returns the largest factor between the speeds of the machine that the controls show.
pub(crate) fn drift(controls: &[f64]) -> f64 {
    let factors = controls.iter().map(|ratio| ratio.max(1.0 / ratio));
    factors.fold(1.0, f64::max)
}

/// Reads nanoseconds, cycles or instructions, or returns `None` if they are zero.
pub(crate) fn parse_count(text: &str) -> Option<u64> {
    text.parse().ok().filter(|count| *count > 0)
}

/// A single process of `codec_time`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Run {
    pub(crate) round: u32,
    pub(crate) build: String,
    pub(crate) case: String,
    pub(crate) passes: u32,
    /// A hash of the samples or packets for the codec.
    pub(crate) input: String,
    /// The wall-clock time of all passes.
    pub(crate) nanoseconds: u64,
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
            nanoseconds: parse_count(fields.next()?)?,
            cycles: parse_count(fields.next()?)?,
            instructions: parse_count(fields.next()?)?,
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
            nanoseconds,
            cycles,
            instructions,
            output,
        } = self;
        write!(
            f,
            "{round},{build},{case},{passes},{input},{nanoseconds},{cycles},{instructions},{output}"
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::plan::RELEASE_COMMIT;

    /// Returns complete rounds for i686. For 20 passes, opurs takes 30 ms for each second of audio,
    /// and C 40 ms. Both take the same cycles, so opurs runs at 3 GHz.
    pub(crate) fn setup_data(file: &str) -> Data {
        let lines = [
            ("target", "i686-unknown-linux-gnu"),
            ("cpu", "a CPU"),
            ("system", "Linux 1"),
            ("core", "2"),
            ("commit", "first"),
            ("rustc", "a compiler"),
            ("Chromium version", "libopus 1.6.1"),
            ("Chromium commit", RELEASE_COMMIT),
            ("Chromium compiler", "clang 1"),
            ("Chromium flags", "-O2"),
            ("Chromium libopus-sys/opus", "blob"),
            ("Chromium libopus-sys/build.rs", "blob"),
            ("Chromium scripts/shipped_flags.sh", "blob"),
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
            nanoseconds: if build.label == "opurs" {
                3_000_000_000
            } else {
                4_000_000_000
            },
            cycles: 9_000_000_000,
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
    fn compare_controls_rejects_a_changed_machine() {
        let opurs = setup_data("opurs");
        let compare = |case, milliseconds: u64| {
            let mut c = setup_data("chromium");
            for run in c.runs.iter_mut().filter(|run| run.case == case) {
                run.nanoseconds = milliseconds * 1_000_000;
            }
            c.compare_controls(&opurs)
        };
        let ratios = compare("encode voice32k 5", 4020).unwrap();
        assert_eq!(ratios, [1.0, 1.005, 1.0, 1.0]);
        assert_eq!(drift(&ratios), 1.005);
        assert_eq!(drift(&[1.0, 0.5, 1.5]), 2.0);
        for case in ["encode voice32k 5", "decode voice32k 0"] {
            for milliseconds in [3961, 4040] {
                compare(case, milliseconds).unwrap();
            }
            for milliseconds in [3960, 4041] {
                let result = compare(case, milliseconds);
                assert!(matches!(result, Err(Error::Drift { .. })), "{milliseconds}");
            }
        }
    }

    #[test]
    fn compare_controls_rejects_a_control_without_runs() {
        let complete = setup_data("opurs");
        let mut empty = complete.clone();
        empty
            .runs
            .retain(|run| run.case != "decode voice32k 0" || run.build == "opurs");
        for result in [
            empty.compare_controls(&complete),
            complete.compare_controls(&empty),
        ] {
            let Err(Error::Run { problem, case, .. }) = result else {
                panic!("{result:?}");
            };
            assert_eq!((problem, &*case), (Problem::Missing, "decode voice32k 0"));
        }
    }

    #[test]
    fn compare_controls_rejects_other_input() {
        let mut opurs = setup_data("opurs");
        for run in &mut opurs.runs {
            if run.case == "decode voice12k 0" {
                run.input = "other packets".into();
            }
        }
        let result = setup_data("chromium").compare_controls(&opurs);
        let Err(Error::OtherInput { file, case }) = result else {
            panic!("{result:?}");
        };
        assert_eq!((&*file, &*case), ("chromium", "decode voice12k 0"));
    }

    #[test]
    fn compare_controls_rejects_another_build_of_a_control() {
        for key in ["Chromium version", "Chromium compiler", "Chromium flags"] {
            let mut c = setup_data("chromium");
            change_setting(&mut c, key);
            let result = c.compare_controls(&setup_data("opurs"));
            assert!(matches!(result, Err(Error::OtherControl { .. })), "{key}");
        }
    }

    pub(crate) fn change_setting(data: &mut Data, key: &str) {
        let line = data.setup.iter_mut().find(|(other, _)| other == key);
        line.unwrap().1 = "other".into();
    }

    #[test]
    fn check_setup_rejects_every_change() {
        let data = setup_data("chromium");
        data.check_setup(&data.setup).unwrap();
        for key in ["commit", "system", "core", "Chromium compiler"] {
            let mut new = data.clone();
            change_setting(&mut new, key);
            let result = data.check_setup(&new.setup);
            assert!(matches!(result, Err(Error::OtherSetup { .. })), "{key}");
        }
        let new = [("Debian version".to_owned(), "libopus 1.6.1".to_owned())];
        let result = data.check_setup(&new);
        assert!(matches!(result, Err(Error::OtherSetup { .. })));
    }

    #[test]
    fn parse_rejects_a_second_line_for_a_setting() {
        let text = setup_data("opurs").to_string();
        let result = Data::parse("opurs", &format!("# commit: second\n{text}"));
        assert!(matches!(result, Err(Error::RepeatedHeader { .. })));
    }

    #[test]
    fn parse_rejects_a_file_without_times() {
        let text = setup_data("opurs").to_string();
        let result = Data::parse("opurs", &text.replace("nanoseconds,", ""));
        assert!(matches!(result, Err(Error::Columns { .. })));
    }

    #[test]
    fn parse_rejects_a_count_of_zero() {
        let run = |counts| Run::parse(&format!("0,opurs,encode voice12k 5,20,in,{counts},out"));
        assert!(run("1,1,1").is_some());
        for counts in ["0,1,1", "1,0,1", "1,1,0"] {
            assert_eq!(run(counts), None);
        }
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
