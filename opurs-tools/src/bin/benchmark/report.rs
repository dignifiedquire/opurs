//! Turns runs into the tables of the document, and into a file with their ranges.

use std::{
    fs,
    path::{Path, PathBuf},
};

use clap::Args;

use crate::{
    build::{object, repository},
    data::{Data, Run, drift},
    error::Error,
    fetch::origin,
    measure::{RESULTS, path},
    plan::{
        Build, CASES, Case, Codec, DNN_CASES, Libopus, OPURS_FILE, Platform, RELEASE_COMMIT,
        SUMMARY_BUILD,
    },
    statistics::{Estimate, median},
};

const TABLE: &str = "<!-- table ";
const END: &str = "<!-- end of table -->";
/// The start of the file with the ranges.
const RANGES: &str = "\
# Ranges of the benchmarks

`benchmark report --write` writes this file from the runs in this folder. The brackets have the
95 percent range of each number in [BENCHMARKS.md](../../BENCHMARKS.md).
[DEVELOPMENT.md](../../DEVELOPMENT.md#benchmark) explains what the ranges cover.
";

#[derive(Args)]
pub(crate) struct Report {
    /// Folders of `benchmark measure`, one for each machine. The default is those of the document.
    folders: Vec<PathBuf>,
    /// Fails if the document has other tables, or the file with the ranges has other text.
    #[arg(long, conflicts_with = "write")]
    check: bool,
    /// Writes the tables into the document, and the file with the ranges.
    #[arg(long)]
    write: bool,
    #[arg(long, default_value = "BENCHMARKS.md")]
    document: PathBuf,
    /// File for the ranges.
    #[arg(long, default_value = "opurs-tools/benchmarks/ranges.md")]
    ranges: PathBuf,
}

impl Report {
    pub(crate) fn run(&self) -> Result<(), Error> {
        let mut folders = self.folders.clone();
        if folders.is_empty() {
            let platforms = [Platform::X86_64, Platform::Aarch64, Platform::I686];
            folders.extend(platforms.map(|platform| Path::new(RESULTS).join(platform.key())));
        }
        let mut machines = Vec::new();
        for folder in folders {
            let machine = Machine::read(&folder)?;
            let object = |revision: &str, path: &str| object(&repository()?, revision, path);
            for warning in machine.compare_sources(object)? {
                eprintln!("warning: {warning}");
            }
            machines.push(machine);
        }
        let tables = tables(&machines)?;
        let ranges = ranges(&machines)?;
        if !self.check && !self.write {
            for table in tables {
                println!("{}\n\n{}", table.key, table.text);
            }
            print!("{ranges}");
            return Ok(());
        }
        let old = fs::read_to_string(&self.document).map_err(Error::file(&self.document))?;
        let new = replace_tables(&old, &tables)?;
        if self.write {
            fs::write(&self.document, new).map_err(Error::file(&self.document))?;
            return fs::write(&self.ranges, ranges).map_err(Error::file(&self.ranges));
        }
        compare(&self.document, &old, &new)?;
        let old = fs::read_to_string(&self.ranges).map_err(Error::file(&self.ranges))?;
        compare(&self.ranges, &old, &ranges)
    }
}

/// The runs of a build of C, compared with the file of opurs.
struct Comparison {
    data: Data,
    /// The result of [`Data::compare_controls`].
    controls: Vec<f64>,
}

/// The checked runs of a machine.
struct Machine {
    platform: Platform,
    opurs: Data,
    c: Vec<Comparison>,
}

impl Machine {
    fn read(folder: &Path) -> Result<Self, Error> {
        let opurs = Data::read(&path(folder, OPURS_FILE))?;
        let files = opurs.platform()?.files().into_iter();
        let c = files
            .filter(|file| file != OPURS_FILE)
            .map(|file| {
                let path = path(folder, &file);
                if !path.exists() {
                    let step = "measure";
                    return Err(Error::Missing { path, step });
                }
                Data::read(&path)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Self::new(opurs, c)
    }

    /// Checks that opurs and each build of C can be compared.
    ///
    /// # Errors
    ///
    /// If a file is incomplete, or if C ran on another machine, with other input or from another
    /// package or release than in the plan.
    fn new(opurs: Data, c: Vec<Data>) -> Result<Self, Error> {
        let platform = opurs.platform()?;
        opurs.check()?;
        let mut comparisons = Vec::new();
        for data in c {
            data.check()?;
            for key in ["target", "cpu", "core"] {
                if data.setting(key)? != opurs.setting(key)? {
                    let file = data.file;
                    return Err(Error::OtherMachine { file, key });
                }
            }
            let controls = data.compare_controls(&opurs)?;
            comparisons.push(Comparison { data, controls });
        }
        let machine = Self {
            platform,
            opurs,
            c: comparisons,
        };
        for (build, c) in machine.c_builds() {
            let (fact, new) = match build.codec {
                Codec::Library(library) => ("package", origin(library).unwrap_or_default()),
                _ if build.program.libopus == Libopus::Release => ("commit", RELEASE_COMMIT),
                _ => continue,
            };
            let key = build.setup_key(fact);
            let old = c.data.setting(&key)?;
            if old != new {
                return Err(Error::OtherSource {
                    file: c.data.file.clone(),
                    old: old.to_owned(),
                    new: new.to_owned(),
                    key,
                });
            }
        }
        Ok(machine)
    }

    /// Returns a warning for each build of C from other sources than those of the repository.
    ///
    /// `object` returns the Git object of a path in a revision.
    fn compare_sources(
        &self,
        object: impl Fn(&str, &str) -> Result<String, Error>,
    ) -> Result<Vec<String>, Error> {
        let mut warnings = Vec::new();
        for (build, c) in self.c_builds() {
            if build.codec != Codec::Linked {
                continue;
            }
            let file = &c.data.file;
            let mut changed = Vec::new();
            for (revision, path) in build.program.libopus.sources() {
                let old = c.data.setting(&build.setup_key(path))?;
                match object(revision, path) {
                    Ok(new) if old == new => {}
                    Ok(_) => changed.push(path),
                    Err(_) => warnings.push(format!(
                        "this clone has no {revision}:{path} to compare with {file}.csv"
                    )),
                }
            }
            if !changed.is_empty() {
                warnings.push(format!(
                    "{file}.csv of {} has other sources than this clone: {}. If the clone is \
                     newer, run `benchmark build c --only {file}` and `benchmark measure c --only \
                     {file} --new`",
                    self.platform.key(),
                    changed.join(", "),
                ));
            }
        }
        Ok(warnings)
    }

    fn c_builds(&self) -> impl Iterator<Item = (&'static Build, &Comparison)> {
        let builds = self.platform.builds().iter();
        builds.filter_map(|build| {
            let c = self.c.iter().find(|c| c.data.file == build.file())?;
            Some((build, c))
        })
    }

    /// Returns the runs of opurs and C to compare.
    fn runs<'a>(
        &'a self,
        build: &'a Build,
        c: &'a Comparison,
        case: &'a Case,
    ) -> [impl Iterator<Item = &'a Run>; 2] {
        let opurs = self.platform.opurs(build, case);
        let opurs = opurs.map_or("", |opurs| opurs.label);
        [(&self.opurs, opurs), (&c.data, build.label)]
            .map(|(data, label)| data.runs_of(label, case.arguments))
    }

    /// Returns how many times as fast as a build of C opurs is, or `None` if the build does not
    /// have the case.
    fn speedup(&self, build: &Build, c: &Comparison, case: &Case) -> Option<Estimate> {
        let runs = self.runs(build, c, case);
        let times = runs.map(|runs| runs.map(|run| run.nanoseconds).collect::<Vec<_>>());
        let [opurs_times, c_times] = times;
        let speedup = Estimate::ratio(&c_times, &opurs_times)?;
        Some(speedup.widen(drift(&c.controls)))
    }

    /// Returns the nanoseconds of the runs. There are none if the build does not have the case.
    fn times(&self, build: &Build, case: &Case) -> Vec<u64> {
        let files = self.c.iter().map(|c| &c.data).chain([&self.opurs]);
        let files = files.filter(|data| data.file == build.file());
        let runs = files.flat_map(|data| data.runs_of(build.label, case.arguments));
        runs.map(|run| run.nanoseconds).collect()
    }

    /// Returns the cell of a build in the document: milliseconds for a second of audio.
    fn time(&self, build: &Build, case: &Case) -> Option<String> {
        let time = case.milliseconds(median(self.times(build, case))?);
        Some(format!("{time:.*}", decimals(time)))
    }

    /// Returns the cell of opurs in the document.
    fn opurs_time(&self, case: &Case) -> Option<String> {
        let mut builds = self.platform.opurs_builds();
        builds.find_map(|opurs| self.time(opurs, case))
    }

    /// Returns a table with a row for each file of C and a column for each control.
    fn controls(&self) -> String {
        let mut header = vec!["File".to_owned()];
        let controls = self.platform.controls();
        header.extend(controls.map(|(build, case)| format!("{}, {}", build.label, case.arguments)));
        let rows = self.c.iter().map(|c| {
            let ratios = c.controls.iter().map(|ratio| format!("{ratio:.4}"));
            [c.data.file.clone()].into_iter().chain(ratios).collect()
        });
        format_table(header, rows)
    }

    /// Returns a table with the time of opurs and of each build of C.
    ///
    /// With DNN cases, it has only the builds with DNN features.
    fn time_table(&self, cases: &'static [Case]) -> String {
        let cases: Vec<_> = self.platform.select(cases).collect();
        let is_dnn = cases.iter().any(|case| case.is_dnn());
        let builds = self.c_builds().map(|(build, _)| build);
        let builds = builds.filter(|build| !is_dnn || build.has_dnn_features());
        let builds: Vec<_> = builds.collect();
        let labels = [OPURS_FILE]
            .into_iter()
            .chain(builds.iter().map(|b| b.label));
        case_table(labels, cases, |case| {
            let c = builds.iter().map(|build| self.time(build, case));
            [self.opurs_time(case)].into_iter().chain(c).collect()
        })
    }

    /// Returns the median clock rate of the runs of opurs.
    fn clock_rate(&self) -> Option<String> {
        let is_opurs = |run: &&Run| {
            let mut builds = self.platform.opurs_builds();
            builds.any(|build| build.label == run.build)
        };
        let runs = self.opurs.runs.iter().filter(is_opurs);
        let megahertz = median(runs.map(|run| run.cycles * 1000 / run.nanoseconds))?;
        // On macOS the cycles are an estimate.
        let about = if self.platform == Platform::Aarch64 {
            "about "
        } else {
            ""
        };
        Some(format!("{about}{:.1} GHz", megahertz / 1000.0))
    }

    /// Returns the machine and a table with common cases, for opurs and a single build of C.
    fn summary(&self) -> Result<String, Error> {
        let header = vec![
            "Case".to_owned(),
            format!("{OPURS_FILE}, ms"),
            format!("{SUMMARY_BUILD}, ms"),
            "Times as fast".to_owned(),
        ];
        let mut builds = self.c_builds();
        let build = builds.find(|(build, _)| build.label == SUMMARY_BUILD);
        let (build, c) = build.ok_or_else(|| Error::NoBuild(SUMMARY_BUILD.to_owned()))?;
        let cases = self.platform.cases().filter(|case| case.is_in_summary());
        let rows = cases.filter_map(|case| {
            let speedup = self.speedup(build, c, case)?.value;
            Some(vec![
                case.title.to_owned(),
                self.opurs_time(case)?,
                self.time(build, case)?,
                format!("{speedup:.2}"),
            ])
        });
        let [cpu, system] = [self.opurs.setting("cpu")?, self.opurs.setting("system")?];
        let table = format_table(header, rows);
        let key = self.platform.key();
        let rate = self.clock_rate();
        let rate = rate.ok_or_else(|| Error::NoBuild(OPURS_FILE.to_owned()))?;
        Ok(format!("{key}, {cpu} at {rate}, {system}:\n\n{table}"))
    }

    /// Returns the times of all builds and the comparisons with C, with their ranges.
    fn ranges(&self) -> String {
        let builds = self.platform.builds();
        let labels = builds.iter().map(|build| build.label);
        let times = case_table(labels, self.platform.cases(), |case| {
            let times = builds.iter().map(|build| {
                let time = Estimate::median(&self.times(build, case))?;
                let time = time.map(|nanoseconds| case.milliseconds(nanoseconds));
                Some(format_range(time, decimals(time.value) + 1))
            });
            times.collect()
        });
        let c: Vec<_> = self.c_builds().collect();
        let labels = c.iter().map(|(build, _)| build.label);
        let speedups = case_table(labels, self.platform.cases(), |case| {
            let speedups = c.iter().map(|(build, c)| self.speedup(build, c, case));
            speedups
                .map(|speedup| Some(format_range(speedup?, 3)))
                .collect()
        });
        let sections = [
            ("Milliseconds to code one second of audio:", times),
            (
                "Times as fast as each build of C. opurs has the neural features of that build if \
                 they change the work:",
                speedups,
            ),
            (
                "Time of each control in the file of a build, divided by its time in `opurs.csv`:",
                self.controls(),
            ),
        ];
        let sections = sections.map(|(title, table)| format!("\n{title}\n\n{table}"));
        format!("\n## {}\n{}", self.platform.key(), sections.concat())
    }

    /// Returns a row for each file: how it was made, and which rounds were measured again.
    fn sources(&self) -> Result<Vec<Vec<String>>, Error> {
        let c = self.c_builds();
        let c = c.map(|(build, c)| {
            let version = c.data.setting(&build.setup_key("version"))?;
            let compiler = match build.codec {
                Codec::Library(_) => "shipped library",
                Codec::Opurs | Codec::Linked => c.data.setting(&build.setup_key("compiler"))?,
            };
            Ok((build.label, version, compiler, &c.data))
        });
        let opurs = [Ok((
            OPURS_FILE,
            "-",
            self.opurs.setting("rustc")?,
            &self.opurs,
        ))];
        let files = opurs.into_iter().chain(c);
        let row = files.map(|file: Result<_, Error>| {
            let (label, version, compiler, data) = file?;
            let again = if data.replaced.is_empty() {
                "none".to_owned()
            } else {
                data.replaced.join(", ")
            };
            Ok(vec![
                self.platform.key().to_owned(),
                label.to_owned(),
                version.to_owned(),
                compiler.to_owned(),
                data.setting("commit")?.to_owned(),
                data.rounds().to_string(),
                again,
            ])
        });
        row.collect()
    }
}

/// A table of the document, between `<!-- table KEY -->` and `<!-- end of table -->`.
struct Table {
    key: String,
    text: String,
}

fn tables(machines: &[Machine]) -> Result<Vec<Table>, Error> {
    let mut tables = Vec::new();
    let mut add = |key: String, text| tables.push(Table { key, text });
    for machine in machines {
        let key = machine.platform.key();
        // The runs of i686 are from the same machine as those of x86_64.
        if machine.platform != Platform::I686 {
            add(format!("{key} summary"), machine.summary()?);
        }
        add(key.to_owned(), machine.time_table(CASES));
        if machine.platform.select(DNN_CASES).next().is_some() {
            add(format!("{key} DNN"), machine.time_table(DNN_CASES));
        }
    }
    Ok(tables)
}

/// Returns the text of the file with the ranges.
fn ranges(machines: &[Machine]) -> Result<String, Error> {
    let header = [
        "Machine",
        "Build",
        "Version",
        "Compiler",
        "Measured with commit",
        "Rounds",
        "Rounds measured again",
    ];
    let sources = machines.iter().map(Machine::sources);
    let sources = sources.collect::<Result<Vec<_>, Error>>()?.concat();
    let sources = format_table(header.map(str::to_owned).into(), sources);
    let ranges = machines.iter().map(Machine::ranges).collect::<String>();
    Ok(format!("{RANGES}\n{sources}{ranges}"))
}

/// Returns a table with a row for each case and the columns `labels`.
fn case_table<'a>(
    labels: impl IntoIterator<Item = &'a str>,
    cases: impl IntoIterator<Item = &'static Case>,
    cells: impl Fn(&Case) -> Vec<Option<String>>,
) -> String {
    let header = ["Case", "Complexity"].into_iter().chain(labels);
    let header = header.map(str::to_owned).collect();
    let rows = cases.into_iter().map(|case| {
        let cells = cells(case).into_iter();
        let cells = cells.map(|cell| cell.unwrap_or_else(|| "-".to_owned()));
        let start = [case.title.to_owned(), case.complexity().to_owned()];
        start.into_iter().chain(cells).collect()
    });
    format_table(header, rows)
}

fn format_table(header: Vec<String>, rows: impl IntoIterator<Item = Vec<String>>) -> String {
    let line = vec!["---".to_owned(); header.len()];
    let rows = [header, line].into_iter().chain(rows);
    rows.map(|row| format!("| {} |\n", row.join(" | ")))
        .collect()
}

/// Returns the decimals to show three digits of a number.
fn decimals(value: f64) -> usize {
    match value {
        ..0.9995 => 3,
        ..9.995 => 2,
        ..99.95 => 1,
        _ => 0,
    }
}

fn format_range(estimate: Estimate, decimals: usize) -> String {
    let Estimate { value, low, high } = estimate;
    format!("{value:.decimals$} [{low:.decimals$}, {high:.decimals$}]")
}

/// Replaces the text between the marks of each table.
///
/// # Errors
///
/// If the document has no place for a table, or a place for an unknown table.
fn replace_tables(document: &str, tables: &[Table]) -> Result<String, Error> {
    let mut new = String::new();
    let mut places = Vec::new();
    let mut lines = document.lines();
    while let Some(line) = lines.next() {
        new.push_str(line);
        new.push('\n');
        let Some(key) = line
            .strip_prefix(TABLE)
            .and_then(|l| l.strip_suffix(" -->"))
        else {
            continue;
        };
        let table = tables.iter().find(|table| table.key == key);
        let table = table.ok_or_else(|| Error::UnknownTable(key.to_owned()))?;
        if !lines.any(|line| line == END) {
            return Err(Error::OpenTable(table.key.clone()));
        }
        new.extend(["\n", &table.text, "\n", END, "\n"]);
        places.push(key);
    }
    match tables
        .iter()
        .find(|table| !places.contains(&table.key.as_str()))
    {
        Some(table) => Err(Error::MissingTable(table.key.clone())),
        None => Ok(new),
    }
}

/// Compares the text of the file at `path` with that of the runs.
fn compare(path: &Path, old: &str, new: &str) -> Result<(), Error> {
    if old.lines().eq(new.lines()) {
        return Ok(());
    }
    let mut lines = old.lines().zip(new.lines());
    let (old, new) = lines.find(|(old, new)| old != new).unwrap_or_default();
    Err(Error::Stale {
        path: path.to_owned(),
        old: old.to_owned(),
        new: new.to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::tests::{change_setting, setup_data, setup_round},
        plan::ORDERS,
    };

    fn setup_machine() -> Machine {
        Machine::new(setup_data(OPURS_FILE), vec![setup_data("chromium")]).unwrap()
    }

    fn setup_tables() -> Vec<Table> {
        tables(&[setup_machine()]).unwrap()
    }

    fn setup_document() -> String {
        let places = setup_tables()
            .iter()
            .map(|table| format!("{TABLE}{} -->\n{END}\n", table.key))
            .collect::<String>();
        replace_tables(&places, &setup_tables()).unwrap()
    }

    fn text(tables: &[Table], key: &str) -> String {
        let table = tables.iter().find(|table| table.key == key);
        table.unwrap().text.clone()
    }

    #[test]
    fn tables_have_the_times_of_the_runs() {
        let summary = setup_machine().summary().unwrap();
        let table = text(&setup_tables(), "i686");
        for (text, row) in [
            (&summary, "i686, a CPU at 3.0 GHz, Linux 1:\n"),
            (&summary, "| Encode voice, 12 kbps | 30.0 | 40.0 | 1.33 |"),
            (&table, "| Encode voice, 12 kbps | 2 | 30.0 | 40.0 |"),
            // A pass costs a third, because the same time is for 60 passes in place of 20.
            (&table, "| Decode voice, 12 kbps | 0 | 10.0 | 13.3 |"),
        ] {
            assert!(text.contains(row), "{row}");
        }
    }

    #[test]
    fn clock_rate_is_the_median_of_opurs() {
        let mut machine = setup_machine();
        let runs = machine.opurs.runs.iter_mut();
        let runs = runs.filter(|run| run.build == OPURS_FILE);
        for run in runs.skip(1) {
            run.cycles = 12_000_000_000;
        }
        assert_eq!(machine.clock_rate().unwrap(), "4.0 GHz");
        machine.platform = Platform::Aarch64;
        assert_eq!(machine.clock_rate().unwrap(), "about 4.0 GHz");
    }

    #[test]
    fn ranges_have_the_times_and_the_origin_of_the_runs() {
        let ranges = ranges(&[setup_machine()]).unwrap();
        for row in [
            "| i686 | opurs | - | a compiler | first | 8 | none |",
            "| i686 | Chromium | libopus 1.6.1 | clang 1 | first | 8 | none |",
            "| Encode voice, 12 kbps | 2 | 30.00 [30.00, 30.00] | 40.00 [40.00, 40.00] |",
            "| Encode voice, 12 kbps | 2 | 1.333 [1.333, 1.333] |",
            "| chromium | 1.0000 | 1.0000 | 1.0000 | 1.0000 |",
        ] {
            assert!(ranges.contains(row), "{row}");
        }
    }

    #[test]
    fn times_have_three_digits() {
        let format = |time: f64| format!("{time:.*}", decimals(time));
        let texts = [0.1234, 1.234, 9.996, 12.34, 123.4].map(format);
        assert_eq!(texts, ["0.123", "1.23", "10.0", "12.3", "123"]);
    }

    #[test]
    fn opurs_has_the_output_of_upstream_on_x86_64() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/x86_64");
        let machine = Machine::read(&folder).unwrap();
        let mut builds = machine.c_builds();
        let (build, c) = builds.find(|(b, _)| b.label == "Upstream").unwrap();
        for case in machine.platform.cases().filter(|case| (build.covers)(case)) {
            let runs = machine.runs(build, c, case);
            let [opurs, c] = runs.map(|mut runs| &runs.next().unwrap().output);
            assert_eq!(opurs, c, "{}", case.arguments);
        }
    }

    #[test]
    fn ranges_have_the_reason_of_a_replaced_round() {
        let mut machine = setup_machine();
        machine.opurs.replaced.push("round 1: a copy ran".into());
        let ranges = ranges(&[machine]).unwrap();
        assert!(ranges.contains("| round 1: a copy ran |"));
    }

    #[test]
    fn opurs_and_c_may_have_unequal_numbers_of_rounds() {
        let mut opurs = setup_data(OPURS_FILE);
        for round in 0..ORDERS {
            opurs.add(Platform::I686, &setup_round(ORDERS + round));
        }
        let machine = Machine::new(opurs, vec![setup_data("chromium")]).unwrap();
        let ranges = ranges(&[machine]).unwrap();
        assert!(ranges.contains("| opurs | - | a compiler | first | 16 |"));
        assert!(ranges.contains("| Chromium | libopus 1.6.1 | clang 1 | first | 8 |"));
    }

    fn setup_changed(key: &str) -> Result<Machine, Error> {
        let mut c = setup_data("chromium");
        change_setting(&mut c, key);
        Machine::new(setup_data(OPURS_FILE), vec![c])
    }

    #[test]
    fn machine_accepts_c_from_another_commit_and_kernel() {
        setup_changed("commit").unwrap();
        setup_changed("system").unwrap();
    }

    #[test]
    fn machine_rejects_c_from_another_cpu_core_or_release() {
        let cpu = setup_changed("cpu");
        assert!(matches!(cpu, Err(Error::OtherMachine { key: "cpu", .. })));
        let core = setup_changed("core");
        assert!(matches!(core, Err(Error::OtherMachine { key: "core", .. })));
        let commit = setup_changed("Chromium commit");
        assert!(matches!(commit, Err(Error::OtherSource { .. })));
    }

    #[test]
    fn machine_rejects_an_incomplete_file() {
        let incomplete = |file: &str, round| {
            let mut data = setup_data(file);
            data.runs.retain(|run| run.round != round);
            data
        };
        for round in [1, ORDERS - 1] {
            let opurs = incomplete(OPURS_FILE, round);
            let c = incomplete("chromium", round);
            assert!(Machine::new(opurs, vec![setup_data("chromium")]).is_err());
            assert!(Machine::new(setup_data(OPURS_FILE), vec![c]).is_err());
        }
    }

    #[test]
    fn range_covers_the_speed_of_the_machine_in_another_session() {
        let scale = |data: &mut Data, build: &str, parts: [u64; 8]| {
            for run in data.runs.iter_mut().filter(|run| run.build == build) {
                run.nanoseconds = run.nanoseconds * parts[run.round as usize] / 1000;
            }
        };
        let rounds = [1000, 1001, 999, 1002, 1000, 998, 1001, 999];
        let speedups = |factor: u64| {
            let [mut opurs, mut c] = [OPURS_FILE, "chromium"].map(setup_data);
            scale(&mut opurs, "Chromium", rounds);
            scale(&mut opurs, OPURS_FILE, rounds);
            scale(&mut c, "Chromium", rounds.map(|part| part * factor / 1000));
            let machine = Machine::new(opurs, vec![c]).unwrap();
            let (build, c) = machine.c_builds().next().unwrap();
            let cases = machine.platform.cases();
            cases
                .map(|case| machine.speedup(build, c, case).unwrap())
                .collect::<Vec<_>>()
        };
        let old = speedups(1000);
        for factor in [991, 1009] {
            for (old, new) in old.iter().zip(speedups(factor)) {
                assert!((new.value / old.value - 1.0).abs() > 0.008);
                assert!((new.low..=new.high).contains(&old.value), "{old:?} {new:?}");
            }
        }
    }

    #[test]
    fn range_of_a_single_session_stays() {
        let machine = setup_machine();
        let (build, c) = machine.c_builds().next().unwrap();
        for case in machine.platform.cases() {
            let speedup = machine.speedup(build, c, case).unwrap();
            assert_eq!((speedup.low, speedup.high), (4.0 / 3.0, 4.0 / 3.0));
        }
    }

    #[test]
    fn machine_rejects_c_from_a_machine_with_another_speed() {
        let mut c = setup_data("chromium");
        for run in &mut c.runs {
            run.nanoseconds = run.nanoseconds * 102 / 100;
        }
        let result = Machine::new(setup_data(OPURS_FILE), vec![c]);
        assert!(matches!(result, Err(Error::Drift { .. })));
    }

    #[test]
    fn compare_sources_lists_builds_from_other_sources() {
        let machine = setup_machine();
        let compare = |changed| {
            let object = |_: &str, path: &str| {
                let is_changed = path == changed;
                Ok(if is_changed { "other" } else { "blob" }.to_owned())
            };
            machine.compare_sources(object).unwrap()
        };
        assert!(compare("none").is_empty());
        for path in ["libopus-sys/opus", "scripts/shipped_flags.sh"] {
            let warnings = compare(path);
            assert_eq!(warnings.len(), 1);
            assert!(warnings[0].contains(path));
            assert!(warnings[0].contains("measure c --only chromium --new"));
        }
    }

    #[test]
    fn compare_sources_lists_what_the_clone_does_not_have() {
        let no_commit = |revision: &str, _: &str| match revision {
            RELEASE_COMMIT => Err(Error::NoBuild(String::new())),
            _ => Ok("blob".to_owned()),
        };
        let warnings = setup_machine().compare_sources(no_commit).unwrap();
        assert_eq!(warnings.len(), 2);
        assert!(warnings[0].contains(&format!("no {RELEASE_COMMIT}:libopus-sys/opus")));
    }

    #[test]
    fn compare_accepts_the_tables_of_the_runs() {
        let document = setup_document();
        let new = replace_tables(&document, &setup_tables()).unwrap();
        compare(Path::new("document"), &document, &new).unwrap();
    }

    #[test]
    fn compare_rejects_a_changed_table() {
        let document = setup_document().replacen("30.0", "30.1", 1);
        let new = replace_tables(&document, &setup_tables()).unwrap();
        let result = compare(Path::new("document"), &document, &new);
        assert!(matches!(result, Err(Error::Stale { .. })));
    }

    #[test]
    fn compare_rejects_a_table_without_its_last_row() {
        let table = setup_tables().pop().unwrap().text;
        let row = table.lines().last().unwrap();
        let document = setup_document().replace(&format!("{row}\n"), "");
        let new = replace_tables(&document, &setup_tables()).unwrap();
        let result = compare(Path::new("document"), &document, &new);
        assert!(matches!(result, Err(Error::Stale { .. })));
    }

    #[test]
    fn replace_tables_rejects_a_document_without_a_table() {
        let result = replace_tables("text", &setup_tables());
        assert!(matches!(result, Err(Error::MissingTable(_))));
    }
}
