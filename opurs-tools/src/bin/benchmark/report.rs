//! Turns runs into the tables of the document.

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
        Build, CASES, Case, Codec, DNN_CASES, Libopus, MORE_CASES, OPURS_FILE, Platform,
        RELEASE_COMMIT,
    },
    statistics::Ratio,
};

const TABLE: &str = "<!-- table ";
const END: &str = "<!-- end of table -->";

#[derive(Args)]
pub(crate) struct Report {
    /// Folders of `benchmark measure`, one for each machine. The default is those of the document.
    folders: Vec<PathBuf>,
    /// Fails if the document has other tables.
    #[arg(long, conflicts_with = "write")]
    check: bool,
    /// Writes the tables into the document.
    #[arg(long)]
    write: bool,
    #[arg(long, default_value = "BENCHMARKS.md")]
    document: PathBuf,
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
        if !self.check && !self.write {
            for table in tables {
                println!("{}\n\n{}", table.key, table.text);
            }
            for machine in &machines {
                let key = machine.platform.key();
                println!("{key} controls, C in each file divided by C in opurs.csv\n");
                println!("{}", machine.controls());
            }
            return Ok(());
        }
        let old = fs::read_to_string(&self.document).map_err(Error::file(&self.document))?;
        let new = replace_tables(&old, &tables)?;
        if self.write {
            fs::write(&self.document, new).map_err(Error::file(&self.document))
        } else {
            compare(&old, &new)
        }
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

    /// Checks that the ratios of opurs and each build of C mean something.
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

    /// Compares opurs with a build of C. Returns `None` if the build does not have the case.
    fn ratio(&self, build: &Build, c: &Comparison, case: &Case) -> Option<Ratio> {
        let runs = self.runs(build, c, case);
        let cycles = runs.map(|runs| runs.map(|run| run.cycles).collect::<Vec<_>>());
        let [opurs_cycles, c_cycles] = cycles;
        let ratio = Ratio::new(&opurs_cycles, &c_cycles)?;
        Some(ratio.widen(drift(&c.controls)))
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

    /// Returns a table with a row for each case and a column for each build of C.
    ///
    /// With DNN cases, it has only the builds with DNN features.
    fn table(&self, cases: &[(&str, &Case)]) -> String {
        let is_dnn = cases.iter().any(|(_, case)| case.is_dnn());
        let builds = self.c_builds();
        let builds = builds.filter(|(build, _)| !is_dnn || build.has_dnn_features());
        let builds: Vec<_> = builds.collect();
        let mut header = vec!["Case".to_owned(), "Complexity".to_owned()];
        header.extend(builds.iter().map(|(build, _)| build.label.to_owned()));
        let rows = cases.iter().map(|(title, case)| {
            let mut row = vec![(*title).to_owned(), case.complexity().to_owned()];
            let ratios = builds.iter().map(|(build, c)| self.ratio(build, c, case));
            row.extend(ratios.map(|ratio| ratio.map_or_else(|| "-".to_owned(), format_ratio)));
            row
        });
        format_table(header, rows)
    }

    /// Returns the CPU and the system.
    fn describe(&self) -> Result<Vec<(String, String)>, Error> {
        let keys = ["cpu", "system"];
        let line = |key: &'static str| Ok((key.to_owned(), self.opurs.setting(key)?.to_owned()));
        keys.into_iter().map(line).collect()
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

    /// Returns the lowest and highest ratio of each build, over the cases without DNN features.
    fn extremes(&self) -> Vec<(String, String)> {
        let mut rows = Vec::new();
        for (build, c) in self.c_builds() {
            let cases = self.platform.cases().filter(|case| !case.is_dnn());
            let (with_features, other): (Vec<_>, Vec<_>) = cases
                .filter_map(|case| Some((case, self.ratio(build, c, case)?)))
                .partition(|(case, _)| {
                    let opurs = self.platform.opurs(build, case);
                    opurs.is_some_and(Build::has_dnn_features)
                });
            if with_features.is_empty() {
                rows.push((build.label.to_owned(), format_extremes(&other)));
            } else {
                let label = format!("{}, decoding of voice or with loss", build.label);
                rows.push((label, format_extremes(&with_features)));
                let label = format!("{}, other cases", build.label);
                rows.push((label, format_extremes(&other)));
            }
        }
        rows
    }

    /// Counts the cases with equal output of opurs and each build.
    ///
    /// `operation` is the start of their arguments, "encode" or "decode".
    fn equal_outputs(&self, operation: &str) -> Vec<(String, String)> {
        let count = |build: &Build, c: &Comparison| {
            let cases = self.platform.cases();
            let cases = cases.filter(|case| case.arguments.starts_with(operation));
            let cases = cases.filter(|case| (build.covers)(case));
            let is_equal = cases.map(|case| {
                let [opurs, c] = self.runs(build, c, case).map(|mut runs| runs.next());
                opurs.map(|run| &run.output) == c.map(|run| &run.output)
            });
            let is_equal: Vec<bool> = is_equal.collect();
            let equal = is_equal.iter().filter(|equal| **equal).count();
            format!("{equal} of {}", is_equal.len())
        };
        let rows = self
            .c_builds()
            .map(|(build, c)| (build.label.to_owned(), count(build, c)));
        rows.collect()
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
    let lines = machines.iter().map(Machine::describe);
    let lines = lines.collect::<Result<Vec<_>, Error>>()?;
    add(
        "machines".to_owned(),
        join_machines("Machine", machines, &lines),
    );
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
    add(
        "builds".to_owned(),
        format_table(header.map(str::to_owned).into(), sources),
    );
    let extremes: Vec<_> = machines.iter().map(Machine::extremes).collect();
    add(
        "summary".to_owned(),
        join_machines("C build", machines, &extremes),
    );
    for operation in ["encode", "decode"] {
        let outputs = machines.iter().map(|m| m.equal_outputs(operation));
        let outputs: Vec<_> = outputs.collect();
        add(
            format!("output {operation}"),
            join_machines("C build", machines, &outputs),
        );
    }
    for machine in machines {
        let select = |cases| {
            machine
                .platform
                .select(cases)
                .map(|case| (case.title, case))
        };
        let key = machine.platform.key();
        let first: Vec<_> = select(CASES).collect();
        add(key.to_owned(), machine.table(&first));
        let more: Vec<_> = select(MORE_CASES).collect();
        add(format!("{key} more"), machine.table(&more));
        let mut dnn: Vec<_> = select(DNN_CASES).collect();
        if !dnn.is_empty() {
            let off = first
                .iter()
                .filter(|(_, case)| case.arguments == "decode voice12k 0");
            dnn.splice(0..0, off.map(|(_, case)| ("Speech enhancement off", *case)));
            add(format!("{key} DNN"), machine.table(&dnn));
        }
    }
    Ok(tables)
}

/// Returns a table with a row for each label and a column for each machine.
fn join_machines(corner: &str, machines: &[Machine], columns: &[Vec<(String, String)>]) -> String {
    let mut labels: Vec<&String> = Vec::new();
    for (label, _) in columns.iter().flatten() {
        if !labels.contains(&label) {
            labels.push(label);
        }
    }
    let mut header = vec![corner.to_owned()];
    header.extend(
        machines
            .iter()
            .map(|machine| machine.platform.key().to_owned()),
    );
    let rows = labels.into_iter().map(|label| {
        let cells = columns.iter().map(|column| {
            let cell = column.iter().find(|(other, _)| other == label);
            cell.map_or_else(|| "-".to_owned(), |(_, text)| text.clone())
        });
        [label.clone()].into_iter().chain(cells).collect()
    });
    format_table(header, rows)
}

fn format_table(header: Vec<String>, rows: impl IntoIterator<Item = Vec<String>>) -> String {
    let line = vec!["---".to_owned(); header.len()];
    let rows = [header, line].into_iter().chain(rows);
    rows.map(|row| format!("| {} |\n", row.join(" | ")))
        .collect()
}

fn format_extremes(ratios: &[(&Case, Ratio)]) -> String {
    let ratios = ratios.iter().map(|(_, ratio)| *ratio);
    let lowest = ratios.clone().min_by(|a, b| a.value.total_cmp(&b.value));
    let highest = ratios.max_by(|a, b| a.value.total_cmp(&b.value));
    let extremes = [lowest, highest].into_iter().flatten().map(format_ratio);
    extremes.collect::<Vec<_>>().join(" to ")
}

fn format_ratio(ratio: Ratio) -> String {
    let Ratio { value, low, high } = ratio;
    format!("{value:.3} [{low:.3}, {high:.3}]")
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

/// Checks that a document has the tables of the runs.
fn compare(old: &str, new: &str) -> Result<(), Error> {
    if old.lines().eq(new.lines()) {
        return Ok(());
    }
    let mut lines = old.lines().zip(new.lines());
    let (old, new) = lines.find(|(old, new)| old != new).unwrap_or_default();
    Err(Error::Stale {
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
    fn tables_have_the_ratios_of_the_runs() {
        let tables = setup_tables();
        let ratio = "0.750 [0.750, 0.750]";
        let has = |key, row: &str| assert!(text(&tables, key).contains(row), "{key}: {row}");
        has("machines", "| cpu | a CPU |");
        has(
            "builds",
            "| i686 | opurs | - | a compiler | first | 8 | none |",
        );
        has(
            "builds",
            "| i686 | Chromium | libopus 1.6.1 | clang 1 | first | 8 | none |",
        );
        has("summary", &format!("| Chromium | {ratio} to {ratio} |"));
        has("output encode", "| Chromium | 0 of 18 |");
        has("output decode", "| Chromium | 0 of 10 |");
        has("i686", &format!("| Encode voice, 12 kbps | 5 | {ratio} |"));
        has(
            "i686 more",
            &format!("| Encode voice, 12 kbps | 2 | {ratio} |"),
        );
    }

    #[test]
    fn equal_samples_do_not_count_as_equal_packets() {
        let [mut opurs, mut c] = [OPURS_FILE, "chromium"].map(setup_data);
        for run in opurs.runs.iter_mut().chain(&mut c.runs) {
            if run.case.starts_with("decode") {
                run.output = "samples".into();
            }
        }
        let tables = tables(&[Machine::new(opurs, vec![c]).unwrap()]).unwrap();
        assert!(text(&tables, "output encode").contains("| Chromium | 0 of 18 |"));
        assert!(text(&tables, "output decode").contains("| Chromium | 10 of 10 |"));
    }

    #[test]
    fn tables_have_the_reason_of_a_replaced_round() {
        let mut machine = setup_machine();
        machine.opurs.replaced.push("round 1: a copy ran".into());
        let tables = tables(&[machine]).unwrap();
        assert!(text(&tables, "builds").contains("| round 1: a copy ran |"));
    }

    #[test]
    fn opurs_and_c_may_have_unequal_numbers_of_rounds() {
        let mut opurs = setup_data(OPURS_FILE);
        for round in 0..ORDERS {
            opurs.add(Platform::I686, &setup_round(ORDERS + round));
        }
        let machine = Machine::new(opurs, vec![setup_data("chromium")]).unwrap();
        let builds = text(&tables(&[machine]).unwrap(), "builds");
        assert!(builds.contains("| opurs | - | a compiler | first | 16 |"));
        assert!(builds.contains("| Chromium | libopus 1.6.1 | clang 1 | first | 8 |"));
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
                run.cycles = run.cycles * parts[run.round as usize] / 1000;
            }
        };
        let rounds = [1000, 1001, 999, 1002, 1000, 998, 1001, 999];
        let ratios = |factor: u64| {
            let [mut opurs, mut c] = [OPURS_FILE, "chromium"].map(setup_data);
            scale(&mut opurs, "Chromium", rounds);
            scale(&mut opurs, OPURS_FILE, rounds);
            scale(&mut c, "Chromium", rounds.map(|part| part * factor / 1000));
            let machine = Machine::new(opurs, vec![c]).unwrap();
            let (build, c) = machine.c_builds().next().unwrap();
            let cases = machine.platform.cases();
            cases
                .map(|case| machine.ratio(build, c, case).unwrap())
                .collect::<Vec<_>>()
        };
        let old = ratios(1000);
        for factor in [991, 1009] {
            for (old, new) in old.iter().zip(ratios(factor)) {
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
            let ratio = machine.ratio(build, c, case).unwrap();
            assert_eq!((ratio.low, ratio.high), (0.75, 0.75));
        }
        assert!(
            machine
                .controls()
                .contains("| chromium | 1.0000 | 1.0000 |")
        );
    }

    #[test]
    fn machine_rejects_c_from_a_machine_with_another_speed() {
        let mut c = setup_data("chromium");
        for run in &mut c.runs {
            run.cycles = run.cycles * 102 / 100;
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
        compare(&document, &new).unwrap();
    }

    #[test]
    fn compare_rejects_a_changed_table() {
        let document = setup_document().replacen("0.750", "0.749", 1);
        let new = replace_tables(&document, &setup_tables()).unwrap();
        assert!(matches!(compare(&document, &new), Err(Error::Stale { .. })));
    }

    #[test]
    fn compare_rejects_a_table_without_its_last_row() {
        let table = setup_tables().pop().unwrap().text;
        let row = table.lines().last().unwrap();
        let document = setup_document().replace(&format!("{row}\n"), "");
        let new = replace_tables(&document, &setup_tables()).unwrap();
        assert!(matches!(compare(&document, &new), Err(Error::Stale { .. })));
    }

    #[test]
    fn replace_tables_rejects_a_document_without_a_table() {
        let result = replace_tables("text", &setup_tables());
        assert!(matches!(result, Err(Error::MissingTable(_))));
    }
}
