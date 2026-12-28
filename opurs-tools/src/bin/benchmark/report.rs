//! Turns runs into the tables of the document.

use std::{
    fs,
    path::{Path, PathBuf},
};

use clap::Args;

use crate::{
    build::{object, repository},
    data::{Data, Run},
    error::Error,
    fetch::origin,
    measure::{RESULTS, path},
    plan::{
        Build, CASES, Case, Codec, DNN_CASES, Libopus, MORE_CASES, OPURS_FILE, Platform,
        RELEASE_TAG,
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
        let root = repository()?;
        let mut machines = Vec::new();
        for folder in folders {
            let machine = Machine::read(&folder)?;
            for warning in machine.compare_sources(|path| object(&root, "HEAD", path))? {
                eprintln!("warning: {warning}");
            }
            machines.push(machine);
        }
        let tables = tables(&machines)?;
        if !self.check && !self.write {
            for table in tables {
                println!("{}\n\n{}", table.key, table.text);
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

/// The checked runs of a machine.
struct Machine {
    platform: Platform,
    opurs: Data,
    /// The runs of C, in the order of [`Machine::c_builds`].
    c: Vec<Data>,
}

impl Machine {
    fn read(folder: &Path) -> Result<Self, Error> {
        let opurs = Data::read(&path(folder, OPURS_FILE))?;
        let files = opurs.platform()?.files().into_iter();
        let c = files
            .filter(|file| file != OPURS_FILE)
            .map(|file| Data::read(&path(folder, &file)))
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
        let machine = Self { platform, opurs, c };
        machine.opurs.check()?;
        for (build, c) in machine.c_builds() {
            c.check()?;
            let file = || c.file.clone();
            for key in ["target", "cpu", "core"] {
                if c.setting(key)? != machine.opurs.setting(key)? {
                    return Err(Error::OtherMachine { file: file(), key });
                }
            }
            c.check_control(&machine.opurs)?;
            let source = match build.codec {
                Codec::Library(library) => Some(("package", origin(library).unwrap_or_default())),
                _ if build.program.libopus == Libopus::Release => Some(("tag", RELEASE_TAG)),
                _ => None,
            };
            if let Some((key, new)) = source {
                let old = c.setting(key)?;
                if old != new {
                    let new = new.to_owned();
                    let file = file();
                    return Err(Error::OtherSource {
                        file,
                        key,
                        old,
                        new,
                    });
                }
            }
            let mut cases = platform.cases();
            let other = cases.find(|case| {
                let [opurs, c] = machine.runs(build, c, case).map(|mut runs| runs.next());
                c.is_some_and(|c| opurs.is_none_or(|opurs| opurs.input != c.input))
            });
            if let Some(case) = other {
                let case = case.arguments.to_owned();
                return Err(Error::OtherInput { file: file(), case });
            }
        }
        Ok(machine)
    }

    /// Returns a warning for each build of C whose sources in the repository have changed.
    ///
    /// `object` returns the Git object of a path in the last commit.
    fn compare_sources(
        &self,
        object: impl Fn(&str) -> Result<String, Error>,
    ) -> Result<Vec<String>, Error> {
        let mut warnings = Vec::new();
        for (build, c) in self.c_builds() {
            if build.codec != Codec::Linked {
                continue;
            }
            let mut changed = Vec::new();
            for (revision, path) in build.program.libopus.sources() {
                if revision == "HEAD" && c.setting(path)? != object(path)? {
                    changed.push(path);
                }
            }
            if !changed.is_empty() {
                let (changed, label, file) = (changed.join(", "), build.label, &c.file);
                warnings.push(format!(
                    "{changed} changed after {label} was measured on {}, repeat it with \
                     `benchmark build c --only {file}` and `benchmark measure c --only {file} --new`",
                    self.platform.key(),
                ));
            }
        }
        Ok(warnings)
    }

    fn c_builds(&self) -> impl Iterator<Item = (&'static Build, &Data)> {
        let builds = self.platform.builds().iter();
        builds.filter_map(|build| Some((build, self.c.iter().find(|c| c.file == build.file())?)))
    }

    /// Returns the runs of opurs and C to compare.
    fn runs<'a>(
        &'a self,
        build: &'a Build,
        c: &'a Data,
        case: &'a Case,
    ) -> [impl Iterator<Item = &'a Run>; 2] {
        let opurs = self.platform.opurs(build, case);
        let opurs = opurs.map_or("", |opurs| opurs.label);
        [(&self.opurs, opurs), (c, build.label)]
            .map(|(data, label)| data.runs_of(label, case.arguments))
    }

    /// Compares opurs with a build of C. Returns `None` if the build does not have the case.
    fn ratio(&self, build: &Build, c: &Data, case: &Case) -> Option<Ratio> {
        let [opurs, c] = self
            .runs(build, c, case)
            .map(|runs| runs.map(|run| run.cycles).collect::<Vec<_>>());
        Ratio::new(&opurs, &c)
    }

    /// Returns a table with a row for each case and a column for each build of C that has any.
    fn table(&self, cases: &[(&str, &Case)]) -> String {
        let has_cases =
            |(build, _): &(&Build, _)| cases.iter().any(|(_, case)| (build.covers)(case));
        let builds: Vec<_> = self.c_builds().filter(has_cases).collect();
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

    /// Returns the machine and how opurs was built.
    fn describe(&self) -> Result<Vec<(String, String)>, Error> {
        let keys = ["cpu", "system", "rustc"];
        let line = |key: &'static str| Ok((key.to_owned(), self.opurs.setting(key)?));
        keys.into_iter().map(line).collect()
    }

    /// Returns a row for each file: where it comes from, and which rounds were measured again.
    fn sources(&self) -> Result<Vec<Vec<String>>, Error> {
        let c = self.c_builds();
        let c = c.map(|(build, c)| Ok((build.label, c.setting("version")?, c)));
        let opurs = [Ok((OPURS_FILE, "-".to_owned(), &self.opurs))];
        let files = opurs.into_iter().chain(c);
        let row = files.map(|file: Result<_, Error>| {
            let (label, version, data) = file?;
            let again = if data.replaced.is_empty() {
                "none".to_owned()
            } else {
                data.replaced.join(", ")
            };
            Ok(vec![
                self.platform.key().to_owned(),
                label.to_owned(),
                version,
                data.setting("commit")?,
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
            let (voice_decoding, other): (Vec<_>, Vec<_>) = cases
                .filter_map(|case| Some((case, self.ratio(build, c, case)?)))
                .partition(|(case, _)| {
                    let opurs = self.platform.opurs(build, case);
                    opurs.is_some_and(Build::has_dnn_features)
                });
            if voice_decoding.is_empty() {
                rows.push((build.label.to_owned(), format_extremes(&other)));
            } else {
                let label = format!("{}, voice decoding", build.label);
                rows.push((label, format_extremes(&voice_decoding)));
                let label = format!("{}, other cases", build.label);
                rows.push((label, format_extremes(&other)));
            }
        }
        rows
    }

    /// Counts the cases with equal output of opurs and each build.
    fn equal_outputs(&self) -> Vec<(String, String)> {
        let count = |build: &Build, c: &Data| {
            let cases = self.platform.cases().filter(|case| (build.covers)(case));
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
    let outputs: Vec<_> = machines.iter().map(Machine::equal_outputs).collect();
    add(
        "output".to_owned(),
        join_machines("C build", machines, &outputs),
    );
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
        data::tests::{setup_data, setup_round},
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
        has("builds", "| i686 | opurs | - | first | 8 | none |");
        has(
            "builds",
            "| i686 | Chromium | libopus 1.6.1 | first | 8 | none |",
        );
        has("summary", &format!("| Chromium | {ratio} to {ratio} |"));
        has("output", "| Chromium | 0 of 28 |");
        has("i686", &format!("| Encode voice, 12 kbps | 5 | {ratio} |"));
        has(
            "i686 more",
            &format!("| Encode voice, 12 kbps | 2 | {ratio} |"),
        );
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
        assert!(builds.contains("| opurs | - | first | 16 |"));
        assert!(builds.contains("| Chromium | libopus 1.6.1 | first | 8 |"));
    }

    fn setup_changed(key: &str) -> Result<Machine, Error> {
        let mut c = setup_data("chromium");
        for (_, value) in c.setup.iter_mut().filter(|(other, _)| other == key) {
            *value = "other".into();
        }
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
        let tag = setup_changed("tag");
        assert!(matches!(tag, Err(Error::OtherSource { key: "tag", .. })));
    }

    #[test]
    fn machine_rejects_c_with_other_input() {
        let mut c = setup_data("chromium");
        for run in &mut c.runs {
            if run.case == "decode voice12k 0" {
                run.input = "other packets".into();
            }
        }
        let result = Machine::new(setup_data(OPURS_FILE), vec![c]);
        let Err(Error::OtherInput { file, case }) = result else {
            panic!("no error");
        };
        assert_eq!((&*file, &*case), ("chromium", "decode voice12k 0"));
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
        let same = machine.compare_sources(|_| Ok("blob".to_owned())).unwrap();
        assert!(same.is_empty());
        let warnings = machine.compare_sources(|_| Ok("other".to_owned())).unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("scripts/shipped_flags.sh"));
        assert!(warnings[0].contains("measure c --only chromium --new"));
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
