//! Turns runs into the tables of the document.

use std::{fs, path::PathBuf};

use clap::Args;

use crate::{
    data::Data,
    error::Error,
    plan::{Build, Case, Codec, ORDERS, Platform},
    statistics::Ratio,
};

const TABLE: &str = "<!-- table ";
const END: &str = "<!-- end of table -->";

#[derive(Args)]
pub(crate) struct Report {
    /// Files of `benchmark measure`, one for each machine. The default is the files of the document.
    #[arg(default_values = [
        "opurs-tools/benchmarks/x86_64.csv",
        "opurs-tools/benchmarks/aarch64.csv",
        "opurs-tools/benchmarks/i686.csv",
    ])]
    runs: Vec<PathBuf>,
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
        let machines = self
            .runs
            .iter()
            .map(|path| Machine::new(Data::read(path)?))
            .collect::<Result<Vec<_>, Error>>()?;
        let tables = tables(&machines);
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
    data: Data,
}

impl Machine {
    fn new(data: Data) -> Result<Self, Error> {
        data.check()?;
        if data.rounds() == 0 || !data.rounds().is_multiple_of(ORDERS) {
            return Err(Error::Rounds(data.rounds()));
        }
        let platform = data.platform()?;
        Ok(Self { platform, data })
    }

    fn c_builds(&self) -> impl Iterator<Item = &'static Build> {
        let builds = self.platform.builds().iter();
        builds.filter(|build| build.codec != Codec::Opurs)
    }

    /// Compares opurs with a build of C. Returns `None` if the build does not have the case.
    fn ratio(&self, c: &Build, case: &Case) -> Option<Ratio> {
        let opurs = self.platform.opurs(c, case)?;
        let opurs = self.data.cycles(opurs.label, case.arguments);
        let c = self.data.cycles(c.label, case.arguments);
        let rounds: Vec<_> = opurs.into_iter().zip(c).collect();
        Ratio::new(&rounds)
    }

    /// Returns a table with a row for each case and a column for each build of C that has any.
    fn table(&self, cases: &[(&str, &Case)]) -> String {
        let has_cases = |build: &&Build| cases.iter().any(|(_, case)| (build.covers)(case));
        let builds: Vec<_> = self.c_builds().filter(has_cases).collect();
        let mut header = vec!["Case".to_owned(), "Complexity".to_owned()];
        header.extend(builds.iter().map(|build| build.label.to_owned()));
        let rows = cases.iter().map(|(title, case)| {
            let mut row = vec![(*title).to_owned(), case.complexity().to_owned()];
            let ratios = builds.iter().map(|build| self.ratio(build, case));
            row.extend(ratios.map(|ratio| ratio.map_or_else(|| "-".to_owned(), format_ratio)));
            row
        });
        format_table(header, rows)
    }

    /// Returns how the runs were made, and which rounds were measured again.
    fn describe(&self) -> Vec<(String, String)> {
        let keys = ["commit", "cpu", "system", "rustc", "cc", "clang"];
        let setup = self.data.setup.iter();
        let setup = setup.filter(|(key, _)| keys.contains(&key.as_str()));
        let again = if self.data.replaced.is_empty() {
            "none".to_owned()
        } else {
            self.data.replaced.join(", ")
        };
        let rows = setup.cloned().chain([
            ("rounds".to_owned(), self.data.rounds().to_string()),
            ("rounds measured again".to_owned(), again),
        ]);
        rows.collect()
    }

    /// Returns the lowest and highest ratio of each build, over the cases without DNN features.
    fn extremes(&self) -> Vec<(String, String)> {
        let mut rows = Vec::new();
        for build in self.c_builds() {
            let cases = self.platform.cases().filter(|case| !case.is_dnn());
            let (voice_decoding, other): (Vec<_>, Vec<_>) = cases
                .filter_map(|case| Some((case, self.ratio(build, case)?)))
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
        let count = |build: &Build| {
            let cases = self.platform.cases().filter(|case| (build.covers)(case));
            let is_equal = cases.map(|case| {
                let opurs = self.platform.opurs(build, case);
                let opurs = opurs.and_then(|opurs| self.data.output(opurs.label, case.arguments));
                opurs == self.data.output(build.label, case.arguments)
            });
            let is_equal: Vec<bool> = is_equal.collect();
            let equal = is_equal.iter().filter(|equal| **equal).count();
            format!("{equal} of {}", is_equal.len())
        };
        let rows = self
            .c_builds()
            .map(|build| (build.label.to_owned(), count(build)));
        rows.collect()
    }
}

/// A table of the document, between `<!-- table KEY -->` and `<!-- end of table -->`.
struct Table {
    key: &'static str,
    text: String,
}

fn tables(machines: &[Machine]) -> Vec<Table> {
    let mut tables = vec![
        Table {
            key: "machines",
            text: join_machines("Machine", machines, Machine::describe),
        },
        Table {
            key: "summary",
            text: join_machines("C build", machines, Machine::extremes),
        },
        Table {
            key: "output",
            text: join_machines("C build", machines, Machine::equal_outputs),
        },
    ];
    for machine in machines {
        let (dnn, codec): (Vec<_>, Vec<_>) = machine
            .platform
            .cases()
            .map(|case| (case.title, case))
            .partition(|(_, case)| case.is_dnn());
        tables.push(Table {
            key: machine.platform.key(),
            text: machine.table(&codec),
        });
        if !dnn.is_empty() {
            let off = codec
                .iter()
                .filter(|(_, case)| case.arguments == "decode voice12k 0");
            let off = off.map(|(_, case)| ("Speech enhancement off", *case));
            tables.push(Table {
                key: "dnn",
                text: machine.table(&off.chain(dnn).collect::<Vec<_>>()),
            });
        }
    }
    tables
}

/// Returns a table with a row for each label and a column for each machine.
fn join_machines(
    corner: &str,
    machines: &[Machine],
    rows: impl Fn(&Machine) -> Vec<(String, String)>,
) -> String {
    let columns: Vec<_> = machines.iter().map(rows).collect();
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
            return Err(Error::OpenTable(table.key));
        }
        new.extend(["\n", &table.text, "\n", END, "\n"]);
        places.push(key);
    }
    match tables.iter().find(|table| !places.contains(&table.key)) {
        Some(table) => Err(Error::MissingTable(table.key)),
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
    use crate::data::{Run, tests::setup_data};

    fn setup_tables() -> Vec<Table> {
        tables(&[Machine::new(setup_data()).unwrap()])
    }

    fn setup_document() -> String {
        let places = ["machines", "summary", "output", "i686"]
            .map(|key| format!("{TABLE}{key} -->\n{END}\n"));
        replace_tables(&places.concat(), &setup_tables()).unwrap()
    }

    #[test]
    fn tables_have_the_ratios_of_the_runs() {
        let tables = setup_tables();
        let texts: Vec<_> = tables.iter().map(|table| table.text.as_str()).collect();
        let ratio = "0.750 [0.750, 0.750]";
        assert!(texts[0].contains("| rounds | 8 |"));
        assert!(texts[1].contains(&format!("| Chromium | {ratio} to {ratio} |")));
        assert!(texts[2].contains("| Chromium | 0 of 14 |"));
        assert!(texts[3].contains(&format!("| Encode voice, 12 kbps | 2 | {ratio} |")));
    }

    #[test]
    fn machine_rejects_unequal_use_of_the_function_orders() {
        let data = setup_data();
        let first = data.runs.iter().filter(|run| run.round < ORDERS / 2);
        let more = first.cloned().map(|run| Run {
            round: run.round + ORDERS,
            ..run
        });
        let mut longer = data.clone();
        longer.runs.extend(more);
        assert!(matches!(Machine::new(longer), Err(Error::Rounds(12))));
        assert!(matches!(
            Machine::new(Data {
                runs: vec![],
                ..data
            }),
            Err(Error::Rounds(0))
        ));
    }

    #[test]
    fn tables_have_the_reason_of_a_replaced_round() {
        let mut data = setup_data();
        data.replaced.push("round 1: a copy ran".into());
        let tables = tables(&[Machine::new(data).unwrap()]);
        assert!(tables[0].text.contains("| round 1: a copy ran |"));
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
        assert!(matches!(result, Err(Error::MissingTable("machines"))));
    }
}
