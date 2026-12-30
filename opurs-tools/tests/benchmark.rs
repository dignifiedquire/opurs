//! Runs `benchmark` with a script in place of `codec_time`.

#![cfg(unix)]

use std::{
    ffi::OsStr,
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

const SCRIPT: &str = "
echo 'version libopus 1.6.1'
echo \"input $2 $3\"
echo \"output $1\"
echo 'cycles 3000'
echo 'instructions 4000'
";
/// Cases on i686, and those of the controls.
const CASES: usize = 28;
const CONTROLS: usize = 4;

struct Benchmark {
    dir: PathBuf,
}

fn setup_benchmark(test: &str) -> Benchmark {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(dir.join("programs")).unwrap();
    let benchmark = Benchmark { dir };
    benchmark.build("first", "echo nanoseconds 1000");
    benchmark
}

impl Benchmark {
    /// Writes programs that start with `lines`, in which `ORDER` is the number of the function
    /// order. The first line for a value counts.
    fn build(&self, commit: &str, lines: &str) {
        let setup = [
            format!("commit: {commit}"),
            "target: i686-unknown-linux-gnu".to_owned(),
            "rustc: rustc 1".to_owned(),
            "programs/chromium compiler: clang 1".to_owned(),
            "programs/chromium flags: -O2".to_owned(),
            "programs/chromium libopus-sys/opus: tree".to_owned(),
            "programs/chromium libopus-sys/build.rs: blob".to_owned(),
            "programs/chromium scripts/shipped_flags.sh: blob".to_owned(),
        ];
        let setup = setup.map(|line| format!("# {line}\n")).concat();
        fs::write(self.dir.join("setup.txt"), setup).unwrap();
        for order in 0..8 {
            let program = self.dir.join(format!("programs/chromium.{order}"));
            let lines = lines.replace("ORDER", &order.to_string());
            fs::write(&program, format!("#!/bin/sh\n{lines}{SCRIPT}")).unwrap();
            fs::set_permissions(&program, PermissionsExt::from_mode(0o755)).unwrap();
        }
    }

    fn measure(&self, arguments: &[&str]) -> Result<String, String> {
        let output = ["--output".as_ref(), self.dir.as_os_str()];
        let dir = ["--dir".as_ref(), self.dir.as_os_str()];
        let arguments = arguments.iter().map(OsStr::new);
        self.run("measure", arguments.chain(dir).chain(output))
    }

    fn run<'a>(
        &self,
        command: &str,
        arguments: impl IntoIterator<Item = &'a OsStr>,
    ) -> Result<String, String> {
        let mut benchmark = Command::new(env!("CARGO_BIN_EXE_benchmark"));
        let output = benchmark.arg(command).args(arguments).output().unwrap();
        let [stdout, stderr] =
            [output.stdout, output.stderr].map(|text| String::from_utf8(text).unwrap());
        output.status.success().then_some(stdout).ok_or(stderr)
    }

    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.dir.join(file)).unwrap()
    }
}

fn rows(text: &str) -> usize {
    text.lines().filter(|line| !line.starts_with('#')).count() - 1
}

#[test]
fn a_change_to_opurs_needs_no_runs_of_c_but_the_controls() {
    let benchmark = setup_benchmark("opurs_alone");
    benchmark.measure(&["all", "--rounds", "8"]).unwrap();
    let c = benchmark.read("chromium.csv");
    assert_eq!(rows(&c), 8 * CASES);
    assert_eq!(rows(&benchmark.read("opurs.csv")), 8 * (CASES + CONTROLS));
    let speedup = "| Encode voice, 12 kbps | 10 | 1.000 [1.000, 1.000] |";
    let report = benchmark.run("report", [benchmark.dir.as_os_str()]);
    assert!(report.unwrap().contains(speedup));

    let log = benchmark.dir.join("log");
    let lines = format!(
        "echo $1 >> '{}'\n[ $1 = opurs ] && echo nanoseconds 900 || echo nanoseconds 1002",
        log.display()
    );
    benchmark.build("second", &lines);
    benchmark
        .measure(&["opurs", "--new", "--rounds", "8"])
        .unwrap();
    assert_eq!(benchmark.read("chromium.csv"), c);
    let runs = benchmark.read("log");
    let runs = runs.lines().filter(|line| *line == "libopus");
    // Another run gives the version.
    assert_eq!(runs.count(), 8 * CONTROLS + 1);

    let report = benchmark.run("report", [benchmark.dir.as_os_str()]);
    let report = report.unwrap();
    let speedup = "| Encode voice, 12 kbps | 10 | 1.111 [1.109, 1.113] |";
    assert!(report.contains(speedup), "{report}");
    let controls = "| chromium | 0.9980 | 0.9980 | 0.9980 | 0.9980 |";
    assert!(report.contains(controls), "{report}");
    assert!(report.contains("| i686 | opurs | - | rustc 1 | second | 8 | none |"));
    assert!(report.contains("| i686 | Chromium | libopus 1.6.1 | clang 1 | first | 8 | none |"));
}

#[test]
fn opurs_alone_on_x86_64_has_a_dnn_control() {
    let benchmark = setup_benchmark("x86_64");
    let setup = benchmark.read("setup.txt").replace("i686", "x86_64");
    fs::write(benchmark.dir.join("setup.txt"), setup).unwrap();
    let programs = benchmark.dir.join("programs");
    for order in 0..8 {
        for program in ["debian", "arch"] {
            let from = programs.join(format!("chromium.{order}"));
            fs::copy(from, programs.join(format!("{program}.{order}"))).unwrap();
        }
    }
    fs::create_dir(benchmark.dir.join("libraries")).unwrap();
    fs::write(benchmark.dir.join("libraries/debian.so"), "a library").unwrap();
    benchmark.measure(&["opurs", "--rounds", "1"]).unwrap();
    let opurs = benchmark.read("opurs.csv");
    assert!(opurs.contains("# Debian SHA-256: "));
    let runs = opurs.lines().filter_map(|line| line.strip_prefix("0,"));
    let runs = runs.filter(|line| !line.starts_with("opurs"));
    let runs: Vec<_> = runs
        .map(|line| line.split(",1000,").next().unwrap())
        .collect();
    assert_eq!(runs.len(), 5, "{runs:?}");
    assert!(runs[4].starts_with("Debian,decode-lossy voice12k 5,"));
}

#[test]
fn each_round_has_another_function_order_and_the_builds_take_turns() {
    let benchmark = setup_benchmark("orders");
    benchmark.build("first", "echo nanoseconds 100ORDER");
    benchmark.measure(&["all", "--rounds", "10"]).unwrap();
    let opurs = benchmark.read("opurs.csv");
    for round in 0..10 {
        let start = format!("{round},");
        let runs = opurs.lines().filter(|line| line.starts_with(&start));
        let runs = runs.filter(|line| line.contains(",encode voice12k 5,"));
        let runs: Vec<_> = runs.map(|line| line.split(',').collect()).collect();
        let [first, second]: [Vec<&str>; 2] = runs.try_into().unwrap();
        let builds = [first[1], second[1]];
        let turns = [["opurs", "Chromium"], ["Chromium", "opurs"]];
        assert_eq!(builds, turns[round % 2], "round {round}");
        let nanoseconds = (1000 + round % 8).to_string();
        assert_eq!([first[5], second[5]], [&nanoseconds; 2], "round {round}");
    }
}

#[test]
fn measure_adds_only_missing_rounds() {
    let benchmark = setup_benchmark("missing_rounds");
    benchmark.measure(&["all", "--rounds", "1"]).unwrap();
    let old = benchmark.read("chromium.csv");
    benchmark.build("first", "echo nanoseconds 2000");
    benchmark.measure(&["c", "--rounds", "2"]).unwrap();
    let new = benchmark.read("chromium.csv");
    assert!(new.starts_with(&old));
    assert_eq!(rows(&new), 2 * CASES);
    let rounds = benchmark.measure(&["all", "--rounds", "2"]).unwrap();
    assert!(rounds.starts_with("round 1: "), "{rounds}");
    assert_eq!(benchmark.read("chromium.csv"), new);
    assert_eq!(rows(&benchmark.read("opurs.csv")), 2 * (CASES + CONTROLS));
}

#[test]
fn a_stopped_measurement_continues_with_the_missing_round() {
    let benchmark = setup_benchmark("stopped");
    let stop = "echo nanoseconds 1000\n[ \"ORDER $2\" != '2 decode' ] || exit 1";
    benchmark.build("first", stop);
    let all = ["all", "--rounds", "4"];
    benchmark.measure(&all).unwrap_err();
    let old = ["opurs.csv", "chromium.csv"].map(|file| (file, benchmark.read(file)));
    benchmark.build("first", "echo nanoseconds 2000");
    let rounds = benchmark.measure(&all).unwrap();
    let rounds: Vec<_> = rounds.lines().map(|line| &line[..8]).collect();
    assert_eq!(rounds, ["round 2:", "round 3:"]);
    for ((file, old), cases) in old.iter().zip([CASES + CONTROLS, CASES]) {
        assert_eq!(rows(old), 2 * cases);
        let new = benchmark.read(file);
        assert!(new.starts_with(old));
        assert_eq!(rows(&new), 4 * cases);
    }
}

#[test]
fn replace_measures_only_the_disturbed_round_again() {
    let benchmark = setup_benchmark("replace");
    benchmark.measure(&["all", "--rounds", "8"]).unwrap();
    benchmark.build("first", "echo nanoseconds 2000");
    let replace = ["all", "--replace", "3", "--reason", "a copy ran"];
    let rounds = benchmark.measure(&replace).unwrap();
    assert!(rounds.starts_with("round 3: "), "{rounds}");
    assert_eq!(rounds.lines().count(), 1);
    for (file, cases) in [("opurs.csv", CASES + CONTROLS), ("chromium.csv", CASES)] {
        let text = benchmark.read(file);
        assert!(text.contains("# replaced: round 3: a copy ran\n"));
        assert_eq!(rows(&text), 8 * cases);
        let new = text.lines().filter(|line| line.contains(",2000,"));
        let new: Vec<_> = new.collect();
        assert_eq!(new.len(), cases);
        assert!(new.iter().all(|line| line.starts_with("3,")));
    }
}

#[test]
fn damaged_files_are_refused_with_the_command_to_write_them_again() {
    let benchmark = setup_benchmark("damaged");
    benchmark.measure(&["all", "--rounds", "8"]).unwrap();
    let check = |file: &str, from: &str, to: &str, advice: &str| {
        let text = benchmark.read(file);
        fs::write(benchmark.dir.join(file), text.replacen(from, to, 1)).unwrap();
        let error = benchmark.measure(&["all", "--rounds", "8"]).unwrap_err();
        assert!(
            error.contains(&format!("run `benchmark {advice}`")),
            "{error}"
        );
        fs::write(benchmark.dir.join(file), text).unwrap();
    };
    check("opurs.csv", "\n0,", "\n0;", "measure opurs --new");
    check("opurs.csv", "nanoseconds,", "", "measure opurs --new");
    let c = "measure c --only chromium --new";
    check("chromium.csv", "# commit", "# core", c);
    check("setup.txt", "# target", "# other", "build");
}

#[test]
fn report_asks_for_the_missing_rounds() {
    let benchmark = setup_benchmark("too_few_rounds");
    benchmark.measure(&["all", "--rounds", "3"]).unwrap();
    let report = benchmark.run("report", [benchmark.dir.as_os_str()]);
    let error = report.unwrap_err();
    let advice = "run `benchmark measure opurs --rounds 8`";
    assert!(error.contains(advice), "{error}");
}

#[test]
fn the_document_has_the_tables_of_its_runs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut benchmark = Command::new(env!("CARGO_BIN_EXE_benchmark"));
    let report = benchmark.current_dir(root).args(["report", "--check"]);
    let output = report.output().unwrap();
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{error}");
}

#[test]
fn changed_packets_need_new_runs_of_c() {
    let benchmark = setup_benchmark("packets");
    benchmark.measure(&["all", "--rounds", "8"]).unwrap();
    let packets = "[ $2 = decode ] && echo input other packets";
    benchmark.build("second", &format!("echo nanoseconds 1000\n{packets}"));
    let new = benchmark.measure(&["opurs", "--new", "--rounds", "8"]);
    let error = new.unwrap_err();
    assert!(
        error.contains("opurs codes other samples or packets"),
        "{error}"
    );
    assert!(error.contains("run `benchmark measure c --new`"), "{error}");
    benchmark.measure(&["c", "--new", "--rounds", "8"]).unwrap();
}

#[test]
fn failures_leave_the_old_file() {
    let benchmark = setup_benchmark("failures");
    benchmark.measure(&["all", "--rounds", "1"]).unwrap();
    let opurs = benchmark.read("opurs.csv");
    let check = |arguments: &[&str], messages: &[&str]| {
        let error = benchmark.measure(arguments).unwrap_err();
        for message in messages {
            assert!(error.contains(message), "{error}");
        }
        assert_eq!(benchmark.read("opurs.csv"), opurs);
    };

    benchmark.build("second", "echo nanoseconds 1000");
    let advice = "run `benchmark measure opurs --new`";
    check(&["opurs", "--rounds", "2"], &["commit is `second`", advice]);
    let new = ["opurs", "--new", "--rounds", "1"];
    let last_case = "echo nanoseconds 1000\n[ \"$2 $3\" != 'decode music-low-delay' ] || exit 1";
    benchmark.build("second", last_case);
    check(&new, &["decode music-low-delay"]);
    benchmark.build("second", "echo nanoseconds 0");
    check(&new, &["no `nanoseconds`, or zero"]);
}

#[test]
fn a_changed_plan_needs_a_new_file() {
    let benchmark = setup_benchmark("plan");
    benchmark.measure(&["all", "--rounds", "8"]).unwrap();
    let c = benchmark.read("chromium.csv");
    let old = c.replace("encode music-cbr 5", "encode removed 5");
    fs::write(benchmark.dir.join("chromium.csv"), old).unwrap();
    let error = benchmark.measure(&["opurs", "--rounds", "8"]).unwrap_err();
    assert!(error.contains("encode removed 5: the plan"), "{error}");
    let advice = "run `benchmark measure c --only chromium --new`";
    assert!(error.contains(advice), "{error}");
}

#[test]
fn build_rejects_uncommitted_changes() {
    let benchmark = setup_benchmark("uncommitted");
    let git = |arguments: &[&str]| {
        let mut git = Command::new("git");
        let git = git.current_dir(&benchmark.dir).args(arguments);
        assert!(git.status().unwrap().success());
    };
    git(&["init", "--quiet"]);
    git(&["add", "setup.txt"]);
    let mut build = Command::new(env!("CARGO_BIN_EXE_benchmark"));
    let build = build.arg("build").current_dir(&benchmark.dir);
    let output = build.output().unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("has uncommitted changes"), "{error}");
}
