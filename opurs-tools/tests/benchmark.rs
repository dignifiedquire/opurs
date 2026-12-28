//! Checks which files `benchmark measure` changes, with a script in place of `codec_cycles`.

#![cfg(unix)]

use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

const SCRIPT: &str = "#!/bin/sh
echo 'version libopus 1.6.1'
echo \"input $2 $3\"
echo \"output $1\"
echo 'cycles 1000'
echo 'instructions 4000'
";
/// Cases on i686, and those of the control.
const CASES: usize = 28;
const CONTROLS: usize = 3;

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
    benchmark.build("first", SCRIPT);
    benchmark
}

impl Benchmark {
    fn build(&self, commit: &str, script: &str) {
        let setup = format!("# commit: {commit}\n# target: i686-unknown-linux-gnu\n");
        fs::write(self.dir.join("setup.txt"), setup).unwrap();
        for order in 0..8 {
            let program = self.dir.join(format!("programs/chromium.{order}"));
            fs::write(&program, script).unwrap();
            fs::set_permissions(&program, PermissionsExt::from_mode(0o755)).unwrap();
        }
    }

    fn measure(&self, arguments: &[&str]) -> Result<(), String> {
        let mut measure = Command::new(env!("CARGO_BIN_EXE_benchmark"));
        measure.arg("measure").args(arguments);
        measure.arg("--dir").arg(&self.dir);
        measure.arg("--output").arg(&self.dir);
        let output = measure.output().unwrap();
        let error = String::from_utf8_lossy(&output.stderr).into_owned();
        output.status.success().then_some(()).ok_or(error)
    }

    fn read(&self, file: &str) -> String {
        fs::read_to_string(self.dir.join(file)).unwrap()
    }
}

fn rows(text: &str) -> usize {
    text.lines().filter(|line| !line.starts_with('#')).count() - 1
}

#[test]
fn opurs_alone_leaves_the_runs_of_c() {
    let benchmark = setup_benchmark("opurs_alone");
    benchmark.measure(&["all", "--rounds", "2"]).unwrap();
    let c = benchmark.read("chromium.csv");
    assert_eq!(rows(&c), 2 * CASES);
    assert_eq!(rows(&benchmark.read("opurs.csv")), 2 * (CASES + CONTROLS));

    benchmark.build("second", SCRIPT);
    benchmark
        .measure(&["opurs", "--new", "--rounds", "1"])
        .unwrap();
    let opurs = benchmark.read("opurs.csv");
    assert!(opurs.contains("# commit: second\n"));
    assert_eq!(rows(&opurs), CASES + CONTROLS);
    assert_eq!(benchmark.read("chromium.csv"), c);
}

#[test]
fn measure_adds_only_missing_runs() {
    let benchmark = setup_benchmark("missing_runs");
    benchmark.measure(&["all", "--rounds", "2"]).unwrap();
    let complete = benchmark.read("chromium.csv");
    let is_kept = |line: &&str| !line.contains("encode music-cbr 5") && !line.starts_with("1,");
    let kept: String = complete
        .lines()
        .filter(is_kept)
        .fold(String::new(), |text, line| text + line + "\n");
    fs::write(benchmark.dir.join("chromium.csv"), kept).unwrap();
    benchmark.build("first", &SCRIPT.replace("cycles 1000", "cycles 2000"));
    benchmark.measure(&["c", "--rounds", "2"]).unwrap();
    let filled = benchmark.read("chromium.csv");
    assert_eq!(rows(&filled), 2 * CASES);
    let new = filled.lines().filter(|line| line.contains(",2000,"));
    assert_eq!(new.count(), 1 + CASES);
}

#[test]
fn failures_leave_the_old_file() {
    let benchmark = setup_benchmark("failures");
    benchmark.measure(&["all", "--rounds", "1"]).unwrap();
    let opurs = benchmark.read("opurs.csv");

    benchmark.build("second", SCRIPT);
    let error = benchmark.measure(&["opurs", "--rounds", "2"]).unwrap_err();
    assert!(error.contains("commit is `second`"), "{error}");
    assert_eq!(benchmark.read("opurs.csv"), opurs);

    let last_case = "[ $3 != music-cbr ] || exit 1\n";
    benchmark.build("second", &(SCRIPT.to_owned() + last_case));
    let new = benchmark.measure(&["opurs", "--new", "--rounds", "1"]);
    let error = new.unwrap_err();
    assert!(error.contains("music-cbr"), "{error}");
    assert_eq!(benchmark.read("opurs.csv"), opurs);
}
