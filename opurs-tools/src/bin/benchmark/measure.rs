//! Runs all builds in turn.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

use clap::Args;

use crate::{
    build::{LIBRARIES, PROGRAMS, SETUP},
    data::{Data, Run, parse_count},
    error::{Error, run},
    fetch::{origin, sha256},
    plan::{Build, Codec, Libopus, OPURS_FILE, ORDERS, Platform, RELEASE_COMMIT, Selection},
};

/// The folder with the runs of the document, in a folder for each platform.
pub(crate) const RESULTS: &str = "opurs-tools/benchmarks";
const ROUNDS: u32 = 2 * ORDERS;

#[derive(Args)]
pub(crate) struct Measure {
    #[command(flatten)]
    selection: Selection,
    /// Folder for the runs. The default is that of the document.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Folder of the programs and libraries.
    #[arg(long, default_value = "target/benchmark")]
    dir: PathBuf,
    /// Directory of the IETF test vectors.
    #[arg(long, default_value = "opus_newvectors")]
    vectors: PathBuf,
    /// Rounds to have in the end. Only missing rounds are measured.
    #[arg(long, default_value_t = ROUNDS)]
    rounds: u32,
    /// Starts the selected files again.
    #[arg(long, conflicts_with = "replace")]
    new: bool,
    /// Measures this round again, if something else disturbed it.
    #[arg(long, requires = "reason", conflicts_with = "rounds")]
    replace: Option<u32>,
    /// What disturbed the replaced round. The files keep it.
    #[arg(long, requires = "replace")]
    reason: Option<String>,
    /// CPU for all runs, on Linux. The default is any CPU.
    #[arg(long)]
    core: Option<u32>,
}

impl Measure {
    pub(crate) fn run(&self) -> Result<(), Error> {
        let description = Data::read(&self.dir.join(SETUP))?;
        let platform = description.platform()?;
        let files = self.selection.files(platform)?;
        let builds = platform.builds_in(&files);
        let default = || Path::new(RESULTS).join(platform.key());
        let output = self.output.clone().unwrap_or_else(default);
        fs::create_dir_all(&output).map_err(Error::file(&output))?;
        self.copy_builds(&builds, 0)?;
        let mut files = files
            .iter()
            .map(|file| self.open(platform, file, &description, &output))
            .collect::<Result<Vec<_>, Error>>()?;
        let mut rounds = 0..self.rounds;
        if let Some((round, reason)) = self.replace.zip(self.reason.as_ref()) {
            for data in &mut files {
                data.remove_round(round, reason)?;
            }
            rounds = round..round + 1;
        }
        for round in rounds {
            let start = Instant::now();
            let is_missing = |data: &Data| !data.has_round(round);
            let names = files.iter().filter(|data| is_missing(data));
            let names: Vec<_> = names.map(|data| data.file.clone()).collect();
            if names.is_empty() {
                continue;
            }
            let runs = self.round(platform, &names, round)?;
            let missing = files.iter_mut().filter(|data| is_missing(data));
            let mut missing: Vec<_> = missing.collect();
            for data in &mut missing {
                data.add(platform, &runs);
                data.check_rows()?;
            }
            for data in missing {
                data.write(&path(&output, &data.file))?;
            }
            println!("round {round}: {} s", start.elapsed().as_secs());
        }
        check_controls(platform, &output)
    }

    /// Reads the runs of a file, or starts without any.
    fn open(
        &self,
        platform: Platform,
        file: &str,
        description: &Data,
        output: &Path,
    ) -> Result<Data, Error> {
        let setup = self.setup(platform, file, description)?;
        let path = path(output, file);
        if self.new || !path.exists() {
            return Ok(Data {
                file: file.to_owned(),
                setup,
                ..Data::default()
            });
        }
        let data = Data::read(&path)?;
        data.check_setup(&setup)?;
        data.check_rows()?;
        Ok(data)
    }

    /// Returns the setup of the runs in a file.
    fn setup(
        &self,
        platform: Platform,
        file: &str,
        description: &Data,
    ) -> Result<Vec<(String, String)>, Error> {
        let core = self.core.map(|core| core.to_string());
        let system = run(Command::new("uname").arg("-sr"))?;
        let mut setup = vec![
            ("cpu".to_owned(), cpu()?),
            ("system".to_owned(), system.trim().to_owned()),
            ("core".to_owned(), core.unwrap_or_else(|| "any".to_owned())),
        ];
        let lines = description.setup.iter();
        setup.extend(lines.filter(|(key, _)| !key.starts_with(PROGRAMS)).cloned());
        for build in platform.builds_in(&[file.to_owned()]) {
            let mut add = |fact: &str, value: &str| {
                setup.push((build.setup_key(fact), value.to_owned()));
            };
            if build.codec == Codec::Opurs {
                continue;
            }
            let printed = self.start(build, "encode voice12k 5", 0)?;
            add("version", value(&printed, "version")?);
            if let Codec::Library(library) = build.codec {
                add("SHA-256", &sha256(&self.dir.join(LIBRARIES).join(library))?);
                add("package", origin(library).unwrap_or_default());
                continue;
            }
            if build.program.libopus == Libopus::Release {
                add("commit", RELEASE_COMMIT);
            }
            let program = format!("{PROGRAMS}/{} ", build.program.file);
            for (key, text) in &description.setup {
                if let Some(fact) = key.strip_prefix(&program) {
                    add(fact, text);
                }
            }
        }
        Ok(setup)
    }

    /// Makes the runs of a round for some of the files. Another build starts in each round.
    fn round(&self, platform: Platform, files: &[String], round: u32) -> Result<Vec<Run>, Error> {
        let builds = platform.builds_in(files);
        self.copy_builds(&builds, round)?;
        let first = round as usize % builds.len();
        let mut runs = Vec::new();
        for case in platform.cases() {
            let turns = builds.iter().cycle().skip(first).take(builds.len());
            let is_planned = |build: &&&Build| files.iter().any(|file| build.is_in(file, case));
            for build in turns.filter(is_planned) {
                let lines = self.start(build, case.arguments, case.passes)?;
                let count = |key| parse_count(value(&lines, key)?).ok_or(Error::NoCount(key));
                runs.push(Run {
                    round,
                    build: build.label.to_owned(),
                    case: case.arguments.to_owned(),
                    passes: case.passes,
                    input: value(&lines, "input")?.to_owned(),
                    nanoseconds: count("nanoseconds")?,
                    cycles: count("cycles")?,
                    instructions: count("instructions")?,
                    output: value(&lines, "output")?.to_owned(),
                });
            }
        }
        Ok(runs)
    }

    /// Copies the programs in the function order of the round, and the libraries.
    ///
    /// The speed of a program also depends on the memory pages of its file, and a copy gets other
    /// pages.
    fn copy_builds(&self, builds: &[&Build], round: u32) -> Result<(), Error> {
        let copies = self.copies();
        if copies.exists() {
            fs::remove_dir_all(&copies).map_err(Error::file(&copies))?;
        }
        fs::create_dir_all(&copies).map_err(Error::file(&copies))?;
        let copy =
            |from: PathBuf, to: &str| fs::copy(&from, copies.join(to)).map_err(Error::file(&from));
        for build in builds {
            let program = build.program.file;
            let file = format!("{program}.{}", round % ORDERS);
            if !copies.join(program).exists() {
                copy(self.dir.join(PROGRAMS).join(file), program)?;
            }
        }
        if builds
            .iter()
            .any(|build| matches!(build.codec, Codec::Library(_)))
        {
            let libraries = self.dir.join(LIBRARIES);
            for entry in fs::read_dir(&libraries).map_err(Error::file(&libraries))? {
                let entry = entry.map_err(Error::file(&libraries))?;
                copy(entry.path(), &entry.file_name().to_string_lossy())?;
            }
        }
        Ok(())
    }

    fn copies(&self) -> PathBuf {
        self.dir.join("copies")
    }

    /// Runs a case and returns the lines that `codec_cycles` prints.
    fn start(&self, build: &Build, case: &str, passes: u32) -> Result<String, Error> {
        let copies = env::current_dir()
            .map_err(Error::file("."))?
            .join(self.copies());
        let program = copies.join(build.program.file);
        let mut command = match self.core {
            Some(core) => {
                let mut taskset = Command::new("taskset");
                taskset.args(["-c", &core.to_string()]).arg(program);
                taskset
            }
            None => Command::new(program),
        };
        match build.codec {
            Codec::Opurs => command.arg("opurs"),
            Codec::Linked => command.arg("libopus"),
            Codec::Library(file) => command
                .arg("libopus")
                .arg("--library")
                .arg(copies.join(file)),
        };
        // Firefox's library for macOS needs another one from the same folder.
        command.env("DYLD_LIBRARY_PATH", &copies);
        command.args(case.split(' '));
        command.args(["--passes", &passes.to_string()]);
        command.arg("--vectors").arg(&self.vectors);
        run(&mut command)
    }
}

/// Compares the file of opurs with every file of C, as far as they are complete.
fn check_controls(platform: Platform, output: &Path) -> Result<(), Error> {
    let mut files = Vec::new();
    for file in platform.files() {
        let path = path(output, &file);
        if path.exists() {
            files.push(Data::read(&path)?);
        }
    }
    files.retain(Data::has_all_orders);
    let Some(opurs) = files.iter().find(|data| data.file == OPURS_FILE) else {
        return Ok(());
    };
    for data in &files {
        data.check_rows()?;
        data.compare_controls(opurs)?;
    }
    Ok(())
}

pub(crate) fn path(folder: &Path, file: &str) -> PathBuf {
    folder.join(file).with_extension("csv")
}

/// Returns the rest of the line starting with `key`.
fn value<'a>(lines: &'a str, key: &'static str) -> Result<&'a str, Error> {
    let line = |line: &'a str| line.strip_prefix(key)?.strip_prefix(' ');
    lines.lines().find_map(line).ok_or(Error::NoCount(key))
}

fn cpu() -> Result<String, Error> {
    let path = Path::new("/proc/cpuinfo");
    if !path.exists() {
        let mut sysctl = Command::new("sysctl");
        let name = run(sysctl.args(["-n", "machdep.cpu.brand_string"]))?;
        return Ok(name.trim().to_owned());
    }
    let info = fs::read_to_string(path).map_err(Error::file(path))?;
    let name = info
        .lines()
        .find_map(|line| line.strip_prefix("model name"));
    let name = name
        .unwrap_or_default()
        .trim_start_matches([' ', '\t', ':']);
    Ok(name.to_owned())
}
