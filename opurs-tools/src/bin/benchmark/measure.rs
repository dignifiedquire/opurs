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
    data::{Data, Run},
    error::{Error, run},
    fetch::{origin, sha256},
    plan::{Build, Codec, Libopus, OPURS_FILE, ORDERS, Platform, RELEASE_TAG, Selection},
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
    /// Rounds to have in the end. Only missing runs are made.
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
            let runs = self.round(platform, &builds, round, &files)?;
            if runs.is_empty() {
                continue;
            }
            for data in &mut files {
                data.add(platform, &runs);
                data.check_rows()?;
            }
            for data in &files {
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
        let path_of = |file| path(output, file);
        if self.new || !path_of(file).exists() {
            return Ok(Data {
                file: file.to_owned(),
                setup,
                ..Data::default()
            });
        }
        let mut data = Data::read(&path_of(file))?;
        data.merge_setup(setup)?;
        let opurs = path_of(OPURS_FILE);
        let opurs = opurs.exists().then(|| Data::read(&opurs)).transpose()?;
        let rows = data.runs.len();
        data.remove_stale(platform, opurs.as_ref());
        let stale = rows - data.runs.len();
        if stale > 0 {
            println!("{file}: {stale} runs had other input or are not in the plan any more");
        }
        Ok(data)
    }

    /// Returns the setup of the runs in a file.
    fn setup(
        &self,
        platform: Platform,
        file: &str,
        description: &Data,
    ) -> Result<Vec<(String, String)>, Error> {
        let line = |key: &str, value: &str| (key.to_owned(), value.trim().to_owned());
        let mut setup = vec![
            line("cpu", &cpu()?),
            line("system", &run(Command::new("uname").arg("-sr"))?),
            line(
                "core",
                &self
                    .core
                    .map_or_else(|| "any".to_owned(), |core| core.to_string()),
            ),
        ];
        let mut builds = platform.builds().iter();
        let build = builds.find(|build| build.file() == file && build.codec != Codec::Opurs);
        let Some(build) = build else {
            let lines = description.setup.iter();
            let lines = lines.filter(|(key, _)| !key.starts_with(PROGRAMS));
            setup.extend(lines.cloned());
            return Ok(setup);
        };
        setup.push(line("commit", &description.setting("commit")?));
        setup.push(line("target", &description.setting("target")?));
        let printed = self.start(build, "encode voice12k 5", 0)?;
        setup.push(line("version", value(&printed, "version")?));
        if let Codec::Library(library) = build.codec {
            let sha256 = sha256(&self.dir.join(LIBRARIES).join(library))?;
            setup.push(line("SHA-256", &sha256));
            setup.push(line("package", origin(library).unwrap_or_default()));
            return Ok(setup);
        }
        if build.program.libopus == Libopus::Release {
            setup.push(line("tag", RELEASE_TAG));
        }
        let program = format!("{PROGRAMS}/{} ", build.program.file);
        let lines = description.setup.iter();
        let lines = lines.filter_map(|(key, value)| Some(line(key.strip_prefix(&program)?, value)));
        setup.extend(lines);
        Ok(setup)
    }

    /// Makes the runs missing in any of the files. Another build starts in each round.
    fn round(
        &self,
        platform: Platform,
        builds: &[&Build],
        round: u32,
        files: &[Data],
    ) -> Result<Vec<Run>, Error> {
        let is_missing =
            |build: &Build, case| files.iter().any(|data| data.lacks(round, build, case));
        let mut cases = platform.cases();
        if !cases.any(|case| builds.iter().any(|build| is_missing(build, case))) {
            return Ok(Vec::new());
        }
        self.copy_builds(builds, round)?;
        let first = round as usize % builds.len();
        let mut runs = Vec::new();
        for case in platform.cases() {
            let turns = builds.iter().cycle().skip(first).take(builds.len());
            for build in turns.filter(|build| is_missing(build, case)) {
                let lines = self.start(build, case.arguments, case.passes)?;
                let count = |key| {
                    let count = value(&lines, key)?.parse();
                    count.map_err(|_| Error::NoCount(key))
                };
                runs.push(Run {
                    round,
                    build: build.label.to_owned(),
                    case: case.arguments.to_owned(),
                    passes: case.passes,
                    input: value(&lines, "input")?.to_owned(),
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

/// Compares the control of opurs with that of every complete file of C.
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
    files.iter().try_for_each(|data| data.check_control(opurs))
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
