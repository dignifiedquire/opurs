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
    plan::{Build, Codec, ORDERS, Platform},
};

#[derive(Args)]
pub(crate) struct Measure {
    /// File for the runs. New rounds follow the ones in it.
    output: PathBuf,
    /// Folder of the programs and libraries.
    #[arg(long, default_value = "target/benchmark")]
    dir: PathBuf,
    /// Directory of the IETF test vectors.
    #[arg(long, default_value = "opus_newvectors")]
    vectors: PathBuf,
    /// Times every build runs every case.
    #[arg(long, default_value_t = ORDERS)]
    rounds: u32,
    /// Measures this round again, if something else disturbed it.
    #[arg(long, requires = "reason", conflicts_with = "rounds")]
    replace: Option<u32>,
    /// What disturbed the replaced round. The file keeps it.
    #[arg(long, requires = "replace")]
    reason: Option<String>,
    /// CPU for all runs, on Linux. The default is any CPU.
    #[arg(long)]
    core: Option<u32>,
}

impl Measure {
    pub(crate) fn run(&self) -> Result<(), Error> {
        let setup = Data::read(&self.dir.join(SETUP))?;
        let platform = setup.platform()?;
        let mut data = Data {
            setup: self.setup(platform, setup.setup)?,
            ..Data::default()
        };
        if self.output.exists() {
            let old = Data::read(&self.output)?;
            old.check()?;
            check_setup(&old, &data)?;
            data = old;
        }
        let rounds = match self.replace {
            Some(round) if round >= data.rounds() => return Err(Error::NoRound(round)),
            Some(round) => round..round + 1,
            None => data.rounds()..data.rounds() + self.rounds,
        };
        for round in rounds {
            let start = Instant::now();
            let runs = self.round(platform, round)?;
            let position = data.runs.iter().take_while(|run| run.round < round).count();
            data.runs.retain(|run| run.round != round);
            data.runs.splice(position..position, runs);
            if let Some(reason) = &self.reason {
                data.replaced.push(format!("round {round}: {reason}"));
            }
            data.check()?;
            data.write(&self.output)?;
            println!("round {round}: {} s", start.elapsed().as_secs());
        }
        Ok(())
    }

    /// Adds the machine and the libraries to the lines that `benchmark build` wrote.
    fn setup(
        &self,
        platform: Platform,
        mut setup: Vec<(String, String)>,
    ) -> Result<Vec<(String, String)>, Error> {
        setup.push(("cpu".into(), cpu()?));
        setup.push((
            "system".into(),
            run(Command::new("uname").arg("-sr"))?.trim().into(),
        ));
        if let Some(core) = self.core {
            setup.push(("core".into(), core.to_string()));
        }
        self.copy_builds(platform, 0)?;
        for build in platform.builds() {
            if build.codec == Codec::Opurs {
                continue;
            }
            let lines = self.start(build, "encode voice12k 5", 0)?;
            let version = value(&lines, "version").unwrap_or_default();
            setup.push((format!("{} version", build.label), version.into()));
            if let Codec::Library(file) = build.codec {
                let sha256 = sha256(&self.dir.join(LIBRARIES).join(file))?;
                setup.push((format!("{} SHA-256", build.label), sha256));
                let origin = origin(file).unwrap_or_default();
                setup.push((format!("{} origin", build.label), origin.into()));
            }
        }
        Ok(setup)
    }

    /// Runs every case with every build. Another build starts in each round.
    fn round(&self, platform: Platform, round: u32) -> Result<Vec<Run>, Error> {
        self.copy_builds(platform, round)?;
        let builds = platform.builds();
        let first = round as usize % builds.len();
        let mut runs = Vec::new();
        for case in platform.cases() {
            let turns = builds.iter().cycle().skip(first).take(builds.len());
            for build in turns.filter(|build| (build.covers)(case)) {
                let lines = self.start(build, case.arguments, case.passes)?;
                let count = |key| value(&lines, key).and_then(|value| value.parse().ok());
                let run = Run {
                    round,
                    build: build.label.to_owned(),
                    case: case.arguments.to_owned(),
                    passes: case.passes,
                    cycles: count("cycles").ok_or(Error::NoCount)?,
                    instructions: count("instructions").ok_or(Error::NoCount)?,
                    output: value(&lines, "output").ok_or(Error::NoCount)?.to_owned(),
                };
                runs.push(run);
            }
        }
        Ok(runs)
    }

    /// Copies the programs in the function order of the round, and the libraries.
    ///
    /// The speed of a program also depends on the memory pages of its file, and a copy gets other
    /// pages.
    fn copy_builds(&self, platform: Platform, round: u32) -> Result<(), Error> {
        let copies = self.copies();
        if copies.exists() {
            fs::remove_dir_all(&copies).map_err(Error::file(&copies))?;
        }
        fs::create_dir_all(&copies).map_err(Error::file(&copies))?;
        let copy =
            |from: PathBuf, to: &str| fs::copy(&from, copies.join(to)).map_err(Error::file(&from));
        for program in platform.programs() {
            let file = format!("{}.{}", program.file, round % ORDERS);
            copy(self.dir.join(PROGRAMS).join(file), program.file)?;
        }
        if platform
            .builds()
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

/// Checks that `new` comes from the programs, libraries and machine of `old`.
fn check_setup(old: &Data, new: &Data) -> Result<(), Error> {
    if old.setup == new.setup {
        return Ok(());
    }
    let mut lines = old.setup.iter().zip(&new.setup);
    let different = lines.find(|(old, new)| old != new);
    let ((_, old), (key, new)) = different
        .map(|(a, b)| (a.clone(), b.clone()))
        .unwrap_or_default();
    Err(Error::OtherSetup { key, old, new })
}

/// Returns the rest of the line starting with `key`.
fn value<'a>(lines: &'a str, key: &str) -> Option<&'a str> {
    let line = |line: &'a str| line.strip_prefix(key)?.strip_prefix(' ');
    lines.lines().find_map(line)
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
