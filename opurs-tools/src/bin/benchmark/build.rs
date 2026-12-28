//! Builds `codec_cycles` with each libopus and in several function orders.

use std::{
    collections::HashMap,
    env, fs,
    fs::File,
    path::{Path, PathBuf},
    process::Command,
    time::SystemTime,
};

use clap::Args;

use crate::{
    data::Data,
    error::{Error, run},
    plan::{Libopus, ORDERS, Platform, Program},
    random::Random,
};

pub(crate) const LIBRARIES: &str = "libraries";
pub(crate) const PROGRAMS: &str = "programs";
/// The description of the programs, as a [`Data`] without runs.
pub(crate) const SETUP: &str = "setup.txt";

/// The tag of this repository whose `libopus-sys` has libopus 1.6.1.
const RELEASE_TAG: &str = "v0.3.0";

/// Settings that turn the release profile of the workspace into Cargo's default.
const DEFAULT_PROFILE: [(&str, &str); 3] = [
    ("CARGO_PROFILE_RELEASE_LTO", "false"),
    ("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "16"),
    ("CARGO_PROFILE_RELEASE_DEBUG", "false"),
];

#[derive(Args)]
pub(crate) struct Build {
    /// Folder for the sources and programs.
    #[arg(long, default_value = "target/benchmark")]
    dir: PathBuf,
    /// Target to build for. The default is this machine.
    #[arg(long)]
    target: Option<String>,
}

impl Build {
    pub(crate) fn run(&self) -> Result<(), Error> {
        let root = repository()?;
        let git = |arguments: &[&str]| run(Command::new("git").current_dir(&root).args(arguments));
        if !git(&["status", "--porcelain", "--untracked-files=no"])?.is_empty() {
            return Err(Error::Uncommitted(root));
        }
        let rustc = run(Command::new("rustc").arg("-vV"))?;
        let host = rustc.lines().find_map(|line| line.strip_prefix("host: "));
        let target = self.target.as_deref().or(host).unwrap_or_default();
        let platform = Platform::new(target)?;
        fs::create_dir_all(&self.dir).map_err(Error::file(&self.dir))?;
        let dir = self.dir.canonicalize().map_err(Error::file(&self.dir))?;
        // Without the description, `measure` cannot use programs of an earlier or a failed build.
        let description = dir.join(SETUP);
        if description.exists() {
            fs::remove_file(&description).map_err(Error::file(&description))?;
        }
        for libopus in [Libopus::Release, Libopus::Followed] {
            extract(&root, &dir, libopus)?;
        }
        let programs = dir.join(PROGRAMS);
        fs::create_dir_all(&programs).map_err(Error::file(&programs))?;
        for program in platform.programs() {
            println!("{}", program.file);
            self.build(&dir, program)?;
        }
        let compiler = format!("CC_{}", target.replace('-', "_"));
        let compiler = env::var(compiler).unwrap_or_else(|_| "cc".to_owned());
        let sources = dir.join(Libopus::Followed.folder());
        let line = |command: &mut Command| run(command).map(|text| first_line(&text));
        let mut setup = vec![
            ("commit", git(&["rev-parse", "HEAD"])?.trim().to_owned()),
            ("target", target.to_owned()),
            ("profile", "the default release profile of Cargo".to_owned()),
            ("rustc", first_line(&rustc)),
            ("cc", line(Command::new(compiler).arg("--version"))?),
            ("clang", line(Command::new("clang").arg("--version"))?),
            ("dependencies", dependencies(&sources)?),
        ];
        if let Ok(flags) = env::var("CFLAGS") {
            setup.push(("CFLAGS", flags));
        }
        let setup = setup
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value));
        let data = Data {
            setup: setup.collect(),
            ..Data::default()
        };
        data.write(&description)
    }

    /// Builds a program in its natural function order and in shuffled ones.
    fn build(&self, dir: &Path, program: &Program) -> Result<(), Error> {
        let sources = dir.join(program.libopus.folder());
        let order = dir.join("order.txt");
        let targets = dir.join("target").join(program.libopus.folder());
        let mut built = targets.join(format!("bench-{}", program.flags));
        built.extend(&self.target);
        let built = built.join("release/codec_cycles");
        let mut functions = Vec::new();
        for number in 0..ORDERS {
            Random::new(number.into()).shuffle(&mut functions);
            fs::write(&order, functions.join("\n") + "\n").map_err(Error::file(&order))?;
            // Cargo does not see that the order changed, so a new time makes it link again.
            let main = sources.join("opurs-tools/src/bin/codec_cycles/main.rs");
            let file = File::options().append(true).open(&main);
            file.and_then(|file| file.set_modified(SystemTime::now()))
                .map_err(Error::file(&main))?;
            let mut cargo = Command::new("bash");
            cargo.current_dir(&sources).arg("scripts/shipped_flags.sh");
            cargo.args([program.flags, "cargo", "rustc", "--release", "--quiet"]);
            cargo.args(["-p", "opurs-tools", "--bin", "codec_cycles"]);
            cargo.args(["--features", program.features]);
            if let Some(target) = &self.target {
                cargo.args(["--target", target]);
            }
            cargo.arg("--");
            for argument in order_arguments(&order) {
                cargo.args(["-C".to_owned(), format!("link-arg={argument}")]);
            }
            cargo.envs(DEFAULT_PROFILE).env_remove("RUSTFLAGS");
            cargo.env("CARGO_TARGET_DIR", &targets);
            run(&mut cargo)?;
            if number == 0 {
                functions = list_functions(&built)?;
                functions.sort_unstable();
                functions.dedup();
            } else {
                check_order(&built, &functions)?;
            }
            let copy = dir
                .join(PROGRAMS)
                .join(format!("{}.{number}", program.file));
            fs::copy(&built, copy).map_err(Error::file(&built))?;
        }
        Ok(())
    }
}

/// Writes the sources of the last commit, with the given libopus.
fn extract(root: &Path, dir: &Path, libopus: Libopus) -> Result<(), Error> {
    let sources = dir.join(libopus.folder());
    if sources.exists() {
        fs::remove_dir_all(&sources).map_err(Error::file(&sources))?;
    }
    let archive = |tree: &[&str]| {
        fs::create_dir_all(&sources).map_err(Error::file(&sources))?;
        let file = dir.join("sources.tar");
        let mut git = Command::new("git");
        git.current_dir(root).args(["archive", "-o"]).arg(&file);
        run(git.args(tree))?;
        // `-m` sets new times, because Cargo builds again only if a file is newer.
        run(Command::new("tar")
            .arg("-xmf")
            .arg(&file)
            .arg("-C")
            .arg(&sources))?;
        fs::remove_file(&file).map_err(Error::file(&file))
    };
    archive(&["HEAD"])?;
    if libopus == Libopus::Release {
        let folder = sources.join("libopus-sys");
        fs::remove_dir_all(&folder).map_err(Error::file(&folder))?;
        archive(&[RELEASE_TAG, "libopus-sys"])?;
    }
    let mut git = Command::new("git");
    git.current_dir(root)
        .args(["ls-files", "--others", "--ignored"]);
    let models = run(git.args(["--exclude-standard", "libopus-sys/opus/dnn"]))?;
    if models.is_empty() {
        return Err(Error::Missing {
            path: root.join("libopus-sys/opus/dnn/fargan_data.c"),
            step: "fetch",
        });
    }
    for file in models.lines().chain(["Cargo.lock"]) {
        let from = root.join(file);
        fs::copy(&from, sources.join(file)).map_err(Error::file(&from))?;
    }
    Ok(())
}

/// Returns the linker arguments for the function order in a file.
fn order_arguments(order: &Path) -> Vec<String> {
    let order = order.display();
    if env::consts::OS == "macos" {
        vec![format!("-Wl,-order_file,{order}")]
    } else {
        vec![
            "-fuse-ld=lld".to_owned(),
            format!("-Wl,--symbol-ordering-file={order}"),
            "-Wl,--no-warn-symbol-ordering".to_owned(),
        ]
    }
}

/// Returns the functions of a program by their address.
fn list_functions(program: &Path) -> Result<Vec<String>, Error> {
    let symbols = run(Command::new("nm").arg("-n").arg(program))?;
    let functions = symbols.lines().filter_map(|line| {
        let mut fields = line.split_whitespace().skip(1);
        let is_function = matches!(fields.next(), Some("t" | "T"));
        fields.next().filter(|_| is_function).map(str::to_owned)
    });
    Ok(functions.collect())
}

/// Checks that the linker placed the functions in the given order.
///
/// Some functions keep their place, such as those of the C runtime. Half of all neighbors are in
/// order by chance.
///
/// # Errors
///
/// If less than 90 percent of the neighbors are in order.
fn check_order(program: &Path, order: &[String]) -> Result<(), Error> {
    let positions = order.iter().enumerate();
    let positions: HashMap<&str, usize> = positions.map(|(i, name)| (name.as_str(), i)).collect();
    let functions = list_functions(program)?;
    let placed = functions
        .iter()
        .filter_map(|name| positions.get(name.as_str()));
    let neighbors = placed.clone().zip(placed.skip(1));
    let is_ordered: Vec<bool> = neighbors.map(|(first, second)| first <= second).collect();
    let ordered = is_ordered.iter().filter(|ordered| **ordered).count();
    let all = is_ordered.len();
    if all == 0 || ordered * 10 < all * 9 {
        return Err(Error::Order {
            program: program.to_owned(),
            ordered,
            all,
        });
    }
    Ok(())
}

/// Returns the versions of opurs's dependencies.
fn dependencies(sources: &Path) -> Result<String, Error> {
    let mut cargo = Command::new("cargo");
    cargo
        .current_dir(sources)
        .args(["tree", "-p", "opurs", "-e", "normal"]);
    let tree = run(cargo.args(["--depth", "1", "--prefix", "none", "-f", "{p}"]))?;
    Ok(tree.lines().skip(1).collect::<Vec<_>>().join(", "))
}

/// Returns the folder of the repository.
pub(crate) fn repository() -> Result<PathBuf, Error> {
    let root = run(Command::new("git").args(["rev-parse", "--show-toplevel"]))?;
    Ok(root.trim().into())
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or_default().to_owned()
}
