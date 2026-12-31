//! Builds `codec_time` with each libopus and in several function orders.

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
    plan::{Libopus, ORDERS, Platform, Program, Selection},
    random::Random,
};

pub(crate) const LIBRARIES: &str = "libraries";
pub(crate) const PROGRAMS: &str = "programs";
/// The description of the programs, as a [`Data`] without runs.
pub(crate) const SETUP: &str = "setup.txt";

/// Settings that turn the release profile of the workspace into Cargo's default.
const DEFAULT_PROFILE: [(&str, &str); 3] = [
    ("CARGO_PROFILE_RELEASE_LTO", "false"),
    ("CARGO_PROFILE_RELEASE_CODEGEN_UNITS", "16"),
    ("CARGO_PROFILE_RELEASE_DEBUG", "false"),
];

#[derive(Args)]
pub(crate) struct Build {
    #[command(flatten)]
    selection: Selection,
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
        // Programs from another commit would not fit the description.
        let folder = dir.join(PROGRAMS);
        if folder.exists() {
            fs::remove_dir_all(&folder).map_err(Error::file(&folder))?;
        }
        fs::create_dir_all(&folder).map_err(Error::file(&folder))?;
        for libopus in [Libopus::Release, Libopus::Followed] {
            extract(&root, &dir, libopus)?;
        }
        let sources = dir.join(Libopus::Followed.folder());
        let mut setup = vec![
            (
                "commit".to_owned(),
                git(&["rev-parse", "--short=12", "HEAD"])?,
            ),
            ("target".to_owned(), target.to_owned()),
            (
                "profile".to_owned(),
                "the default release profile of Cargo".to_owned(),
            ),
            ("rustc".to_owned(), first_line(&rustc)),
            ("dependencies".to_owned(), dependencies(&sources)?),
        ];
        let files = self.selection.files(platform)?;
        let mut programs: Vec<&Program> = Vec::new();
        for build in platform.builds_in(&files) {
            if !programs.contains(&build.program) {
                programs.push(build.program);
            }
        }
        for program in programs {
            println!("{}", program.file);
            self.build(&dir, program)?;
            let line = |key: &str| format!("{PROGRAMS}/{} {key}", program.file);
            let print = |arguments: &[&str]| {
                let mut bash = Command::new("bash");
                bash.current_dir(&root).args(["scripts/shipped_flags.sh"]);
                run(bash.arg(program.flags).args(arguments))
            };
            let compiler = format!(
                "${{CC_{}:-${{CC:-cc}}}} --version",
                target.replace('-', "_")
            );
            let compiler = print(&["sh", "-c", &compiler])?;
            setup.push((line("compiler"), first_line(&compiler)));
            setup.push((line("flags"), print(&["printenv", "CFLAGS"])?));
            for (revision, path) in program.libopus.sources() {
                setup.push((line(path), object(&root, revision, path)?));
            }
        }
        let lines = setup.into_iter();
        let lines = lines.map(|(key, value)| (key, value.trim().to_owned()));
        let data = Data {
            setup: lines.collect(),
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
        let built = built.join("release/codec_time");
        let mut functions = Vec::new();
        for number in 0..ORDERS {
            Random::new(number.into()).shuffle(&mut functions);
            fs::write(&order, functions.join("\n") + "\n").map_err(Error::file(&order))?;
            // Cargo does not see that the order changed, so a new time makes it link again.
            let main = sources.join("opurs-tools/src/bin/codec_time/main.rs");
            let file = File::options().append(true).open(&main);
            file.and_then(|file| file.set_modified(SystemTime::now()))
                .map_err(Error::file(&main))?;
            let mut cargo = Command::new("bash");
            cargo.current_dir(&sources).arg("scripts/shipped_flags.sh");
            cargo.args([program.flags, "cargo", "rustc", "--release", "--quiet"]);
            cargo.args(["-p", "opurs-tools", "--bin", "codec_time"]);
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
        archive(&[libopus.revision(), "libopus-sys"])?;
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

/// Returns the versions of the dependencies of opurs, as `codec_time` has them.
fn dependencies(sources: &Path) -> Result<String, Error> {
    let mut cargo = Command::new("cargo");
    cargo
        .current_dir(sources)
        .args(["tree", "-p", "opurs-shipped", "-e", "normal"]);
    let tree = run(cargo.args(["--depth", "1", "--prefix", "none", "-f", "{p}"]))?;
    Ok(tree.lines().skip(1).collect::<Vec<_>>().join(", "))
}

/// Returns the Git object of a file or folder in a revision.
pub(crate) fn object(root: &Path, revision: &str, path: &str) -> Result<String, Error> {
    let mut git = Command::new("git");
    git.current_dir(root).arg("rev-parse");
    let object = run(git.arg(format!("{revision}:{path}")))?;
    Ok(object.trim().to_owned())
}

/// Returns the folder of the repository.
pub(crate) fn repository() -> Result<PathBuf, Error> {
    let root = run(Command::new("git").args(["rev-parse", "--show-toplevel"]))?;
    Ok(root.trim().into())
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or_default().to_owned()
}
