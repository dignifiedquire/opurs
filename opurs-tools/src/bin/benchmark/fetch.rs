//! Downloads what the benchmark needs.

use std::{
    env::{self, consts::OS},
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use clap::Args;

use crate::{
    build::{LIBRARIES, repository},
    error::{Error, run},
};

#[derive(Args)]
pub(crate) struct Fetch {
    /// Folder for the libraries.
    #[arg(long, default_value = "target/benchmark")]
    dir: PathBuf,
}

const LINUX: &[Package] = &[
    // libopus0 1.6.1-1+b1 for amd64
    Package {
        url: "https://snapshot.debian.org/file/0298e3e1518d562949ff687791a1b7f1184ebcbd",
        sha256: "acaecc2535559bf7cc5050e484141154f997e9597b5c33a2e1ab538d6b1de4d0",
        archive: Archive::Deb,
        libraries: &[("./usr/lib/x86_64-linux-gnu/libopus.so.0.11.1", "debian.so")],
    },
    Package {
        url: "https://archive.archlinux.org/packages/o/opus/opus-1.6.1-1-x86_64.pkg.tar.zst",
        sha256: "191b1f303950e184bdbe12105d8cb06e69e727e8f9160cfdcf33105f70d05b46",
        archive: Archive::Tar,
        libraries: &[("usr/lib/libopus.so.0.11.1", "arch.so")],
    },
    // Homebrew's bottle of opus 1.6.1 for Linux on x86_64
    Package {
        url: "https://ghcr.io/v2/homebrew/core/opus/blobs/sha256:739c259ce69a8af064bb73412700615a4e76405344c186f056710201f6ffda7b",
        sha256: "739c259ce69a8af064bb73412700615a4e76405344c186f056710201f6ffda7b",
        archive: Archive::Tar,
        libraries: &[("opus/1.6.1/lib/libopus.so.0.11.1", "homebrew.so")],
    },
    Package {
        url: "https://archive.mozilla.org/pub/firefox/releases/162.0.2/linux-x86_64/en-US/firefox-162.0.2.tar.xz",
        sha256: "3d49013a713e8b3d17782bfc691fc1990f8a29b95c6548b6916b9c7a15106a31",
        archive: Archive::Tar,
        libraries: &[("firefox/libgkcodecs.so", "firefox.so")],
    },
];

const MACOS: &[Package] = &[
    // Homebrew's bottle of opus 1.6.1 for macOS 26 on aarch64
    Package {
        url: "https://ghcr.io/v2/homebrew/core/opus/blobs/sha256:5e8146a64fab2683ea447aaa7d0de0b1d717539b4cdabd1fedd4a510e4be0d1e",
        sha256: "5e8146a64fab2683ea447aaa7d0de0b1d717539b4cdabd1fedd4a510e4be0d1e",
        archive: Archive::Tar,
        libraries: &[("opus/1.6.1/lib/libopus.0.dylib", "homebrew.dylib")],
    },
    Package {
        url: "https://archive.mozilla.org/pub/firefox/releases/162.0.2/mac/en-US/Firefox%20162.0.2.dmg",
        sha256: "ee89a010cdb8febbc9883fa48b690f5c301971a0ea40050920242a50bacb62e6",
        archive: Archive::Dmg,
        libraries: &[
            (
                "Firefox.app/Contents/MacOS/libgkcodecs.dylib",
                "firefox.dylib",
            ),
            (
                "Firefox.app/Contents/MacOS/libmozglue.dylib",
                "libmozglue.dylib",
            ),
        ],
    },
];

impl Fetch {
    pub(crate) fn run(&self) -> Result<(), Error> {
        let packages = if OS == "macos" { MACOS } else { LINUX };
        for package in packages {
            package.fetch(&self.dir)?;
        }
        let root = repository()?;
        for (files, example) in [
            ("vectors", "opus_newvectors/testvector01.dec"),
            ("dnn", "libopus-sys/opus/dnn/fargan_data.c"),
        ] {
            if !root.join(example).exists() {
                let script = root.join("scripts/fetch_test_files.sh");
                run(Command::new("bash").arg(script).arg(files))?;
            }
        }
        Ok(())
    }
}

/// An archive with shipped libraries.
struct Package {
    url: &'static str,
    sha256: &'static str,
    archive: Archive,
    /// The path of each library in the archive, and the file it becomes.
    libraries: &'static [(&'static str, &'static str)],
}

impl Package {
    /// Downloads the package and copies its libraries to `dir`, unless they are there.
    fn fetch(&self, dir: &Path) -> Result<(), Error> {
        let libraries = dir.join(LIBRARIES);
        let mut files = self.libraries.iter().map(|(_, file)| libraries.join(file));
        if files.all(|file| file.exists()) {
            return Ok(());
        }
        let unpacked = dir.join("unpacked");
        for folder in [&libraries, &unpacked] {
            fs::create_dir_all(folder).map_err(Error::file(folder))?;
        }
        println!("{}", self.url);
        let archive = unpacked.join("archive");
        let mut curl = Command::new("curl");
        curl.args(["-fsSL", "--retry", "3", "--connect-timeout", "30"]);
        curl.args(["--speed-limit", "1000", "--speed-time", "60"]);
        curl.arg("-o").arg(&archive).arg(self.url);
        if self.url.starts_with("https://ghcr.io") {
            // The registry wants a token, and accepts any.
            curl.args(["-H", "Authorization: Bearer QQ=="]);
        }
        run(&mut curl)?;
        let actual = sha256(&archive)?;
        if actual != self.sha256 {
            return Err(Error::Checksum {
                path: archive,
                actual,
            });
        }
        self.unpack(&unpacked, &libraries)?;
        fs::remove_dir_all(&unpacked).map_err(Error::file(&unpacked))
    }

    /// Copies the libraries from the file `archive` in the folder `unpacked`.
    fn unpack(&self, unpacked: &Path, libraries: &Path) -> Result<(), Error> {
        let mut tar = Command::new("tar");
        tar.current_dir(unpacked).arg("-xf");
        match self.archive {
            Archive::Tar => {
                tar.arg("archive");
            }
            Archive::Deb => {
                let mut ar = Command::new("ar");
                run(ar
                    .current_dir(unpacked)
                    .args(["x", "archive", "data.tar.xz"]))?;
                tar.arg("data.tar.xz");
            }
            Archive::Dmg => {
                let image = env::temp_dir().join("opurs-benchmark-image");
                fs::create_dir_all(&image).map_err(Error::file(&image))?;
                let mut attach = Command::new("hdiutil");
                attach.args(["attach", "-quiet", "-readonly", "-nobrowse", "-mountpoint"]);
                run(attach.arg(&image).arg(unpacked.join("archive")))?;
                let copied = self.copy(&image, libraries);
                run(Command::new("hdiutil")
                    .args(["detach", "-quiet"])
                    .arg(&image))?;
                return copied;
            }
        }
        run(tar.args(self.libraries.iter().map(|(path, _)| path)))?;
        self.copy(unpacked, libraries)
    }

    fn copy(&self, unpacked: &Path, libraries: &Path) -> Result<(), Error> {
        for (path, file) in self.libraries {
            let from = unpacked.join(path);
            fs::copy(&from, libraries.join(file)).map_err(Error::file(&from))?;
        }
        Ok(())
    }
}

enum Archive {
    /// A compressed tar archive.
    Tar,
    /// A Debian package, with a tar archive inside.
    Deb,
    /// A disk image of macOS.
    Dmg,
}

/// Returns the address of the package with a library.
pub(crate) fn origin(library: &str) -> Option<&'static str> {
    let mut packages = LINUX.iter().chain(MACOS);
    let has_library =
        |package: &&Package| package.libraries.iter().any(|(_, file)| *file == library);
    packages.find(has_library).map(|package| package.url)
}

/// Returns the SHA-256 of a file.
pub(crate) fn sha256(path: &Path) -> Result<String, Error> {
    let output = run(Command::new("shasum").args(["-a", "256"]).arg(path))?;
    let sum = output.split(' ').next().unwrap_or_default();
    Ok(sum.to_owned())
}

#[cfg(all(test, unix))]
mod tests {
    use std::process;

    use super::*;

    #[test]
    fn fetch_keeps_only_an_archive_with_the_right_checksum() {
        let dir = env::temp_dir().join(format!("opurs-fetch-{}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("library"), "a library").unwrap();
        let mut tar = Command::new("tar");
        run(tar.current_dir(&dir).args(["-cf", "package", "library"])).unwrap();
        let sum = sha256(&dir.join("package")).unwrap();
        let fetch = |sha256: String, dir: &Path| {
            let url = format!("file://{}/package", dir.display());
            let package = Package {
                url: Box::leak(url.into_boxed_str()),
                sha256: Box::leak(sha256.into_boxed_str()),
                archive: Archive::Tar,
                libraries: &[("library", "copy.so")],
            };
            package.fetch(dir)
        };
        let copy = dir.join(LIBRARIES).join("copy.so");
        let result = fetch(sum.replace(|c: char| c != '0', "0"), &dir);
        assert!(matches!(result, Err(Error::Checksum { .. })));
        assert!(!copy.exists());
        fetch(sum, &dir).unwrap();
        assert_eq!(fs::read_to_string(copy).unwrap(), "a library");
        fs::remove_dir_all(dir).unwrap();
    }
}
