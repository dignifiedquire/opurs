//! The programs, builds and cases of each platform.

use clap::{Args, ValueEnum};

use crate::error::Error;

/// Function orders of each program. Round `r` uses the order `r % ORDERS`.
pub(crate) const ORDERS: u32 = 8;
/// The file with the runs of all opurs builds, without its extension.
pub(crate) const OPURS_FILE: &str = "opurs";
/// Runs of C in every file, as a build and a case. They show how much the speed of the machine
/// differs between the sessions of two files.
const CONTROLS: [(&str, &str); 5] = [
    ("Chromium", "encode voice12k 5"),
    ("Chromium", "encode voice32k 5"),
    ("Chromium", "encode music64k 5"),
    ("Chromium", "decode voice32k 0"),
    ("Debian", "decode-lossy voice12k 5"),
];
/// The cases of the summary.
const SUMMARY: [&str; 8] = [
    "encode voice12k 10",
    "encode voice32k 10",
    "encode music64k 10",
    "encode music128k 10",
    "decode voice12k 0",
    "decode voice32k 0",
    "decode music64k 0",
    "decode music128k 0",
];
/// The build of C in the summary.
pub(crate) const SUMMARY_BUILD: &str = "Chromium";
/// Seconds of audio that `codec_cycles` codes in each pass.
const CLIP_SECONDS: u32 = 5;
/// The commit of this repository whose `libopus-sys` has libopus 1.6.1.
pub(crate) const RELEASE_COMMIT: &str = "8cb57a937d74f59f197e6803d92cfef7f03b9373";

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Platform {
    X86_64,
    Aarch64,
    I686,
}

impl Platform {
    pub(crate) fn new(target: &str) -> Result<Self, Error> {
        match target {
            "x86_64-unknown-linux-gnu" => Ok(Self::X86_64),
            "aarch64-apple-darwin" => Ok(Self::Aarch64),
            "i686-unknown-linux-gnu" => Ok(Self::I686),
            _ => Err(Error::Target(target.to_owned())),
        }
    }

    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::I686 => "i686",
        }
    }

    /// Returns all builds. The first one is opurs without DNN features.
    pub(crate) fn builds(self) -> &'static [Build] {
        match self {
            Self::X86_64 => X86_64_BUILDS,
            Self::Aarch64 => AARCH64_BUILDS,
            Self::I686 => I686_BUILDS,
        }
    }

    /// Returns the files with runs, without their extension.
    pub(crate) fn files(self) -> Vec<String> {
        let mut files: Vec<_> = self.builds().iter().map(Build::file).collect();
        files.sort_by_key(|file| file != OPURS_FILE);
        files.dedup();
        files
    }

    /// Returns the builds with runs in any of `files`.
    pub(crate) fn builds_in(self, files: &[String]) -> Vec<&'static Build> {
        let is_in_any = |build: &&Build| {
            self.cases()
                .any(|case| files.iter().any(|file| build.is_in(file, case)))
        };
        self.builds().iter().filter(is_in_any).collect()
    }

    /// Returns all builds with each of their cases.
    pub(crate) fn plan(self) -> impl Iterator<Item = (&'static Build, &'static Case)> {
        self.cases().flat_map(move |case| {
            let builds = self.builds().iter();
            let builds = builds.filter(|build| (build.covers)(case));
            builds.map(move |build| (build, case))
        })
    }

    /// Returns the controls, except for builds that the platform does not have.
    pub(crate) fn controls(self) -> impl Iterator<Item = (&'static Build, &'static Case)> {
        self.plan().filter(|(build, case)| build.is_control(case))
    }

    pub(crate) fn cases(self) -> impl Iterator<Item = &'static Case> {
        [CASES, DNN_CASES]
            .into_iter()
            .flat_map(move |cases| self.select(cases))
    }

    /// Returns the cases of the platform.
    pub(crate) fn select(self, cases: &'static [Case]) -> impl Iterator<Item = &'static Case> {
        cases.iter().filter(move |case| match self {
            Self::X86_64 => true,
            Self::Aarch64 => case.dnn.is_none(),
            Self::I686 => {
                let is_multistream = case.has_signal("surround") || case.has_signal("ambisonics");
                case.dnn.is_none() && !is_multistream
            }
        })
    }

    /// Returns the opurs build that `c` is compared with in `case`.
    pub(crate) fn opurs(self, c: &Build, case: &Case) -> Option<&'static Build> {
        let same_features = |build: &&Build| build.program == c.program && (build.covers)(case);
        self.opurs_builds()
            .find(same_features)
            .or_else(|| self.opurs_builds().next())
    }

    /// Returns the opurs builds. The first one with a case has no DNN features, unless the case
    /// needs them.
    pub(crate) fn opurs_builds(self) -> impl Iterator<Item = &'static Build> {
        let builds = self.builds().iter();
        builds.filter(|build| build.codec == Codec::Opurs)
    }
}

/// The builds to work on.
#[derive(Args)]
pub(crate) struct Selection {
    #[arg(value_enum, default_value_t = Side::All)]
    side: Side,
    /// A single build, such as `upstream`.
    #[arg(long, value_name = "BUILD")]
    only: Option<String>,
}

impl Selection {
    /// Returns the files of the selected builds.
    ///
    /// # Errors
    ///
    /// If the platform has no such build.
    pub(crate) fn files(&self, platform: Platform) -> Result<Vec<String>, Error> {
        let files = platform.files().into_iter().filter(|file| {
            let has_side = match self.side {
                Side::Opurs => file == OPURS_FILE,
                Side::C => file != OPURS_FILE,
                Side::All => true,
            };
            has_side && self.only.as_ref().is_none_or(|only| only == file)
        });
        let files: Vec<_> = files.collect();
        if files.is_empty() {
            return Err(Error::NoBuild(self.only.clone().unwrap_or_default()));
        }
        Ok(files)
    }
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Side {
    /// All builds of opurs.
    Opurs,
    /// All builds of libopus.
    C,
    All,
}

/// `codec_cycles` with opurs and a libopus.
#[derive(Debug, PartialEq)]
pub(crate) struct Program {
    pub(crate) file: &'static str,
    pub(crate) libopus: Libopus,
    /// The build in `scripts/shipped_flags.sh` whose flags libopus gets.
    pub(crate) flags: &'static str,
    pub(crate) features: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Libopus {
    /// The release 1.6.1.
    Release,
    /// The commit followed by opurs.
    Followed,
}

impl Libopus {
    /// Returns the folder for the sources with this libopus.
    pub(crate) fn folder(self) -> &'static str {
        match self {
            Self::Release => "release",
            Self::Followed => "followed",
        }
    }

    /// Returns the revision with the sources of this libopus.
    pub(crate) fn revision(self) -> &'static str {
        match self {
            Self::Release => RELEASE_COMMIT,
            Self::Followed => "HEAD",
        }
    }

    /// Returns the revisions and paths that decide what is compiled, and how.
    pub(crate) fn sources(self) -> [(&'static str, &'static str); 3] {
        [
            (self.revision(), "libopus-sys/opus"),
            (self.revision(), "libopus-sys/build.rs"),
            ("HEAD", "scripts/shipped_flags.sh"),
        ]
    }
}

const CHROMIUM: Program = Program {
    file: "chromium",
    libopus: Libopus::Release,
    flags: "chromium",
    features: "",
};

const CMAKE: Program = Program {
    file: "cmake",
    libopus: Libopus::Followed,
    flags: "cmake",
    features: "",
};

const FIXED: Program = Program {
    file: "fixed",
    libopus: Libopus::Release,
    flags: "fixed",
    features: "",
};

const DEBIAN: Program = Program {
    file: "debian",
    libopus: Libopus::Release,
    flags: "debian",
    features: "deep-plc,osce,builtin-weights",
};

const ARCH: Program = Program {
    file: "arch",
    libopus: Libopus::Release,
    flags: "arch",
    features: "dred,osce,builtin-weights",
};

/// A codec to measure, run by one of the programs.
#[derive(Debug)]
pub(crate) struct Build {
    pub(crate) label: &'static str,
    pub(crate) program: &'static Program,
    pub(crate) codec: Codec,
    pub(crate) covers: fn(&Case) -> bool,
}

impl Build {
    /// Returns the file with the runs, without its extension.
    pub(crate) fn file(&self) -> String {
        match self.codec {
            Codec::Opurs => OPURS_FILE.to_owned(),
            Codec::Linked | Codec::Library(_) => self.label.to_lowercase(),
        }
    }

    /// Returns true if a file has runs of this build and `case`.
    pub(crate) fn is_in(&self, file: &str, case: &Case) -> bool {
        (self.covers)(case) && (self.is_control(case) || self.file() == file)
    }

    fn is_control(&self, case: &Case) -> bool {
        CONTROLS.contains(&(self.label, case.arguments))
    }

    /// Returns the start of a line in a setup, for a fact about this build of C.
    pub(crate) fn setup_key(&self, fact: &str) -> String {
        format!("{} {fact}", self.label)
    }

    /// Returns the facts that are equal in all files with runs of this build of C.
    pub(crate) fn facts(&self) -> &'static [&'static str] {
        match self.codec {
            Codec::Library(_) => &["version", "SHA-256"],
            Codec::Opurs | Codec::Linked => &["version", "compiler", "flags"],
        }
    }

    pub(crate) fn has_dnn_features(&self) -> bool {
        !self.program.features.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Codec {
    Opurs,
    /// The libopus inside the program.
    Linked,
    /// A shared library, by its file.
    Library(&'static str),
}

const OPURS: Build = Build {
    label: "opurs",
    program: &CHROMIUM,
    codec: Codec::Opurs,
    covers: |case| case.dnn.is_none(),
};

const CHROMIUM_C: Build = Build {
    label: "Chromium",
    program: &CHROMIUM,
    codec: Codec::Linked,
    covers: |case| case.dnn.is_none(),
};

const UPSTREAM: Build = Build {
    label: "Upstream",
    program: &CMAKE,
    codec: Codec::Linked,
    covers: |case| case.dnn.is_none(),
};

const X86_64_BUILDS: &[Build] = &[
    OPURS,
    CHROMIUM_C,
    Build {
        label: "Firefox",
        program: &CHROMIUM,
        codec: Codec::Library("firefox.so"),
        covers: |case| case.dnn.is_none() && !case.has_signal("ambisonics"),
    },
    Build {
        label: "Debian",
        program: &DEBIAN,
        codec: Codec::Library("debian.so"),
        covers: |case| case.dnn != Some(Dnn::Dred),
    },
    Build {
        label: "Arch",
        program: &ARCH,
        codec: Codec::Library("arch.so"),
        covers: |case| case.dnn != Some(Dnn::BandwidthExtension),
    },
    Build {
        label: "Homebrew",
        program: &CHROMIUM,
        codec: Codec::Library("homebrew.so"),
        covers: |case| case.dnn.is_none(),
    },
    UPSTREAM,
    Build {
        label: "opurs with Debian's features",
        program: &DEBIAN,
        codec: Codec::Opurs,
        covers: |case| case.depends_on_dnn_features() && case.dnn != Some(Dnn::Dred),
    },
    Build {
        label: "opurs with Arch's features",
        program: &ARCH,
        codec: Codec::Opurs,
        covers: |case| case.depends_on_dnn_features() && case.dnn != Some(Dnn::BandwidthExtension),
    },
];

const AARCH64_BUILDS: &[Build] = &[
    OPURS,
    CHROMIUM_C,
    Build {
        label: "Firefox",
        program: &CHROMIUM,
        codec: Codec::Library("firefox.dylib"),
        covers: |case| !case.has_signal("ambisonics"),
    },
    Build {
        label: "Homebrew",
        program: &CHROMIUM,
        codec: Codec::Library("homebrew.dylib"),
        covers: |_| true,
    },
    UPSTREAM,
    Build {
        label: "Fixed-point",
        program: &FIXED,
        codec: Codec::Linked,
        covers: |_| true,
    },
];

const I686_BUILDS: &[Build] = &[OPURS, CHROMIUM_C];

/// A codec setting to measure.
#[derive(Debug)]
pub(crate) struct Case {
    /// The operation, the signal and the complexity, as `codec_cycles` takes them.
    pub(crate) arguments: &'static str,
    pub(crate) passes: u32,
    pub(crate) title: &'static str,
    /// The active DNN feature.
    dnn: Option<Dnn>,
}

impl Case {
    const fn new(arguments: &'static str, passes: u32, title: &'static str) -> Self {
        Self {
            arguments,
            passes,
            title,
            dnn: None,
        }
    }

    const fn with_dnn(self, dnn: Dnn) -> Self {
        Self {
            dnn: Some(dnn),
            ..self
        }
    }

    pub(crate) fn complexity(&self) -> &'static str {
        self.arguments.rsplit(' ').next().unwrap_or_default()
    }

    pub(crate) fn is_in_summary(&self) -> bool {
        SUMMARY.contains(&self.arguments)
    }

    /// Converts the nanoseconds of all passes to milliseconds for a second of audio.
    pub(crate) fn milliseconds(&self, nanoseconds: f64) -> f64 {
        nanoseconds / 1e6 / f64::from(self.passes * CLIP_SECONDS)
    }

    pub(crate) fn is_dnn(&self) -> bool {
        self.dnn.is_some()
    }

    /// Returns true if DNN features change the work, even while none of them is active.
    pub(crate) fn depends_on_dnn_features(&self) -> bool {
        let is_voice = self.arguments.starts_with("decode voice");
        self.dnn.is_some() || is_voice || self.arguments.starts_with("decode-lossy")
    }

    fn has_signal(&self, signal: &str) -> bool {
        self.arguments.split(' ').any(|word| word == signal)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Dnn {
    SpeechEnhancement,
    BandwidthExtension,
    DeepPlc,
    Dred,
}

pub(crate) const CASES: &[Case] = &[
    Case::new("encode voice12k 2", 20, "Encode voice, 12 kbps"),
    Case::new("encode voice12k 5", 20, "Encode voice, 12 kbps"),
    Case::new("encode voice12k 10", 20, "Encode voice, 12 kbps"),
    Case::new("encode voice32k 5", 20, "Encode voice, 32 kbps"),
    Case::new("encode voice32k 9", 20, "Encode voice, 32 kbps"),
    Case::new("encode voice32k 10", 20, "Encode voice, 32 kbps"),
    Case::new("encode voice10ms 5", 20, "Encode voice, 32 kbps, 10 ms"),
    Case::new("encode voice-fec 5", 20, "Encode voice, 32 kbps, FEC"),
    Case::new("encode voice16khz 5", 20, "Encode voice, 16 kbps, 16 kHz"),
    Case::new("encode music64k 2", 20, "Encode music, 64 kbps"),
    Case::new("encode music64k 5", 20, "Encode music, 64 kbps"),
    Case::new("encode music64k 9", 20, "Encode music, 64 kbps"),
    Case::new("encode music64k 10", 20, "Encode music, 64 kbps"),
    Case::new("encode music128k 5", 20, "Encode music, 128 kbps"),
    Case::new("encode music128k 10", 20, "Encode music, 128 kbps"),
    Case::new("encode music-cbr 5", 20, "Encode music, 128 kbps, CBR"),
    Case::new(
        "encode music-low-delay 5",
        20,
        "Encode music, 128 kbps, 5 ms",
    ),
    Case::new(
        "encode music-low-delay 10",
        20,
        "Encode music, 128 kbps, 5 ms",
    ),
    Case::new("encode surround 5", 6, "Encode 5.1, 256 kbps"),
    Case::new("encode surround 10", 6, "Encode 5.1, 256 kbps"),
    Case::new("encode ambisonics 5", 8, "Encode projection, 192 kbps"),
    Case::new("encode ambisonics 10", 8, "Encode projection, 192 kbps"),
    Case::new("decode voice12k 0", 60, "Decode voice, 12 kbps"),
    Case::new("decode voice32k 0", 60, "Decode voice, 32 kbps"),
    Case::new("decode voice10ms 0", 60, "Decode voice, 32 kbps, 10 ms"),
    Case::new("decode-lossy voice32k 0", 60, "Decode voice, 32 kbps, loss"),
    Case::new(
        "decode-lossy voice-fec 0",
        60,
        "Decode voice, 32 kbps, FEC, loss",
    ),
    Case::new("decode voice16khz 0", 60, "Decode voice, 16 kbps, 16 kHz"),
    Case::new("decode music64k 0", 60, "Decode music, 64 kbps"),
    Case::new("decode-lossy music64k 0", 60, "Decode music, 64 kbps, loss"),
    Case::new("decode music128k 0", 60, "Decode music, 128 kbps"),
    Case::new(
        "decode music-low-delay 0",
        60,
        "Decode music, 128 kbps, 5 ms",
    ),
    Case::new("decode surround 0", 20, "Decode 5.1, 256 kbps"),
    Case::new("decode ambisonics 0", 20, "Decode projection, 192 kbps"),
];

pub(crate) const DNN_CASES: &[Case] = &[
    Case::new("decode voice12k 6", 4, "Decode voice, 12 kbps, LACE")
        .with_dnn(Dnn::SpeechEnhancement),
    Case::new("decode voice12k 7", 2, "Decode voice, 12 kbps, NoLACE")
        .with_dnn(Dnn::SpeechEnhancement),
    Case::new(
        "decode-bwe voice12k 4",
        4,
        "Decode voice, 12 kbps, bandwidth extension",
    )
    .with_dnn(Dnn::BandwidthExtension),
    Case::new(
        "decode-lossy voice12k 5",
        4,
        "Decode voice, 12 kbps, loss, deep PLC",
    )
    .with_dnn(Dnn::DeepPlc),
    Case::new("encode-dred voice32k 10", 3, "Encode voice, 32 kbps, DRED").with_dnn(Dnn::Dred),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn opurs_for(build: &str, case: &str) -> &'static str {
        let build = X86_64_BUILDS.iter().find(|b| b.label == build).unwrap();
        let case = Platform::X86_64.cases().find(|c| c.arguments == case);
        Platform::X86_64.opurs(build, case.unwrap()).unwrap().label
    }

    #[test]
    fn dnn_libraries_meet_opurs_with_their_features() {
        let debian = "opurs with Debian's features";
        assert_eq!(opurs_for("Debian", "decode voice12k 7"), debian);
        assert_eq!(opurs_for("Debian", "decode voice12k 0"), debian);
        assert_eq!(opurs_for("Debian", "decode-lossy music64k 0"), debian);
        assert_eq!(opurs_for("Debian", "encode voice12k 5"), "opurs");
        assert_eq!(opurs_for("Upstream", "decode voice12k 0"), "opurs");
        assert_eq!(opurs_for("Chromium", "decode voice12k 0"), "opurs");
    }

    fn select(side: Side, only: Option<&str>) -> Result<Vec<String>, Error> {
        let only = only.map(str::to_owned);
        Selection { side, only }.files(Platform::X86_64)
    }

    #[test]
    fn selection_keeps_opurs_and_c_apart() {
        let all = Platform::X86_64.files();
        assert_eq!(select(Side::All, None).unwrap(), all);
        assert_eq!(select(Side::Opurs, None).unwrap(), all[..1]);
        assert_eq!(select(Side::C, None).unwrap(), all[1..]);
        assert_eq!(select(Side::C, Some("upstream")).unwrap(), ["upstream"]);
        assert!(matches!(
            select(Side::C, Some("opurs")),
            Err(Error::NoBuild(_))
        ));
    }

    #[test]
    fn opurs_needs_no_c_but_the_control() {
        let builds = Platform::X86_64.builds_in(&[OPURS_FILE.to_owned()]);
        let c = builds.iter().filter(|build| build.codec != Codec::Opurs);
        let c: Vec<_> = c.map(|build| build.label).collect();
        assert_eq!(c, ["Chromium", "Debian"]);
    }

    #[test]
    fn every_platform_has_the_cases_of_the_summary() {
        for platform in [Platform::X86_64, Platform::Aarch64, Platform::I686] {
            let cases = platform.cases().filter(|case| case.is_in_summary());
            assert_eq!(cases.count(), SUMMARY.len());
        }
    }

    #[test]
    fn controls_cover_every_kind_of_case() {
        for platform in [Platform::X86_64, Platform::Aarch64, Platform::I686] {
            let kinds = |cases: Vec<&Case>| {
                let is_plain = |operation| {
                    let mut plain = cases.iter().filter(|case| !case.is_dnn());
                    plain.any(|case| case.arguments.starts_with(operation))
                };
                let is_dnn = cases.iter().any(|case| case.is_dnn());
                [is_plain("encode"), is_plain("decode"), is_dnn]
            };
            let controls = platform.controls().map(|(_, case)| case).collect();
            assert_eq!(kinds(controls), kinds(platform.cases().collect()));
        }
    }

    #[test]
    fn every_file_has_the_controls() {
        for platform in [Platform::X86_64, Platform::Aarch64, Platform::I686] {
            for file in platform.files() {
                for (build, case) in platform.controls() {
                    assert!(build.is_in(&file, case), "{file}: {}", case.arguments);
                }
            }
        }
    }

    #[test]
    fn every_case_of_a_c_build_has_an_opurs_build() {
        for platform in [Platform::X86_64, Platform::Aarch64, Platform::I686] {
            for build in platform.builds() {
                for case in platform.cases().filter(|case| (build.covers)(case)) {
                    let opurs = platform.opurs(build, case).unwrap();
                    assert!((opurs.covers)(case), "{} {}", build.label, case.arguments);
                }
            }
        }
    }
}
