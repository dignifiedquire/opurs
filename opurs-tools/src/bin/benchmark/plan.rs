//! The programs, builds and cases of each platform.

use crate::error::Error;

/// Function orders of each program. Round `r` uses the order `r % ORDERS`.
pub(crate) const ORDERS: u32 = 8;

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

    pub(crate) fn programs(self) -> &'static [Program] {
        match self {
            Self::X86_64 => &[CHROMIUM, CMAKE, DEBIAN, ARCH],
            Self::Aarch64 => &[CHROMIUM, CMAKE, FIXED],
            Self::I686 => &[CHROMIUM],
        }
    }

    /// Returns the builds to run. The first one is opurs without DNN features.
    pub(crate) fn builds(self) -> &'static [Build] {
        match self {
            Self::X86_64 => X86_64_BUILDS,
            Self::Aarch64 => AARCH64_BUILDS,
            Self::I686 => I686_BUILDS,
        }
    }

    pub(crate) fn cases(self) -> impl Iterator<Item = &'static Case> {
        let (first, dnn): (&[Case], &[Case]) = match self {
            Self::X86_64 => (&[], DNN_CASES),
            Self::Aarch64 => (&[], &[]),
            Self::I686 => (I686_CASES, &[]),
        };
        let cases = CASES.iter().filter(move |case| {
            let is_multistream = case.has_signal("surround") || case.has_signal("ambisonics");
            self != Self::I686 || !is_multistream
        });
        first.iter().chain(cases).chain(dnn)
    }

    /// Returns the opurs build that `c` is compared with in `case`.
    pub(crate) fn opurs(self, c: &Build, case: &Case) -> Option<&'static Build> {
        let opurs = |build: &&Build| build.codec == Codec::Opurs;
        let builds = self.builds().iter().filter(opurs);
        let same_features = |build: &&Build| build.program == c.program && (build.covers)(case);
        builds
            .clone()
            .find(same_features)
            .or_else(|| builds.clone().next())
    }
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Dnn {
    SpeechEnhancement,
    BandwidthExtension,
    DeepPlc,
    Dred,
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

    pub(crate) fn is_dnn(&self) -> bool {
        self.dnn.is_some()
    }

    /// Returns true if DNN features change the work, even while none of them is active.
    pub(crate) fn depends_on_dnn_features(&self) -> bool {
        self.dnn.is_some() || self.arguments.starts_with("decode voice")
    }

    fn has_signal(&self, signal: &str) -> bool {
        self.arguments.split(' ').any(|word| word == signal)
    }
}

const CASES: &[Case] = &[
    Case::new("encode voice12k 5", 20, "Encode voice, 12 kbps"),
    Case::new("encode voice12k 10", 20, "Encode voice, 12 kbps"),
    Case::new("encode voice32k 5", 20, "Encode voice, 32 kbps"),
    Case::new("encode voice32k 10", 20, "Encode voice, 32 kbps"),
    Case::new("encode music64k 5", 20, "Encode music, 64 kbps"),
    Case::new("encode music64k 10", 20, "Encode music, 64 kbps"),
    Case::new("encode music128k 5", 20, "Encode music, 128 kbps"),
    Case::new("encode music128k 10", 20, "Encode music, 128 kbps"),
    Case::new("decode voice12k 0", 60, "Decode voice, 12 kbps"),
    Case::new("decode voice32k 0", 60, "Decode voice, 32 kbps"),
    Case::new("decode music64k 0", 60, "Decode music, 64 kbps"),
    Case::new("decode music128k 0", 60, "Decode music, 128 kbps"),
    Case::new("encode surround 5", 6, "Encode 5.1, 256 kbps"),
    Case::new("encode surround 10", 6, "Encode 5.1, 256 kbps"),
    Case::new("decode surround 0", 20, "Decode 5.1, 256 kbps"),
    Case::new("encode ambisonics 5", 8, "Encode projection, 192 kbps"),
    Case::new("encode ambisonics 10", 8, "Encode projection, 192 kbps"),
    Case::new("decode ambisonics 0", 20, "Decode projection, 192 kbps"),
];

const I686_CASES: &[Case] = &[
    Case::new("encode voice12k 2", 20, "Encode voice, 12 kbps"),
    Case::new("encode music64k 2", 20, "Encode music, 64 kbps"),
];

const DNN_CASES: &[Case] = &[
    Case::new("decode voice12k 6", 4, "LACE").with_dnn(Dnn::SpeechEnhancement),
    Case::new("decode voice12k 7", 2, "NoLACE").with_dnn(Dnn::SpeechEnhancement),
    Case::new("decode-bwe voice12k 4", 4, "Bandwidth extension").with_dnn(Dnn::BandwidthExtension),
    Case::new(
        "decode-lossy voice12k 5",
        4,
        "Deep PLC, every fifth packet lost",
    )
    .with_dnn(Dnn::DeepPlc),
    Case::new("encode-dred voice32k 10", 3, "DRED encoding").with_dnn(Dnn::Dred),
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
        assert_eq!(opurs_for("Debian", "encode voice12k 5"), "opurs");
        assert_eq!(opurs_for("Upstream", "decode voice12k 0"), "opurs");
        assert_eq!(opurs_for("Chromium", "decode voice12k 0"), "opurs");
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
