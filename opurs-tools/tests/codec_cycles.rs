//! Checks that `codec_cycles` gives opurs and libopus the same work.

use std::{path::Path, process::Command};

fn run(implementation: &str, operation: &str, signal: &str) -> Vec<String> {
    let run = Command::new(env!("CARGO_BIN_EXE_codec_cycles"))
        .args([implementation, operation, signal, "5", "--passes", "0"])
        .arg("--vectors")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../opus_newvectors"))
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{operation} {signal}: {error}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    let lines = stdout.lines().filter(|line| !line.starts_with("version "));
    lines.map(str::to_owned).collect()
}

#[test]
fn opurs_and_libopus_code_the_whole_clip_alike() {
    let signals = [
        ("voice12k", 250),
        ("voice32k", 250),
        ("voice10ms", 500),
        ("voice-fec", 250),
        ("voice16khz", 250),
        ("music64k", 250),
        ("music128k", 250),
        ("music-cbr", 250),
        ("music-low-delay", 1000),
        ("surround", 250),
        ("ambisonics", 250),
    ];
    for operation in ["encode", "decode", "decode-lossy"] {
        for (signal, frames) in signals {
            let opurs = run("opurs", operation, signal);
            let libopus = run("libopus", operation, signal);
            assert_eq!(opurs[0], format!("frames {frames}"), "{operation} {signal}");
            assert_eq!(opurs, libopus, "{operation} {signal}");
        }
    }
}

#[test]
fn input_differs_with_the_settings_of_a_signal() {
    let input = |signal| run("opurs", "encode", signal)[1].clone();
    assert!(input("music128k").starts_with("input "));
    assert_ne!(input("music128k"), input("music-cbr"));
    assert_ne!(input("voice32k"), input("voice-fec"));
}
