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
        "voice12k",
        "voice32k",
        "music64k",
        "music128k",
        "surround",
        "ambisonics",
    ];
    for operation in ["encode", "decode", "decode-lossy"] {
        for signal in signals {
            let opurs = run("opurs", operation, signal);
            let libopus = run("libopus", operation, signal);
            assert_eq!(opurs[0], "frames 250", "{operation} {signal}");
            assert_eq!(opurs, libopus, "{operation} {signal}");
        }
    }
}
