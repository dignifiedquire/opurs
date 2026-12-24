//! Checks that `codec_cycles` gives opurs and libopus the same work.

use std::{path::Path, process::Command};

fn run(implementation: &str, operation: &str, signal: &str) -> String {
    let run = Command::new(env!("CARGO_BIN_EXE_codec_cycles"))
        .args([implementation, operation, signal, "5", "--passes", "1"])
        .arg("--vectors")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("../opus_newvectors"))
        .output()
        .unwrap();
    let error = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{operation} {signal}: {error}");
    let stdout = String::from_utf8(run.stdout).unwrap();
    let hash = stdout.lines().find_map(|line| line.strip_prefix("output "));
    hash.unwrap().to_owned()
}

#[test]
fn opurs_and_libopus_have_equal_output() {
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
            assert_eq!(opurs, libopus, "{operation} {signal}");
        }
    }
}
