//! Compares the output of `opurs decode` with that of `opusdec` from opus-tools.

use std::{collections::BTreeSet, fs, process::Command};

use crate::opusinfo::{Tools, setup_files, setup_tools};

/// Files with other output on purpose, and the reason.
const KNOWN: &[(&str, &str)] = &[
    (
        "copy behind itself",
        "opusdec finds a gap in a single stream, not two streams",
    ),
    (
        "repeated start",
        "opusdec refuses the file, but the audio is intact",
    ),
    (
        "second stream without a start",
        "opusdec refuses the file, but the first stream is intact",
    ),
    (
        "missing page between the headers",
        "opusdec refuses the file, but the audio is intact",
    ),
];

/// The end of the output file, and options with the same meaning in both programs.
const ARGS: [(&str, &[&str]); 7] = [
    ("wav", &["--rate", "48000"]),
    ("raw", &["--rate", "48000", "--no-dither", "--gain", "20"]),
    ("raw", &["--rate", "48000", "--float", "--force-stereo"]),
    ("wav", &["--rate", "48000", "--float", "--gain", "-3.3"]),
    ("wav", &[]),
    ("raw", &["--rate", "44100", "--gain", "20"]),
    ("raw", &["--rate", "16000", "--float"]),
];

impl Tools {
    /// Returns the output of a program, or `None` if there is no output file.
    fn decode(&self, command: &mut Command, end: &str, args: &[&str]) -> Option<Vec<u8>> {
        let output = self.files.join(format!("output.{end}"));
        let _ = fs::remove_file(&output);
        let command = command.args(args).arg(self.files.join("file.opus"));
        command.arg(&output).output().unwrap();
        fs::read(output).ok()
    }
}

#[test]
#[ignore = "needs the programs of opus-tools in the folder OPUS_TOOLS"]
fn the_output_equals_that_of_opusdec() {
    let tools = setup_tools("opusdec");
    // Only the SSE code of opusdec adds the products of the resampler in the same order as ours.
    let variants = if cfg!(target_arch = "x86_64") { 7 } else { 4 };
    let (mut compared, mut differences, mut used) = (0, Vec::new(), BTreeSet::new());
    for (file, content) in setup_files(&tools) {
        fs::write(tools.files.join("file.opus"), content).unwrap();
        for (end, args) in &ARGS[..variants] {
            let mut opusdec = Command::new(tools.programs.join("opusdec"));
            let theirs = tools.decode(opusdec.arg("--quiet"), end, args);
            let mut opurs = Command::new(env!("CARGO_BIN_EXE_opurs"));
            let ours = tools.decode(opurs.arg("decode"), end, args);
            compared += 1;
            if theirs == ours {
                continue;
            }
            if KNOWN.iter().any(|(known, _)| *known == file) {
                used.insert(file.clone());
            } else {
                let [theirs, ours] = [theirs, ours].map(|data| data.map(|data| data.len()));
                differences.push(format!("{file} | {args:?} | {theirs:?} | {ours:?}"));
            }
        }
    }
    let unused = KNOWN.iter().filter(|(file, _)| !used.contains(*file));
    let unused = unused.collect::<Vec<_>>();
    println!("{compared} outputs compared");
    assert!(
        differences.is_empty() && unused.is_empty(),
        "file | options | length of opusdec | length of opurs\n{}\nno longer different: {unused:?}",
        differences.join("\n")
    );
}
