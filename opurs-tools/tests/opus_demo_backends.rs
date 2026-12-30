mod test_common;

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use test_common::signal::{Signal, render};

const RATE: i32 = 48_000;
const CHANNELS: usize = 2;

struct Workspace {
    dir: PathBuf,
    runs: usize,
}

impl Workspace {
    fn output(&mut self) -> PathBuf {
        self.runs += 1;
        self.dir.join(format!("out{}", self.runs))
    }
}

fn setup_workspace(test: &str) -> Workspace {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("opus_demo_backends")
        .join(test);
    fs::create_dir_all(&dir).unwrap();
    Workspace { dir, runs: 0 }
}

fn setup_pcm(workspace: &Workspace) -> PathBuf {
    let segments = [
        (
            Signal::Sine {
                hz: 440,
                amplitude: 8000,
            },
            14_400,
        ),
        (Signal::Noise { amplitude: 3000 }, 14_400),
        (Signal::Silence, 4_800),
        (
            Signal::Square {
                hz: 220,
                amplitude: 6000,
            },
            14_400,
        ),
    ];
    let mut t = 0;
    let bytes: Vec<u8> = segments
        .iter()
        .flat_map(|(signal, frames)| render(signal, *frames, CHANNELS, RATE, &mut t))
        .flat_map(i16::to_le_bytes)
        .collect();
    let path = workspace.dir.join("input.raw");
    fs::write(&path, bytes).unwrap();
    path
}

fn run_demo(backend: &str, args: &[&str], input: &Path, output: &Path) -> Vec<u8> {
    let run = Command::new(env!("CARGO_BIN_EXE_opus_demo"))
        .args(["--backend", backend])
        .args(args)
        .arg(input)
        .arg(output)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "opus_demo --backend {backend} {args:?} failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    fs::read(output).unwrap()
}

#[cfg(all(
    any(feature = "deep-plc", feature = "osce"),
    not(feature = "builtin-weights")
))]
fn join_model_files() -> Vec<u8> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../opurs-weights/data");
    let mut files: Vec<PathBuf> = fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "bin"))
        .collect();
    files.sort();
    files
        .iter()
        .flat_map(|path| fs::read(path).unwrap())
        .collect()
}

fn assert_backends_agree(workspace: &mut Workspace, args: &[&str], input: &Path) -> Vec<u8> {
    let rust = run_demo("rust", args, input, &workspace.output());
    let c = run_demo("c", args, input, &workspace.output());
    assert!(rust == c, "the backends differ for {args:?}");
    rust
}

fn assert_option_applies(workspace: &mut Workspace, base: &[&str], option: &[&str], input: &Path) {
    let without = run_demo("rust", base, input, &workspace.output());
    let args: Vec<&str> = base.iter().chain(option).copied().collect();
    let with = assert_backends_agree(workspace, &args, input);
    assert!(with != without, "{option:?} does not change the output");
}

#[test]
fn loss_simulation_matches_between_backends() {
    let mut workspace = setup_workspace("loss");
    let input = setup_pcm(&workspace);
    let lossfile = workspace.dir.join("loss.txt");
    fs::write(&lossfile, "0 1 1 0 0 1\n0 0 1 1 1 0\n").unwrap();
    let lossfile = lossfile.to_str().unwrap();
    let voip = ["enc-dec", "voip", "16000", "1", "16000", "--inbandfec"];
    assert_option_applies(&mut workspace, &voip, &["--loss", "10"], &input);
    assert_option_applies(&mut workspace, &voip, &["--lossfile", lossfile], &input);
    assert_option_applies(
        &mut workspace,
        &["enc-dec", "audio", "48000", "2", "32000", "--loss", "5"],
        &["--random-fec"],
        &input,
    );
    assert_option_applies(
        &mut workspace,
        &["enc-dec", "audio", "48000", "2", "32000"],
        &["--random-framesize"],
        &input,
    );
    let encode = ["enc", "voip", "16000", "1", "16000", "--loss", "10"];
    assert_option_applies(&mut workspace, &encode, &["--enc-loss"], &input);
    let bitstream = workspace.output();
    fs::write(
        &bitstream,
        run_demo("c", &encode, &input, &workspace.output()),
    )
    .unwrap();
    assert_option_applies(
        &mut workspace,
        &["dec", "16000", "1"],
        &["--loss", "20"],
        &bitstream,
    );
    assert_option_applies(
        &mut workspace,
        &["dec", "16000", "1"],
        &["--lossfile", lossfile],
        &bitstream,
    );
}

#[test]
fn sample_formats_match_between_backends() {
    let mut workspace = setup_workspace("formats");
    let input = setup_pcm(&workspace);
    let encode_decode = ["enc-dec", "audio", "48000", "2", "64000"];
    let encode = ["enc", "audio", "48000", "2", "64000"];
    for format in ["24", "f32"] {
        assert_option_applies(
            &mut workspace,
            &encode_decode,
            &["--format", format],
            &input,
        );
        assert_option_applies(&mut workspace, &encode, &["--format", format], &input);
    }
    let bitstream = workspace.output();
    fs::write(
        &bitstream,
        run_demo("c", &encode, &input, &workspace.output()),
    )
    .unwrap();
    for format in ["24", "f32"] {
        assert_option_applies(
            &mut workspace,
            &["dec", "48000", "2"],
            &["--format", format],
            &bitstream,
        );
    }
}

#[test]
fn bitrate_sweep_matches_between_backends() {
    let mut workspace = setup_workspace("sweep");
    let input = setup_pcm(&workspace);
    let base = ["enc-dec", "audio", "48000", "2", "16000"];
    assert_option_applies(&mut workspace, &base, &["--sweep", "1000"], &input);
    assert_option_applies(
        &mut workspace,
        &base,
        &["--sweep", "4000", "--sweep-max", "40000"],
        &input,
    );
    assert_option_applies(
        &mut workspace,
        &["enc", "audio", "48000", "2", "64000"],
        &["--sweep", "-800"],
        &input,
    );
}

#[test]
fn mode_tests_match_between_backends() {
    let mut workspace = setup_workspace("mode_tests");
    let input = setup_pcm(&workspace);
    let base = ["enc-dec", "audio", "48000", "2", "48000"];
    for test in [
        "--celt-test",
        "--celt-hq-test",
        "--silk8k-test",
        "--silk12k-test",
        "--silk16k-test",
        "--hybrid24k-test",
        "--hybrid48k-test",
        "--silk-bw-switch-test",
    ] {
        assert_option_applies(&mut workspace, &base, &[test], &input);
    }
    assert_option_applies(
        &mut workspace,
        &["enc", "audio", "48000", "1", "48000"],
        &["--celt-test"],
        &input,
    );
}

#[test]
fn silk_random_switching_matches_between_backends() {
    let mut workspace = setup_workspace("silk_random_switching");
    let input = setup_pcm(&workspace);
    assert_option_applies(
        &mut workspace,
        &["enc-dec", "voip", "16000", "1", "16000"],
        &["--silk-random-switching", "5"],
        &input,
    );
}

#[test]
fn delayed_decision_matches_between_backends() {
    let mut workspace = setup_workspace("delayed_decision");
    let input = setup_pcm(&workspace);
    assert_option_applies(
        &mut workspace,
        &[
            "enc-dec",
            "audio",
            "48000",
            "2",
            "64000",
            "--framesize",
            "10",
        ],
        &["--delayed-decision"],
        &input,
    );
}

#[cfg(all(feature = "osce", feature = "builtin-weights"))]
#[test]
fn osce_bwe_matches_between_backends() {
    let mut workspace = setup_workspace("osce_bwe");
    let input = setup_pcm(&workspace);
    assert_option_applies(
        &mut workspace,
        &[
            "enc-dec",
            "voip",
            "48000",
            "1",
            "16000",
            "--bandwidth",
            "WB",
        ],
        &["--enable-osce-bwe"],
        &input,
    );
}

#[cfg(all(feature = "dred", feature = "builtin-weights"))]
#[test]
fn dred_matches_between_backends() {
    let mut workspace = setup_workspace("dred");
    let input = setup_pcm(&workspace);
    assert_option_applies(
        &mut workspace,
        &["enc-dec", "voip", "16000", "1", "24000", "--loss", "20"],
        &["--dred", "20"],
        &input,
    );
}

#[cfg(all(
    any(feature = "deep-plc", feature = "osce"),
    not(feature = "builtin-weights")
))]
#[test]
fn weights_file_matches_between_backends() {
    let mut workspace = setup_workspace("weights");
    let input = setup_pcm(&workspace);
    let weights = workspace.dir.join("weights.bin");
    fs::write(&weights, join_model_files()).unwrap();
    let weights = weights.to_str().unwrap();
    let base = [
        "enc-dec",
        "voip",
        "16000",
        "1",
        "24000",
        "--loss",
        "20",
        "--dec-complexity",
        "6",
    ];
    let option = ["--weights", weights];
    assert_option_applies(&mut workspace, &base, &option, &input);
    #[cfg(feature = "dred")]
    assert_option_applies(
        &mut workspace,
        &[&base[..], &option].concat(),
        &["--dred", "20"],
        &input,
    );
}

#[cfg(feature = "qext")]
#[test]
fn qext_matches_between_backends() {
    let mut workspace = setup_workspace("qext");
    let input = setup_pcm(&workspace);
    assert_option_applies(
        &mut workspace,
        &["enc-dec", "audio", "96000", "2", "256000"],
        &["--qext"],
        &input,
    );
    let encode = ["enc", "audio", "96000", "2", "256000", "--qext"];
    let mut stream = run_demo("c", &encode, &input, &workspace.output());
    let mut position = 0;
    while let Some(header) = stream.get_mut(position..position + 8) {
        let len = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        header[4..].fill(0);
        position += 8 + len;
    }
    let bitstream = workspace.output();
    fs::write(&bitstream, stream).unwrap();
    assert_option_applies(
        &mut workspace,
        &["dec", "96000", "2"],
        &["--ignore-extensions"],
        &bitstream,
    );
}
