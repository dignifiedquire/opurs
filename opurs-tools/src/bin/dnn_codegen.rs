//! Writes the DNN models of the C library to the data files of `opurs-weights`.
//!
//! Usage:
//!   cargo run -p opurs-tools --features dnn --bin dnn_codegen

#![deny(
    clippy::expect_used,
    clippy::panic,
    clippy::todo,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::unwrap_used
)]

use std::{
    fs, io,
    path::{Path, PathBuf},
    process::ExitCode,
};

use opurs::internals::parse_weights;

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error("the weights for {file} do not parse")]
    Parse { file: &'static str },
    #[error("writing {path}: {source}")]
    Write { path: PathBuf, source: io::Error },
}

/// A model, and the functions of the C library that write it.
struct ModelDesc {
    /// File in the data folder of `opurs-weights`.
    file: &'static str,
    /// FFI function to get blob size.
    ffi_size: unsafe extern "C" fn() -> i32,
    /// FFI function to write blob.
    ffi_write: unsafe extern "C" fn(*mut u8) -> i32,
}

#[allow(unsafe_code, reason = "calls the C reference library")]
fn get_model_blob(desc: &ModelDesc) -> Vec<u8> {
    // SAFETY: every `ModelDesc` pairs the two functions of one model. The size function takes no
    // arguments, and the write function fills exactly that many bytes, the length of `buf`.
    unsafe {
        let size = (desc.ffi_size)() as usize;
        let mut buf = vec![0u8; size];
        let written = (desc.ffi_write)(buf.as_mut_ptr()) as usize;
        assert_eq!(size, written, "blob size mismatch for {}", desc.file);
        buf
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Error> {
    let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../opurs-weights/data");

    let models = [
        ModelDesc {
            file: "pitchdnn.bin",
            ffi_size: libopus_sys::opus_dnn_pitchdnn_blob_size,
            ffi_write: libopus_sys::opus_dnn_pitchdnn_write,
        },
        ModelDesc {
            file: "fargan.bin",
            ffi_size: libopus_sys::opus_dnn_fargan_blob_size,
            ffi_write: libopus_sys::opus_dnn_fargan_write,
        },
        ModelDesc {
            file: "plc.bin",
            ffi_size: libopus_sys::opus_dnn_plcmodel_blob_size,
            ffi_write: libopus_sys::opus_dnn_plcmodel_write,
        },
        ModelDesc {
            file: "rdovae_enc.bin",
            ffi_size: libopus_sys::opus_dnn_rdovaeenc_blob_size,
            ffi_write: libopus_sys::opus_dnn_rdovaeenc_write,
        },
        ModelDesc {
            file: "rdovae_dec.bin",
            ffi_size: libopus_sys::opus_dnn_rdovaedec_blob_size,
            ffi_write: libopus_sys::opus_dnn_rdovaedec_write,
        },
        ModelDesc {
            file: "lace.bin",
            ffi_size: libopus_sys::opus_dnn_lace_blob_size,
            ffi_write: libopus_sys::opus_dnn_lace_write,
        },
        ModelDesc {
            file: "nolace.bin",
            ffi_size: libopus_sys::opus_dnn_nolace_blob_size,
            ffi_write: libopus_sys::opus_dnn_nolace_write,
        },
        ModelDesc {
            file: "bbwenet.bin",
            ffi_size: libopus_sys::opus_dnn_bbwenet_blob_size,
            ffi_write: libopus_sys::opus_dnn_bbwenet_write,
        },
    ];

    for desc in &models {
        let blob = get_model_blob(desc);
        let arrays = parse_weights(&blob).ok_or(Error::Parse { file: desc.file })?;
        let path = data_dir.join(desc.file);
        fs::write(&path, &blob).map_err(|source| Error::Write { path, source })?;
        println!(
            "{}: {} arrays, {} bytes",
            desc.file,
            arrays.len(),
            blob.len()
        );
    }
    Ok(())
}
