//! Compiles the vendored libogg.

fn main() {
    println!("cargo:rerun-if-changed=libogg");
    println!("cargo:rerun-if-changed=include");
    println!("cargo:rerun-if-changed=benches/ogg.c");
    cc::Build::new()
        .files(["libogg/src/bitwise.c", "libogg/src/framing.c"])
        // The loops of the benchmark, with the same flags.
        .file("benches/ogg.c")
        .includes(["libogg/include", "include"])
        .warnings(false)
        .compile("ogg");
}
