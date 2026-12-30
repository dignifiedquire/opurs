//! Compiles the vendored libogg.

fn main() {
    println!("cargo:rerun-if-changed=libogg");
    println!("cargo:rerun-if-changed=include");
    cc::Build::new()
        .files(["libogg/src/bitwise.c", "libogg/src/framing.c"])
        .includes(["libogg/include", "include"])
        .warnings(false)
        .compile("ogg");
}
