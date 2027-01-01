//! Checks that every symbol of the fixed-point builds of C has its prefix.

// On Windows, the objects also define symbols of the compiler and of the C headers.
#![cfg(not(windows))]

use std::{collections::BTreeSet, fs};

use libopus_sys::OUT_DIR;
use object::{File, Object, ObjectSymbol, read::archive::ArchiveFile};

struct Symbols {
    defined: BTreeSet<String>,
    undefined: BTreeSet<String>,
}

impl Symbols {
    fn read(library: &str) -> Self {
        let path = format!("{OUT_DIR}/{library}");
        let data = fs::read(&path).expect(&path);
        let mut symbols = Self {
            defined: BTreeSet::new(),
            undefined: BTreeSet::new(),
        };
        for member in ArchiveFile::parse(&*data).unwrap().members() {
            let object = File::parse(member.unwrap().data(&*data).unwrap()).unwrap();
            for symbol in object.symbols().filter(ObjectSymbol::is_global) {
                let name = symbol.name().unwrap();
                // gcc adds functions such as `__x86.get_pc_thunk.bx` on i686.
                if name.contains('.') {
                    continue;
                }
                // Mach-O adds an underscore to each name in C.
                let name = name.strip_prefix('_').unwrap_or(name).to_owned();
                if symbol.is_undefined() {
                    symbols.undefined.insert(name);
                } else {
                    symbols.defined.insert(name);
                }
            }
        }
        assert!(!symbols.defined.is_empty(), "{path} has no symbols");
        symbols
    }
}

/// Checks that the library defines only symbols with `prefix`, and uses none of the float library.
///
/// The linker can take the function of the other library without an error.
fn check_symbols(prefix: &str) {
    let fixed = Symbols::read(&format!("fixed_point/lib{prefix}opus.a"));
    let float = Symbols::read("opus_build/libopus.a");
    let without_prefix: Vec<_> = fixed
        .defined
        .iter()
        .filter(|symbol| !symbol.starts_with(prefix))
        .chain(fixed.undefined.intersection(&float.defined))
        .collect();
    assert!(without_prefix.is_empty(), "{without_prefix:?}");
}

#[test]
fn symbols_have_a_prefix_with_24_bits() {
    check_symbols("fixed24_");
}

#[test]
fn symbols_have_a_prefix_with_16_bits() {
    check_symbols("fixed16_");
}
