//! Version of the library.
//!
//! Upstream C: `celt/celt.c`

/// Returns the library name and version, such as `opurs 0.3.0`.
///
/// Upstream C: celt/celt.c:opus_get_version_string
#[must_use]
pub fn opus_get_version_string() -> &'static str {
    concat!("opurs ", env!("CARGO_PKG_VERSION"))
}
