//! Version of the library.
// Upstream C: `celt/celt.c`

/// Returns the opurs version string, such as `opurs 0.1.1`.
// Upstream C: celt/celt.c:opus_get_version_string
#[doc(alias = "opus_get_version_string")]
#[must_use]
pub fn version() -> &'static str {
    concat!("opurs ", env!("CARGO_PKG_VERSION"))
}
