//! Version of the library.
//!
//! Upstream C: `celt/celt.c`

/// Returns the library name and version, such as `opurs 0.3.0`.
///
/// Upstream C: celt/celt.c:opus_get_version_string
#[must_use]
pub fn opus_get_version_string() -> &'static str {
    use std::sync::OnceLock;

    static VERSION: OnceLock<String> = OnceLock::new();
    VERSION
        .get_or_init(|| {
            format!(
                "opurs {}",
                option_env!("CARGO_PKG_VERSION").unwrap_or("unknown")
            )
        })
        .as_str()
}
