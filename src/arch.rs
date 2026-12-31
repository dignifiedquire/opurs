//! CPU architecture detection and SIMD dispatch support.
//!
//! Mirrors the architecture levels that C uses with run-time CPU detection
//! (RTCD). Encoders and decoders call [`select_arch`] when they are created, and
//! the SILK decoder again when it is reset. They keep the result in their state,
//! and pass it to all dispatch calls.
// Upstream C: `celt/cpu_support.h`, `celt/x86/x86cpu.c`, `celt/arm/armcpu.c`

#[cfg(feature = "__internals")]
use core::sync::atomic::{AtomicI32, Ordering};
#[cfg(all(
    feature = "simd",
    feature = "std",
    target_arch = "arm",
    any(target_os = "linux", target_os = "android")
))]
use std::fs;

use bytemuck::Zeroable;

/// The highest C arch level [`select_arch`] returns, or -1 for no cap.
#[cfg(feature = "__internals")]
static ARCH_CAP: AtomicI32 = AtomicI32::new(-1);

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
cpufeatures::new!(cpuid_sse, "sse");
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
cpufeatures::new!(cpuid_sse2, "sse2");
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
cpufeatures::new!(cpuid_sse4_1, "sse4.1");
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
cpufeatures::new!(cpuid_avx2_fma, "avx2", "fma");
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
cpufeatures::new!(cpuid_dotprod, "dotprod");

/// CPU architecture level for SIMD dispatch, mirroring the levels of C.
///
/// The x86 variants only exist on x86 and x86_64, and the ARM variants only on
/// aarch64 and 32-bit ARM. [`Scalar`](Arch::Scalar) is always available.
///
/// A value other than `Scalar` proves that runtime detection found its CPU
/// features, because only [`select_arch`] and `Arch::capped` produce one
/// outside this crate. Each tier's features include those of every lower tier.
///
/// ```compile_fail,E0639
/// #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
/// let _tier = opurs::internals::Arch::Avx2;
/// #[cfg(target_arch = "aarch64")]
/// let _tier = opurs::internals::Arch::DotProd;
/// #[cfg(target_arch = "arm")]
/// let _tier = opurs::internals::Arch::Neon;
/// ```
///
/// C supports 5 variants for each architecture:
///
/// - x86: 0 non-sse, 1 sse, 2 sse2, 3 sse4.1, 4 avx2 with fma
/// - ARM: 0 ARMv4, 1 ARMv5E, 2 ARMv6, 3 NEON, 4 NEON+DOTPROD
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Zeroable)]
#[repr(u8)]
#[cfg_attr(
    not(feature = "simd"),
    allow(dead_code, reason = "only the `simd` feature selects a SIMD tier")
)]
pub enum Arch {
    /// No SIMD, the scalar fallback on all platforms.
    #[default]
    Scalar,

    // -- x86 / x86_64 --
    /// x86 SSE (128-bit float SIMD). C arch level 1.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[non_exhaustive]
    Sse,
    /// x86 SSE2 (128-bit integer SIMD). C arch level 2.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[non_exhaustive]
    Sse2,
    /// x86 SSE4.1 (extended integer SIMD). C arch level 3.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[non_exhaustive]
    Sse4_1,
    /// x86 AVX2 + FMA (256-bit SIMD). C arch level 4.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[non_exhaustive]
    Avx2,

    // -- aarch64 --
    /// ARM NEON (128-bit SIMD). C arch level 3.
    #[cfg(target_arch = "aarch64")]
    #[non_exhaustive]
    Neon,
    /// ARM NEON + DOTPROD (dot product instructions). C arch level 4.
    #[cfg(target_arch = "aarch64")]
    #[non_exhaustive]
    DotProd,

    // -- arm (32-bit) --
    /// ARM EDSP (ARMv5E). C arch level 1.
    #[cfg(target_arch = "arm")]
    #[non_exhaustive]
    Edsp,
    /// ARM MEDIA (ARMv6). C arch level 2.
    #[cfg(target_arch = "arm")]
    #[non_exhaustive]
    Media,
    /// ARM NEON. C arch level 3.
    #[cfg(target_arch = "arm")]
    #[non_exhaustive]
    Neon,
}

/// Returns whether every CPU of the target has a feature, so that the tiers below it are unused.
///
/// The tests and the parity tools also run the lower tiers. In every other build
/// [`Arch::Scalar`] does not force the scalar code. Code that needs the order of the scalar
/// additions calls the scalar function, as the surround analysis does, or compares the tier with
/// [`Arch::Scalar`], as the de-emphasis for the custom decoder does.
#[cfg(all(
    feature = "simd",
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
const fn includes(target_feature: bool) -> bool {
    target_feature && !cfg!(any(test, feature = "__internals"))
}

#[cfg(feature = "simd")]
impl Arch {
    // -- x86 / x86_64 helpers --

    /// Returns whether the target or the tier has SSE.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    #[must_use]
    pub fn has_sse(self) -> bool {
        includes(cfg!(target_feature = "sse"))
            || matches!(self, Self::Sse | Self::Sse2 | Self::Sse4_1 | Self::Avx2)
    }

    /// Returns whether the target or the tier has SSE2.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    #[must_use]
    pub fn has_sse2(self) -> bool {
        includes(cfg!(target_feature = "sse2"))
            || matches!(self, Self::Sse2 | Self::Sse4_1 | Self::Avx2)
    }

    /// Returns whether the target or the tier has SSE4.1.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    #[must_use]
    pub fn has_sse4_1(self) -> bool {
        includes(cfg!(target_feature = "sse4.1")) || matches!(self, Self::Sse4_1 | Self::Avx2)
    }

    /// Returns whether the target or the tier has AVX2 and FMA.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline]
    #[must_use]
    pub fn has_avx2(self) -> bool {
        includes(cfg!(all(target_feature = "avx2", target_feature = "fma")))
            || matches!(self, Self::Avx2)
    }

    // -- aarch64 helpers --

    /// Returns whether the target or the tier has NEON.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[must_use]
    pub fn has_neon(self) -> bool {
        includes(cfg!(target_feature = "neon")) || matches!(self, Self::Neon | Self::DotProd)
    }

    /// Returns whether the tier has NEON.
    #[cfg(all(target_arch = "arm", target_feature = "v7", feature = "nightly"))]
    #[inline]
    #[must_use]
    pub fn has_neon(self) -> bool {
        self == Self::Neon
    }

    /// Returns whether the tier has DOTPROD.
    #[cfg(all(
        target_arch = "aarch64",
        any(feature = "deep-plc", feature = "osce", feature = "__internals")
    ))]
    #[inline]
    #[must_use]
    pub fn has_dotprod(self) -> bool {
        matches!(self, Self::DotProd)
    }
}

#[cfg(feature = "__internals")]
impl Arch {
    /// Returns the C arch level of this tier.
    #[must_use]
    pub fn level(self) -> i32 {
        match self {
            Self::Scalar => 0,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse => 1,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse2 => 2,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Sse4_1 => 3,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx2 => 4,
            #[cfg(target_arch = "aarch64")]
            Self::Neon => 3,
            #[cfg(target_arch = "aarch64")]
            Self::DotProd => 4,
            #[cfg(target_arch = "arm")]
            Self::Edsp => 1,
            #[cfg(target_arch = "arm")]
            Self::Media => 2,
            #[cfg(target_arch = "arm")]
            Self::Neon => 3,
        }
    }

    /// Returns the highest tier at or below both this tier and a C arch level.
    ///
    /// The result never exceeds this tier, so it keeps the guarantee that detection found its
    /// features.
    #[must_use]
    pub fn capped(self, level: i32) -> Self {
        if self.level() <= level {
            self
        } else {
            Self::from_level(level)
        }
    }

    /// Returns the highest tier at or below a C arch level, whether or not the CPU has it.
    fn from_level(level: i32) -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let arch = match level {
            ..=0 => Self::Scalar,
            1 => Self::Sse,
            2 => Self::Sse2,
            3 => Self::Sse4_1,
            _ => Self::Avx2,
        };
        #[cfg(target_arch = "aarch64")]
        let arch = match level {
            ..=2 => Self::Scalar,
            3 => Self::Neon,
            _ => Self::DotProd,
        };
        #[cfg(target_arch = "arm")]
        let arch = match level {
            ..=0 => Self::Scalar,
            1 => Self::Edsp,
            2 => Self::Media,
            _ => Self::Neon,
        };
        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "arm"
        )))]
        let arch = {
            let _ = level;
            Self::Scalar
        };
        arch
    }
}

/// Detects the highest supported SIMD tier at runtime.
///
/// Encoders and decoders call this when they are created, and the SILK decoder
/// again when it is reset. They pass the result to the dispatch calls. Without
/// the `simd` feature, it always returns [`Arch::Scalar`].
// Upstream C: celt/x86/x86cpu.c:opus_select_arch, celt/arm/armcpu.c:opus_select_arch
#[must_use]
pub fn select_arch() -> Arch {
    let arch = detect_arch();
    #[cfg(feature = "__internals")]
    let arch = match ARCH_CAP.load(Ordering::Relaxed) {
        cap if cap >= 0 => arch.capped(cap),
        _ => arch,
    };
    arch
}

/// Caps the tier [`select_arch`] returns at a C arch level, or removes the cap when negative.
///
/// Encoders and decoders select their tier when created, so the cap applies to those created
/// afterwards.
#[cfg(feature = "__internals")]
#[doc(hidden)]
pub fn set_arch_cap(level: i32) {
    ARCH_CAP.store(level, Ordering::Relaxed);
}

#[cfg(feature = "simd")]
#[cfg_attr(
    not(all(feature = "std", any(target_os = "linux", target_os = "android"))),
    allow(unused_mut, reason = "32-bit ARM reads its CPU features from a file")
)]
#[doc(hidden)]
#[must_use]
pub fn detect_arch() -> Arch {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let hw_sse = cpuid_sse::get();
        let hw_sse2 = cpuid_sse2::get();
        let hw_sse4_1 = cpuid_sse4_1::get();
        let hw_avx2 = cpuid_avx2_fma::get();

        let mut arch = Arch::Scalar;
        if hw_sse {
            arch = Arch::Sse;
        } else {
            return arch;
        }

        if hw_sse2 {
            arch = Arch::Sse2;
        } else {
            return arch;
        }

        if hw_sse4_1 {
            arch = Arch::Sse4_1;
        } else {
            return arch;
        }

        if hw_avx2 {
            arch = Arch::Avx2;
        }
        arch
    }

    #[cfg(target_arch = "aarch64")]
    {
        // C assumes NEON on aarch64 and detects DOTPROD from the kernel's ASIMDDP capability on
        // Linux and from hw.optional.arm.FEAT_DotProd on Apple, as cpufeatures does. Other
        // operating systems get DOTPROD only when the target enables it at compile time.
        if !cfg!(target_feature = "neon") {
            Arch::Scalar
        } else if cpuid_dotprod::get() {
            Arch::DotProd
        } else {
            Arch::Neon
        }
    }

    #[cfg(target_arch = "arm")]
    {
        // Upstream does not detect NEON either if the target includes it.
        if cfg!(target_feature = "neon") {
            return Arch::Neon;
        }

        // Mirror upstream armcpu.c Linux logic for non-aarch64 ARM:
        // - Parse /proc/cpuinfo "Features" line for edsp/neon/asimd.
        // - Parse "CPU architecture:" and set MEDIA for version >= 6.
        let mut has_edsp = false;
        let mut has_media = false;
        let mut has_neon = false;

        #[cfg(all(feature = "std", any(target_os = "linux", target_os = "android")))]
        {
            if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
                for line in cpuinfo.lines() {
                    if let Some(features) = line.strip_prefix("Features") {
                        for feature in features.split_whitespace() {
                            match feature {
                                "edsp" => has_edsp = true,
                                "neon" => has_neon = true,
                                // Keep parity with upstream's aarch64 token handling.
                                "asimd" => {
                                    has_edsp = true;
                                    has_media = true;
                                    has_neon = true;
                                }
                                _ => {}
                            }
                        }
                    } else if let Some(v) = line.strip_prefix("CPU architecture:") {
                        if v.trim().parse::<i32>().map(|x| x >= 6).unwrap_or(false) {
                            has_media = true;
                        }
                    }
                }
            }
        }

        let mut arch = Arch::Scalar;
        if has_edsp {
            arch = Arch::Edsp;
        } else {
            return arch;
        }

        if has_media {
            arch = Arch::Media;
        } else {
            return arch;
        }

        if has_neon {
            arch = Arch::Neon;
        } else {
            return arch;
        }

        return arch;
    }

    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "arm"
    )))]
    {
        Arch::Scalar
    }
}

#[cfg(not(feature = "simd"))]
#[doc(hidden)]
#[must_use]
pub fn detect_arch() -> Arch {
    Arch::Scalar
}

#[cfg(test)]
mod tests {
    #[cfg(all(feature = "simd", feature = "__internals", target_arch = "aarch64"))]
    #[test]
    fn dotprod_implies_neon() {
        use super::Arch;

        assert!(Arch::DotProd.has_dotprod());
        assert!(Arch::DotProd.has_neon());
        assert!(Arch::Neon.has_neon());
        assert!(!Arch::Neon.has_dotprod());
    }

    #[cfg(all(
        feature = "simd",
        feature = "__internals",
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    #[test]
    fn x86_detection_matches_std() {
        let ladder = [
            std::is_x86_feature_detected!("sse"),
            std::is_x86_feature_detected!("sse2"),
            std::is_x86_feature_detected!("sse4.1"),
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
        ];
        let level = ladder.iter().take_while(|&&found| found).count() as i32;
        assert_eq!(super::detect_arch().level(), level);
    }

    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android", target_vendor = "apple")
    ))]
    #[test]
    fn aarch64_detection_matches_std() {
        use super::Arch;

        let expected = if std::arch::is_aarch64_feature_detected!("dotprod") {
            Arch::DotProd
        } else {
            Arch::Neon
        };
        assert_eq!(super::detect_arch(), expected);
    }
}
