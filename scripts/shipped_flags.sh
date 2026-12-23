#!/usr/bin/env bash
set -euo pipefail

# Runs a command that builds libopus with the compiler flags of a build people ship.
#
# Usage: ./scripts/shipped_flags.sh BUILD COMMAND [ARGUMENTS]
#
# Example: ./scripts/shipped_flags.sh chromium cargo bench -p opurs-tools --bench codec_comparison
#
# The flags are those of 64-bit Linux and macOS, from the build files listed at each case. Two
# things are left out: link-time optimization, which Chromium, Firefox, Fedora and Arch use, and
# profiles, which Chromium and Firefox use. Flags in CFLAGS come after those of the build.

if [ $# -lt 2 ]; then
    echo "usage: $0 BUILD COMMAND [ARGUMENTS]" >&2
    exit 2
fi
build=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)

linux=()
if [ "$(uname -m)" = x86_64 ]; then
    presume=(-DOPUS_X86_PRESUME_SSE=1 -DOPUS_X86_PRESUME_SSE2=1)
    [ "$(uname -s)" = Darwin ] || linux=(-fstack-clash-protection -fcf-protection)
else
    presume=(-DOPUS_ARM_PRESUME_NEON_INTR=1)
    [ "$(uname -s)" = Darwin ] || linux=(-fstack-clash-protection -mbranch-protection=standard)
fi
hardened=(-fstack-protector-strong -D_FORTIFY_SOURCE=2)
# What upstream's autotools and Meson builds add on their own. Their stack protector is for x86 only.
upstream=(-fvisibility=hidden -D_FORTIFY_SOURCE=2 "${presume[@]}")
[ "$(uname -m)" != x86_64 ] || upstream+=(-fstack-protector-strong)
frame_pointers=(-fno-omit-frame-pointer -mno-omit-leaf-frame-pointer)
alloca=(-DUSE_ALLOCA -DHAVE_ALLOCA_H)
unset OPUS_SYS_NO_CUSTOM_MODES OPUS_SYS_NO_AVX2 OPUS_SYS_FIXED_POINT

case "$build" in
    # https://source.chromium.org/chromium/chromium/src
    # third_party/opus/BUILD.gn, build/config/compiler/BUILD.gn, build/config/compiler_cpu_abi.gn
    # Builds for 64-bit Windows have no frame pointers.
    chromium | chromium-windows)
        export CC=clang OPUS_SYS_NO_CUSTOM_MODES=1
        flags=(-O3 -ffp-contract=off -fvisibility=hidden "${presume[@]}" "${alloca[@]}")
        flags+=(-fstack-protector -ftrivial-auto-var-init=zero -fmerge-all-constants)
        flags+=(-fno-math-errno -fno-strict-aliasing -fno-strict-overflow)
        flags+=(-fno-delete-null-pointer-checks)
        [ "$(uname -m)" != x86_64 ] || flags+=(-msse3)
        [ "$build" = chromium-windows ] || flags+=(-fno-omit-frame-pointer)
        ;;
    # https://searchfox.org/firefox-main/source
    # media/libopus/moz.build, build/moz.configure/toolchain.configure and flags.configure
    firefox)
        export CC=clang OPUS_SYS_NO_CUSTOM_MODES=1 OPUS_SYS_NO_AVX2=1
        flags=(-O3 -fno-math-errno "${hardened[@]}" "${alloca[@]}")
        [ "$(uname -m)" = x86_64 ] || flags+=("${presume[@]}")
        [ "$(uname -s)" = Darwin ] || flags+=(-fstack-clash-protection)
        ;;
    # https://salsa.debian.org/multimedia-team/opus debian/rules
    # https://git.dpkg.org/cgit/dpkg/dpkg.git scripts/Dpkg/Vendor/Debian.pm
    debian)
        flags=(-O2 -DFLOAT_APPROX "${upstream[@]}" -fstack-protector-strong)
        flags+=(${linux[@]+"${linux[@]}"})
        ;;
    # https://src.fedoraproject.org/rpms/opus opus.spec
    # https://src.fedoraproject.org/rpms/redhat-rpm-config macros
    fedora)
        flags=(-O2 -DFLOAT_APPROX "${upstream[@]}" -fstack-protector-strong)
        flags+=(-fexceptions "${frame_pointers[@]}" ${linux[@]+"${linux[@]}"})
        ;;
    # https://gitlab.archlinux.org/archlinux/packaging/packages/opus PKGBUILD
    # https://gitlab.archlinux.org/archlinux/packaging/packages/pacman makepkg.conf
    arch)
        flags=(-O2 "${upstream[@]}")
        flags+=(-fexceptions "${frame_pointers[@]}" ${linux[@]+"${linux[@]}"})
        ;;
    # https://github.com/Homebrew/homebrew-core Formula/o/opus.rb
    # https://github.com/Homebrew/brew Library/Homebrew/shims/super/cc, extend/ENV/super.rb and
    # extend/os/linux/extend/ENV/super.rb
    homebrew)
        export OPUS_SYS_NO_CUSTOM_MODES=1
        flags=(-Os)
        [ "$(uname -s)" = Darwin ] || flags=(-O2)
        [ "$(uname -sm)" != "Linux x86_64" ] || flags+=(-march=core2)
        flags+=(-DFLOAT_APPROX "${upstream[@]}")
        ;;
    # CMakeLists.txt of libopus with the build type Release
    cmake)
        export OPUS_SYS_NO_CUSTOM_MODES=1
        flags=(-O3 "${presume[@]}" "${hardened[@]}")
        ;;
    # The defaults of libopus's configure.ac, with floating-point and with fixed-point arithmetic
    autotools)
        export OPUS_SYS_NO_CUSTOM_MODES=1
        flags=(-O2 -DFLOAT_APPROX "${upstream[@]}")
        ;;
    fixed)
        export OPUS_SYS_NO_CUSTOM_MODES=1 OPUS_SYS_FIXED_POINT=1
        flags=(-O2 "${upstream[@]}")
        ;;
    *)
        echo "error: unknown build $build" >&2
        exit 2
        ;;
esac
export OPUS_SYS_STOCK_FLAGS=1 CFLAGS="${flags[*]}${CFLAGS:+ $CFLAGS}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target}/bench-$build"
exec "$@"
