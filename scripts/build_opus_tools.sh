#!/usr/bin/env bash
# Builds opusenc, opusdec and opusinfo of opus-tools without installing anything.
# Usage: build_opus_tools.sh FOLDER LIBOPUS
# FOLDER gets the programs in bin and the sources in src. LIBOPUS is the file libopus.a of
# libopus-sys.
# The sources of opusinfo are deleted after the build, because they have the GPL.
set -euo pipefail

folder=${1:?} libopus=$(realpath "${2:?}")
cc=${CC:-cc}
# On x86 the SIMD code is in libraries of its own. libopus.a is there twice, because it needs
# them and they need it, and GNU ld searches each library only once.
shopt -s nullglob; libopus=("$libopus" "${libopus%.a}"_*.a "$libopus")
headers=$(cd "$(dirname "$0")/../libopus-sys/opus/include" && pwd)
mkdir -p "$folder"/{bin,obj/flac-libFLAC,src}
cd "$folder"

# Arguments: the project, the path on the server, the SHA-256, and the files if not all are needed.
fetch() {
  local archive=${2##*/} url=https://downloads.xiph.org/releases/$2
  curl -fsSL --retry 5 --retry-all-errors --connect-timeout 20 --max-time 120 -o "$archive" "$url"
  echo "$3  $archive" | shasum -a 256 -c -
  mkdir -p "src/$1"
  tar -xf "$archive" -C "src/$1" --strip-components 1 "${@:4}"
  rm "$archive"
}
fetch libogg ogg/libogg-1.3.6.tar.gz 83e6704730683d004d20e21b8f7f55dcb3383cdf84c0daedf30bde175f774638
fetch opusfile opus/opusfile-0.12.tar.gz 118d8601c12dd6a44f52423e68ca9083cc9f2bfe72da7a8c1acb22a80ae3550b
fetch libopusenc opus/libopusenc-0.3.tar.gz f616d3aff9b2034547894ccb8ab56c36cf1a4acb0d922c5d7119f97bbe58642c
fetch opus-tools opus/opus-tools-0.2.tar.gz b4e56cb00d3e509acfba9a9b627ffd8273b876b4e2408642259f6da28fa0ff86
# Other files of FLAC have the GPL or the LGPL.
fetch flac flac/flac-1.5.0.tar.xz f2c1c76592a82ffff8413ba3c4a1299b6c7ab06c734dee03fd88630485c2b920 \
  flac-1.5.0/{src/libFLAC,include/FLAC,include/share/{alloc,compat,endswap,macros,private,safe_str}.h}

# The configure script of libogg writes this file.
sed -E 's/@INCLUDE_[A-Z_]+@/1/; s/@SIZE([0-9]+)@/int\1_t/; s/@USIZE([0-9]+)@/uint\1_t/' \
  src/libogg/include/ogg/config_types.h.in > src/libogg/include/ogg/config_types.h

flags=(-O2 -w -DHAVE_STDINT_H -DHAVE_INTTYPES_H -DHAVE_LRINTF -DOPUSTOOLS)
flags+=(-DOUTSIDE_SPEEX -DFLOATING_POINT -DRESAMPLE_FULL_SINC_TABLE)
flags+=(-DHAVE_FMINF -DHAVE_FMAXF -DVAR_ARRAYS -ffp-contract=off)
flags+=(-I"$headers" -Isrc/libogg/include -Isrc/libopusenc/include -Isrc/opusfile/include)
flags+=(-Isrc/opus-tools/win32 -Isrc/flac/include -Isrc/flac/src/libFLAC/include)
flags+=(-DHAVE_LIBFLAC -DFLAC__HAS_OGG=1 -DFLAC__NO_ASM -DFLAC__NO_DLL -DHAVE_LROUND -DHAVE_FSEEKO)
# Without this, libFLAC prints a line for each damaged frame.
flags+=(-DNDEBUG)

# Arguments: the project and its version, then its files without the ending.
compile() {
  local project=$1 version=$2 file
  for file in "${@:3}"; do
    "$cc" "${flags[@]}" "-DPACKAGE_NAME=\"$project\"" "-DPACKAGE_VERSION=\"$version\"" \
      "-DRANDOM_PREFIX=${project//-/}" -c "src/$project/src/$file.c" -o "obj/$project-$file.o"
  done
}
compile libogg 1.3.6 framing bitwise
compile libopusenc 0.3 ogg_packer opus_header opusenc picture resample unicode_support
compile opusfile 0.12 http info internal opusfile stream
compile flac 1.5.0 libFLAC/{bitmath,bitreader,cpu,crc,fixed,float,format,lpc,md5,memory}
compile flac 1.5.0 libFLAC/{ogg_decoder_aspect,ogg_mapping,stream_decoder,window}
compile opus-tools 0.2 audio-in diag_range flac info_opus opus_header opusdec opusenc opusinfo
compile opus-tools 0.2 picture resample wav_io wave_out

tools() { printf 'obj/opus-tools-%s.o ' "$@"; }
# shellcheck disable=SC2046
"$cc" $(tools audio-in diag_range flac opus_header opusenc picture) obj/libopusenc-*.o \
  obj/flac-libFLAC/*.o obj/libogg-*.o "${libopus[@]}" -lm -o bin/opusenc
# shellcheck disable=SC2046
"$cc" $(tools diag_range opus_header opusdec resample wav_io wave_out) obj/opusfile-*.o \
  obj/libogg-*.o "${libopus[@]}" -lm -o bin/opusdec
# shellcheck disable=SC2046
"$cc" $(tools info_opus opus_header opusinfo picture) obj/libogg-*.o -lm -o bin/opusinfo

rm {obj/opus-tools-,src/opus-tools/src/}{opusinfo,info_opus}.[cho]
