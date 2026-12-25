#!/usr/bin/env bash
# Builds libopus.so with upstream's autotools for 32-bit ARM, once per set of flags.
# Usage: build_c.sh OUT GCC CLANG
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1 gcc=$2 clang=$3
mkdir -p "$out/logs"
src=$out/src
cp -r libopus-sys/opus "$src"
echo 'PACKAGE_VERSION="1.6.1"' > "$src/package_version"
mkdir -p "$src/doc"
touch "$src/doc/Makefile.in" "$src/doc/Doxyfile.in"
(cd "$src" && autoreconf -isf > "$out/logs/autoreconf" 2>&1)

build() { # NAME CC CFLAGS [configure options]
  local name=$1 cc=$2 cflags=$3
  shift 3
  mkdir -p "$out/build-$name"
  (
    cd "$out/build-$name"
    "$src/configure" --host=arm-linux-gnueabihf --disable-static --disable-doc \
      --disable-extra-programs "$@" CC="$cc" CFLAGS="$cflags" > "$out/logs/$name.configure" 2>&1
    make -j2 libopus.la > "$out/logs/$name.make" 2>&1
  ) || { echo "== $name failed"; tail -25 "$out/logs/$name".*; return 1; }
  cp "$out/build-$name/.libs/libopus.so.0" "$out/$name.so"
  echo "== $name"
  sed -n '/Compiler support/,/Extra programs/p' "$out/logs/$name.configure"
}

target="$clang --target=arm-linux-gnueabihf -march=armv7-a -mfpu=vfpv3-d16"
target_neon="$clang --target=arm-linux-gnueabihf -march=armv7-a -mfpu=neon"
hard="-fstack-protector-strong -fstack-clash-protection -D_FORTIFY_SOURCE=2"
dnn=(--enable-deep-plc --enable-dred --enable-osce)
# -mfpu on the command line of the compiler would switch the DOTPROD kernels off.
dotprod_gcc="ARM_DOTPROD_INTR_CFLAGS=-march=armv8.2-a+dotprod -mfpu=auto"
dotprod_clang="ARM_DOTPROD_INTR_CFLAGS=-march=armv8.2-a+dotprod -mfpu=crypto-neon-fp-armv8"
pids=()
wait_all() { local ok=0; for p in "${pids[@]}"; do wait "$p" || ok=1; done; pids=(); return $ok; }
bad=0
for set in dnn plain; do
  opts=()
  [ $set = plain ] || opts=("${dnn[@]}")
  build "$set-gcc-debian" "$gcc" "-g -O2 $hard" --enable-float-approx "${opts[@]}" & pids+=($!)
  build "$set-gcc-O3" "$gcc" "-g -O3" --enable-float-approx "${opts[@]}" & pids+=($!)
  wait_all || bad=1
  build "$set-clang-O2" "$target" "-g -O2" "$dotprod_clang" --enable-float-approx "${opts[@]}" & pids+=($!)
  build "$set-clang-O3" "$target" "-g -O3" "$dotprod_clang" --enable-float-approx "${opts[@]}" & pids+=($!)
  wait_all || bad=1
  build "$set-gcc-O3-neon" "$gcc -march=armv7-a -mfpu=neon" "-g -O3" "$dotprod_gcc" --enable-float-approx "${opts[@]}" & pids+=($!)
  build "$set-clang-O3-neon" "$target_neon" "-g -O3" "$dotprod_clang" --enable-float-approx "${opts[@]}" & pids+=($!)
  wait_all || bad=1
done
ls -l "$out"/*.so
exit $bad
