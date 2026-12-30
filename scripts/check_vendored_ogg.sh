#!/usr/bin/env bash
# Fails when the committed moggy/tools/libogg differs from the release of libogg.
#
# With the release archive as its argument, it also compares EXPECTED with the files in there.
set -euo pipefail

VERSION=1.3.6
ARCHIVE=83e6704730683d004d20e21b8f7f55dcb3383cdf84c0daedf30bde175f774638
EXPECTED="\
6fcb33d0cdd60b5054e7df820916388b590427514288c2bab01c626bb8ae9506  AUTHORS
d2ab5758336489da61c12cc5bb757da5339c4ae9001f9bb0562b4370249af814  COPYING
aad86109c1fdb377738675a63e0b19859e06ada25ae5c59c290ca7263d1dc4ca  include/ogg/ogg.h
3bbab6a5d31e3c25c6080252b042afb87028e3ffff100e3e0285648b250b70f4  include/ogg/os_types.h
753d2ace9337bcb8c9ef23f42d630186f55f75a0d962ee79b3e7d87a614c147c  src/bitwise.c
bbeb9f7e2ef15925400943a16ea9e3ce6aaf2f84a1e74b69b33e53a5c4693023  src/crctable.h
04373c7f155e0f6d8a5f355108b2908002a6ffe3895da89796619090a3313bdc  src/framing.c"

if [ $# -gt 0 ]; then
  shasum -a 256 --check <<< "$ARCHIVE  $1"
  upstream="$(mktemp -d)"
  trap 'rm -rf "$upstream"' EXIT
  tar -xzf "$1" -C "$upstream" --strip-components=1
  (cd "$upstream" && shasum -a 256 --check <<< "$EXPECTED")
fi

cd "$(dirname "$0")/../moggy/tools/libogg"
# An added or missing file also changes the list.
if ! diff <(echo "$EXPECTED") <(git ls-files | LC_ALL=C sort | xargs shasum -a 256); then
  echo "error: moggy/tools/libogg differs from libogg $VERSION." >&2
  exit 1
fi
echo "moggy/tools/libogg equals libogg $VERSION."
