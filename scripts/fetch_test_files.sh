#!/usr/bin/env bash
# Copies the test vectors or libopus's DNN models out of the opurs-test-files repository.
# Usage: fetch_test_files.sh vectors|dnn
set -euo pipefail
cd "$(dirname "$0")/.."

repo=https://github.com/dignifiedquire/opurs-test-files
commit=770052c212764185a52ca4d778d3be8dbc1d3f1f

files=${1:-}
case $files in
vectors) dest=opus_newvectors ;;
dnn) dest=libopus-sys/opus/dnn ;;
*)
  echo "usage: $0 vectors|dnn" >&2
  exit 2
  ;;
esac

clone=$(mktemp -d)
trap 'rm -rf "$clone"' EXIT
# The checkout downloads only the files it writes.
git clone -q --filter=blob:none --no-checkout -c core.autocrlf=false "$repo" "$clone"
git -C "$clone" checkout -q "$commit" -- "$files"
mkdir -p "$dest"
cp "$clone/$files"/* "$dest/"
