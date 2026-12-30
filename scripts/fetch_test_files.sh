#!/usr/bin/env bash
# Copies the test vectors or libopus's DNN models out of the opurs-test-files repository.
# Usage: fetch_test_files.sh vectors|dnn
set -euo pipefail
cd "$(dirname "$0")/.."

repo=https://github.com/dignifiedquire/opurs-test-files
commit=f516530c6238141f80ac235dba4ec3f5ccaf0d5e

# A later folder replaces the files that an earlier one has too.
case ${1:-} in
vectors)
  folders=(vectors vectors-qext-2026-06)
  dest=opus_newvectors
  ;;
dnn)
  folders=(dnn)
  dest=libopus-sys/opus/dnn
  ;;
*)
  echo "usage: $0 vectors|dnn" >&2
  exit 2
  ;;
esac

# Git waits forever for a server that stops sending. These are bytes per second and seconds.
export GIT_HTTP_LOW_SPEED_LIMIT=1000 GIT_HTTP_LOW_SPEED_TIME=60

clone=$(mktemp -d)
trap 'rm -rf "$clone"' EXIT
git init -q "$clone"
fetch() { git -C "$clone" fetch -q --depth 1 "$repo" "$commit"; }
# GitHub can stall in the middle of a download, so this tries three times.
fetch || { sleep 5; fetch; } || { sleep 15; fetch; }
git -C "$clone" -c core.autocrlf=false checkout -q FETCH_HEAD -- "${folders[@]}"
mkdir -p "$dest"
for folder in "${folders[@]}"; do
  cp "$clone/$folder"/* "$dest/"
done
