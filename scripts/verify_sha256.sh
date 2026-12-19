#!/usr/bin/env bash
# Fails unless the file $1 has the SHA-256 digest $2.
set -euo pipefail

file=$1
expected=$2

if command -v sha256sum > /dev/null; then
  actual=$(sha256sum "$file" | cut -d' ' -f1)
else
  actual=$(shasum -a 256 "$file" | cut -d' ' -f1)
fi

if [ "$actual" != "$expected" ]; then
  echo "error: $file has SHA-256 $actual, expected $expected" >&2
  exit 1
fi
