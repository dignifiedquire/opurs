#!/usr/bin/env bash
# Prints the functions that take the most cycles in opurs and in C.
set -uo pipefail
perf=$1
export LD_LIBRARY_PATH=$PWD/lib
sed 's/ asimddp//' /proc/cpuinfo > cpuinfo
sudo mount --bind cpuinfo /proc/cpuinfo
mkdir -p profile
profile() { # CASE COMMAND...
  local name=${1// /-}-$2
  shift 2
  echo "===== $name"
  "$perf" record -q -e cycles:u -F 4999 -o p.data "$@" > /dev/null 2> p.err || tail -3 p.err
  "$perf" report -i p.data --stdio --no-children -g none --percent-limit 0.3 --show-total-period 2>/dev/null |
    grep -v '^#' | grep . | sed 's/  */ /g' > "profile/$name.txt"
  head -24 "profile/$name.txt"
}
for case in "encode voice12k 5" "encode voice32k 10" "encode music64k 5" "encode music64k 10" \
  "decode voice12k 0" "decode music64k 0" "decode-lossy music64k 0"; do
  passes=20
  [[ $case = encode* ]] || passes=80
  profile "$case" now ./now-plain opurs $case --passes $passes
  profile "$case" safe ./safe-plain opurs $case --passes $passes
  profile "$case" clang ./now-plain libopus --library c/plain-clang-O3.so $case --passes $passes
  profile "$case" gcc ./now-plain libopus --library c/plain-gcc-O3.so $case --passes $passes
done
for case in "decode-lossy voice12k 5" "decode voice12k 6" "decode voice12k 7" \
  "decode-bwe voice12k 4" "encode-dred voice32k 10"; do
  profile "$case" now ./now-dnn opurs $case --passes 10
  profile "$case" clang ./now-dnn libopus --library c/dnn-clang-O3.so $case --passes 10
  profile "$case" gcc ./now-dnn libopus --library c/dnn-gcc-O3.so $case --passes 10
done
