#!/usr/bin/env bash
set -euo pipefail

# Writes a Markdown summary of the Criterion results of an opurs-tools benchmark.
#
# Usage: ./scripts/criterion_summary.sh BENCH [CRITERION_DIR [OUTPUT]]
#
# The benchmark itself lists its cases, so the summary shows those without a result too. It fails
# if no case has a complete result.

bench=$1
criterion_dir=${2:-target/criterion}
output=${3:-$criterion_dir/$bench-summary.md}

cases=$(cargo bench -q -p opurs-tools --bench "$bench" -- --list | sed -n 's/: benchmark$//p')

# Prints the median time of a case in nanoseconds, or a dash without a result.
median() {
    local file
    file=$criterion_dir/$1/$(tr / _ <<<"$2")/new/estimates.json
    if [ -f "$file" ]; then
        jq '.median.point_estimate' "$file"
    else
        echo -
    fi
}

compare() {
    awk -v id="$1" -v rust="$2" -v c="$3" '
        function ms(ns) { return ns == "-" ? "not measured" : sprintf("%.3f", ns / 1e6) }
        BEGIN {
            ratio = rust == "-" || c == "-" ? "" : sprintf("%.2f", rust / c)
            printf "| %s | %s | %s | %s |\n", id, ms(rust), ms(c), ratio
        }'
}

mkdir -p "$(dirname "$output")"
complete=0
{
    echo "# Results of $bench"
    echo
    echo "Medians from the Criterion results in \`$criterion_dir\`."
    for group in $(cut -d/ -f1 <<<"$cases" | uniq); do
        missing=()
        printf '\n## %s\n\n' "$group"
        if grep -q "^$group/rust/" <<<"$cases"; then
            echo "| Case | Rust (ms) | C (ms) | Rust/C |"
            echo "|---|---:|---:|---:|"
            for id in $(sed -n "s#^$group/rust/##p" <<<"$cases"); do
                rust=$(median "$group/rust" "$id")
                c=$(median "$group/c" "$id")
                if [ "$rust$c" = -- ]; then
                    missing+=("$id")
                else
                    compare "$id" "$rust" "$c"
                    [ "$rust" = - ] || [ "$c" = - ] || complete=$((complete + 1))
                fi
            done
        else
            echo "| Case | Rust (us) |"
            echo "|---|---:|"
            for id in $(sed -n "s#^$group/##p" <<<"$cases"); do
                rust=$(median "$group" "$id")
                if [ "$rust" = - ]; then
                    missing+=("$id")
                else
                    awk -v id="$id" -v rust="$rust" \
                        'BEGIN { printf "| %s | %.3f |\n", id, rust / 1e3 }'
                    complete=$((complete + 1))
                fi
            done
        fi
        if [ ${#missing[@]} -gt 0 ]; then
            printf '\nNot measured: %s\n' "${missing[*]}"
        fi
    done
} >"$output"

if [ "$complete" -eq 0 ]; then
    rm "$output"
    echo "error: $criterion_dir has no complete result of $bench" >&2
    exit 1
fi
echo "wrote $output"
