#!/usr/bin/env bash
set -euo pipefail

# Prints the Rust and C assembly of a function together, from the hot_functions benchmark built
# with Chromium's flags for libopus.
#
# Usage: ./scripts/compare_asm.sh FUNCTION
#
# FUNCTION is a part of the name, in any case: mdct_forward finds clt_mdct_forward_c as well. A
# function inlined everywhere has no assembly of its own, so its callers are listed instead.
# CC, CFLAGS and CARGO_TARGET_DIR override the defaults. It needs objdump, from binutils or Xcode.

if [ $# -ne 1 ]; then
    echo "usage: $0 FUNCTION" >&2
    exit 2
fi
name=$1
cd "$(dirname "$0")/.."

export CC="${CC:-clang}" CFLAGS="${CFLAGS:--O3 -ffp-contract=off}" OPUS_SYS_STOCK_FLAGS=1
export OPUS_SYS_NO_CUSTOM_MODES=1
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/bench-chromium}"
objdump=(objdump -d -l -C --no-show-raw-insn)
if [ "$(uname -s)" = Darwin ]; then
    # The line numbers of C are in archives that only the link step sees.
    export CARGO_PROFILE_BENCH_SPLIT_DEBUGINFO=packed
fi
if [ "$(uname -m)" = x86_64 ]; then
    objdump+=(-M intel)
fi

exe=$(cargo bench -p opurs-tools --features hot-functions --bench hot_functions --no-run \
    --message-format=json | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p' | tail -n 1)
if [ -d "$exe.dSYM" ]; then
    objdump+=("--dsym=$exe.dSYM")
fi
asm=$exe.asm
if [ ! -s "$asm" ] || [ "$exe" -nt "$asm" ]; then
    "${objdump[@]}" "$exe" > "$asm.tmp"
    mv "$asm.tmp" "$asm"
fi

# Finds the definitions of matching functions, as the path in the line table, the first and last
# line, and the name.
find_definitions() {
    find src libopus-sys/opus/celt libopus-sys/opus/silk libopus-sys/opus/src \
        \( -name '*.rs' -o -name '*.[ch]' \) ! -path '*/tests/*' ! -path '*/fixed/*' \
        ! -path '*/mips/*' -exec grep -il -- "$name" {} + | sort | while read -r file; do
        awk -v name="$name" -v path="${file#libopus-sys/opus/}" '
            function function_name(line) {
                if (path ~ /\.rs$/) {
                    if (line !~ /^ *(pub(\([a-z]+\))? )?(const )?(unsafe )?fn [A-Za-z0-9_]+/) return ""
                    sub(/^.*fn /, "", line)
                    sub(/[^A-Za-z0-9_].*/, "", line)
                    return line
                }
                if (line !~ /^[A-Za-z].*[A-Za-z0-9_]\(/ || line ~ /^typedef|^return/) return ""
                sub(/ *\(.*/, "", line)
                sub(/.*[^A-Za-z0-9_]/, "", line)
                return line
            }
            found == "" {
                found = function_name($0)
                if (index(tolower(found), tolower(name)) == 0) found = ""
                if (found == "") next
                first = NR
                body = 0
                match($0, /^ */)
                indent = substr($0, 1, RLENGTH)
            }
            !body && /;[ \t]*$/ { found = ""; next }
            /\{/ { body = 1 }
            body && index($0, indent "}") == 1 { print path, first, NR, found; found = "" }
        ' "$file"
    done
}

find_definitions | awk -v name="$name" -v script="$0" '
    function short(symbol) {
        if (match(symbol, /bench_[A-Za-z0-9_]+/)) return substr(symbol, RSTART, RLENGTH)
        sub(/^.*::/, "", symbol)
        return symbol
    }
    function language(symbol) { return symbol ~ /::/ ? "Rust" : "C" }
    # The closure of a benchmark that calls the Rust function.
    function is_benchmark(symbol) {
        return symbol ~ /^hot_functions::compare::call/ && symbol ~ /closure#0/
    }
    function is_shown(symbol) {
        return index(tolower(symbol), tolower(name)) &&
            (symbol !~ /criterion::|hot_functions::/ || is_benchmark(symbol))
    }
    function finish_symbol() {
        if (shown && count) {
            printf "\n== %s: %s (%d instructions)\n%s", language(symbol), symbol, count, listing
            summary = summary sprintf("%8d  %-4s  %s\n", count, language(symbol), symbol)
        }
        listing = padding = ""
        count = padded = 0
    }
    FILENAME == "-" {
        definitions++
        path[definitions] = $1
        first[definitions] = $2
        last[definitions] = $3
        defined[definitions] = $4
        next
    }
    /^[0-9a-f]+ <.*>:$/ {
        finish_symbol()
        symbol = $0
        sub(/^[0-9a-f]+ </, "", symbol)
        sub(/>:$/, "", symbol)
        raw = symbol
        if (symbol !~ /::/) sub(/^_/, "", symbol)
        shown = is_shown(symbol)
        inlined = 0
        next
    }
    /^(; )?\/.*:[0-9]+/ {
        location = $0
        sub(/^; /, "", location)
        sub(/ \(.*/, "", location)
        line = location
        sub(/.*:/, "", line)
        sub(/:[0-9]+$/, "", location)
        inlined = 0
        for (i = 1; i <= definitions; i++)
            if (line + 0 >= first[i] && line + 0 <= last[i] &&
                substr(location, length(location) - length(path[i])) == "/" path[i])
                inlined = i
        next
    }
    /^ *[0-9a-f]+:[ \t]/ {
        if (inlined) uses[inlined, symbol]++
        if (!shown) next
        # A jump within the function needs only the offset, because symbols of generics are long.
        if (target = index($0, "<" raw "+"))
            $0 = substr($0, 1, target) substr($0, target + 1 + length(raw))
        # Alignment after the last instruction is not part of the function.
        if ($0 ~ /[ \t](nop|int3|xchg +ax,ax|data16|cs nop)/) {
            padding = padding $0 "\n"
            padded++
            next
        }
        listing = listing padding $0 "\n"
        count += padded + 1
        padding = ""
        padded = 0
    }
    END {
        finish_symbol()
        print "\n== Instructions"
        printf "%s", (summary == "" ? "no symbol matches " name "\n" : summary)
        for (i = 1; i <= definitions; i++) {
            own = 0
            callers = ""
            for (key in uses) {
                split(key, part, SUBSEP)
                if (part[1] != i) continue
                caller = part[2]
                if (caller == defined[i] || caller ~ ("::" defined[i] "$")) own = 1
                else if (is_shown(caller))
                    callers = callers sprintf("    %5d in %s, shown above\n", uses[key], caller)
                else if (caller !~ /criterion::|hot_functions::/ || is_benchmark(caller))
                    callers = callers sprintf("    %5d in %s, see %s %s\n", uses[key], caller,
                        script, short(caller))
            }
            if (!own && callers != "")
                printf "\n%s (%s:%d) is always inlined. Instructions from its lines:\n%s",
                    defined[i], path[i], first[i], callers
        }
    }
' - "$asm"
