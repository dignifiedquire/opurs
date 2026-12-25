"""Times opurs and builds of libopus in turn, and prints the time of opurs relative to each.

Usage: speed.py {plain|dnn} ROUNDS LIBS OPURS_NOW OPURS_SAFE
"""
import glob
import json
import os
import statistics
import subprocess
import sys

kind, rounds, libs, now, safe = sys.argv[1:]
rounds = int(rounds)
CASES = {
    "plain": [
        ("encode", "voice12k", 5), ("encode", "voice12k", 10),
        ("encode", "voice32k", 5), ("encode", "voice32k", 10),
        ("encode", "music64k", 5), ("encode", "music64k", 10),
        ("encode", "music128k", 5), ("encode", "music128k", 10),
        ("decode", "voice12k", 0), ("decode", "voice32k", 0),
        ("decode", "music64k", 0), ("decode", "music128k", 0),
        ("decode-lossy", "voice12k", 0), ("decode-lossy", "music64k", 0),
    ],
    "dnn": [
        ("decode", "voice12k", 0), ("decode-lossy", "voice12k", 5),
        ("decode", "voice12k", 6), ("decode", "voice12k", 7),
        ("decode-bwe", "voice12k", 4), ("encode-dred", "voice32k", 10),
    ],
}[kind]
builds = {"base": [now, "opurs"], "new": [safe, "opurs"]}
for lib in sorted(glob.glob(f"{libs}/{kind}-*.so")):
    name = os.path.basename(lib)[len(kind) + 1:-3]
    builds[name] = [now, "libopus", "--library", lib]
builds["parity"] = [now, "libopus"]
control = "gcc-debian"
builds["control"] = builds[control]
prefix = ["taskset", "-c", "2", "env", "LD_LIBRARY_PATH=" + os.getcwd() + "/lib"]


def run(build, case, passes):
    command = prefix + build + [case[0], case[1], str(case[2]), "--passes", str(passes)]
    out = subprocess.run(command, capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"{command}: {out.stderr}")
    lines = dict(line.split(" ", 1) for line in out.stdout.splitlines() if " " in line)
    return [int(lines[k].split()[1]) for k in ("cycles", "instructions")] + [lines["output"]]


names = list(builds)
print(f"{len(builds)} builds, {rounds} rounds, ratios are opurs / C")
raw = {}
for case in CASES:
    label = f"{case[0]} {case[1]} {case[2]}"
    first = run(builds["base"], case, 2)[0]
    passes = max(3, round(6e8 / first))
    cycles = {name: [] for name in names}
    instructions = {name: [] for name in names}
    hashes = {}
    for r in range(rounds):
        k = r % len(names)
        order = names[k:] + names[:k]
        for name in order if r % 2 == 0 else reversed(order):
            c, i, digest = run(builds[name], case, passes)
            cycles[name].append(c)
            instructions[name].append(i)
            hashes[name] = digest
    raw[label] = {"cycles": cycles, "instructions": instructions}
    mid = {name: statistics.median(v) for name, v in cycles.items()}
    count = {name: statistics.median(v) for name, v in instructions.items()}
    fastest = min((n for n in names if n not in ("base", "new", "control", "parity")), key=mid.get)
    print(f"\n{label}: {passes} passes, fastest C {fastest}")
    for name in names:
        spread = (max(cycles[name]) - min(cycles[name])) / mid[name]
        print(f"  {name:15} {mid[name] / 1e6:9.2f} Mcycles  spread {spread:6.1%}"
              f"  base/ {mid['base'] / mid[name]:.3f} new/ {mid['new'] / mid[name]:.3f}"
              f"  {count[name] / 1e6:9.2f} Minstr base/ {count['base'] / count[name]:.3f}"
              f" new/ {count['new'] / count[name]:.3f}"
              f"  {'same' if hashes[name] == hashes['parity'] else 'as base' if hashes[name] == hashes['base'] else 'differs'}")
    sys.stdout.flush()
json.dump(raw, open(f"{kind}-{os.environ.get('TAG', 'all')}.json", "w"))
