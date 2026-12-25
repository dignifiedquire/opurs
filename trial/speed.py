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
builds = {"now": [now, "opurs"], "safe": [safe, "opurs"]}
for lib in sorted(glob.glob(f"{libs}/{kind}-*.so")):
    name = os.path.basename(lib)[len(kind) + 1:-3]
    builds[name] = [now, "libopus", "--library", lib]
control = "gcc-debian"
builds["control"] = builds[control]
prefix = ["taskset", "-c", "2", "env", "LD_LIBRARY_PATH=/usr/arm-linux-gnueabihf/lib"]


def run(build, case, passes):
    command = prefix + build + [case[0], case[1], str(case[2]), "--passes", str(passes)]
    out = subprocess.run(command, capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"{command}: {out.stderr}")
    lines = dict(line.split(" ", 1) for line in out.stdout.splitlines() if " " in line)
    low, middle = map(int, lines["time"].split())
    return low, middle, lines["output"]


names = list(builds)
print(f"{len(builds)} builds, {rounds} rounds, ratios are opurs / C")
raw = {}
for case in CASES:
    label = f"{case[0]} {case[1]} {case[2]}"
    first = run(builds["now"], case, 1)[0]
    passes = max(2, round(250e6 / first))
    lows = {name: [] for name in names}
    hashes = {}
    for r in range(rounds):
        k = r % len(names)
        order = names[k:] + names[:k]
        for name in order if r % 2 == 0 else reversed(order):
            low, _, digest = run(builds[name], case, passes)
            lows[name].append(low)
            hashes[name] = digest
    raw[label] = lows
    low = {name: min(v) for name, v in lows.items()}
    mid = {name: statistics.median(v) for name, v in lows.items()}
    fastest = min((n for n in names if n not in ("now", "safe", "control")), key=mid.get)
    print(f"\n{label}: {passes} passes, fastest C {fastest} {mid[fastest] / 1e6:.2f} ms")
    for name in names:
        spread = (max(lows[name]) - low[name]) / low[name]
        print(f"  {name:15} {mid[name] / 1e6:9.3f} ms  min {low[name] / 1e6:9.3f}  spread {spread:6.1%}"
              f"  now/ {mid['now'] / mid[name]:.3f} safe/ {mid['safe'] / mid[name]:.3f}"
              f"  by min {low['now'] / low[name]:.3f} {low['safe'] / low[name]:.3f}"
              f"  {'same' if hashes[name] == hashes[control] else 'differs'}")
    sys.stdout.flush()
json.dump(raw, open(f"{kind}-{os.environ.get('TAG', 'all')}.json", "w"))
