"""Times programs in turn. Usage: speed.py ROUNDS BASE OTHER... (each built from codec_cycles)"""
import statistics, subprocess, sys
rounds, names = int(sys.argv[1]), sys.argv[2:]
CASES = [("decode-lossy", "voice12k", 5), ("decode", "voice12k", 6), ("decode", "voice12k", 7),
         ("decode-bwe", "voice12k", 4), ("encode-dred", "voice32k", 10), ("decode", "voice12k", 0)]
def run(name, case, passes, offset):
    out = subprocess.run(["taskset", "-c", "2", "./" + name, "opurs", *map(str, case), "--passes", str(passes), "--heap-offset", str(offset)],
                         capture_output=True, text=True)
    if out.returncode: sys.exit(out.stderr)
    lines = dict(l.split(" ", 1) for l in out.stdout.splitlines() if " " in l)
    return [int(lines[k].split()[1]) for k in ("cycles", "instructions")] + [lines["output"]]
for case in CASES:
    passes = max(3, round(6e8 / run(names[0], case, 2, 0)[0]))
    data = {n: [] for n in names + ["again"]}
    for r in range(rounds):
        order = list(data)[r % len(data):] + list(data)[:r % len(data)]
        for n in order: data[n].append(run(names[0] if n == "again" else n, case, passes, 64 * r))
    base = data[names[0]]
    print(*case)
    for n, d in data.items():
        c = [statistics.median(x[i] for x in d) for i in (0, 1)]
        b = [statistics.median(x[i] for x in base) for i in (0, 1)]
        cs = [x[0] for x in d]
        print(f"  {n:8} {c[0]/1e6:9.3f} Mcycles {c[0]/b[0]:.4f} spread {(max(cs)-min(cs))/c[0]:.2%}  {c[1]/1e6:9.3f} Minstr {c[1]/b[1]:.4f}  {'same' if d[0][2]==base[0][2] else 'DIFFERS'}")
    sys.stdout.flush()
