"""Run every reproducer under syncspot and check the result.

rNN_*.py  a sync pattern: syncspot must report the `# expect:` kind at the line marked `# SYNC`.
fNN_*.py  the same script with the fix: it must not report a sync worth fixing.

Both versions are also timed without syncspot (median of 5 interleaved runs, 300 steps each), so the
"measured" saving can be compared with syncspot's "estimated" one.

Usage: python score.py [path/to/syncspot executable]
"""
import glob, json, os, re, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
exe = sys.argv[1] if len(sys.argv) > 1 else "syncspot"


def run(path):
    p = subprocess.run([exe, "run", "--json", "-", path], capture_output=True, text=True, cwd=HERE, timeout=600)
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"error": (p.stderr or p.stdout)[-400:], "sites": []}


def timed(path, repeats=3):
    """Median ms/step of plain runs (no syncspot); the caller interleaves bug and fixed runs."""
    env = dict(os.environ, BENCH_STEPS="300")
    p = subprocess.run([sys.executable, "_timer.py", path], capture_output=True, text=True, cwd=HERE, env=env, timeout=600)
    return float(p.stdout.split()[-1])


def major(rep):
    return [s for s in rep["sites"] if s["level"] != "expected" and s["saving_fraction"] >= 0.01]


def where(s):
    w = s.get("where")
    return (os.path.basename(w["file"]), w["line"]) if w else None


rows, ok_all = [], True
for rpath in sorted(glob.glob(os.path.join(HERE, "r[0-9][0-9]_*.py"))):
    name = os.path.basename(rpath)
    fpath = os.path.join(HERE, "f" + name[1:])
    src = open(rpath).read()
    kind = re.search(r"# expect: (\S+)", src).group(1)
    line = next(i + 1 for i, l in enumerate(src.splitlines()) if l.rstrip().endswith("# SYNC"))
    r, f = run(rpath), run(fpath)
    hit = [s for s in r["sites"] if s["kind"] == kind and where(s) == (name, line)]
    found = bool(hit)
    tr, tf = [], []
    for _ in range(5):  # interleaved, so clock and temperature drift hit both versions alike
        tr.append(timed(rpath)); tf.append(timed(fpath))
    r["step_ms"], f["step_ms"] = statistics.median(tr), statistics.median(tf)
    clean = "error" not in f and not major(f)
    ok_all &= found and clean
    speed = r["step_ms"] / f["step_ms"] if r.get("step_ms") and f.get("step_ms") else 0.0
    est = hit[0]["saving_fraction"] if hit else 0.0
    rows.append((name[:-3], kind, "yes" if found else "NO", "yes" if clean else "NO",
                 r.get("syncs_per_step", 0), f.get("syncs_per_step", 0), r.get("step_ms", 0), f.get("step_ms", 0), speed, est,
                 "" if found else ", ".join(f"{s['kind']}@{where(s)}" for s in r["sites"]) or r.get("error", "nothing")[-200:],
                 "" if clean else ", ".join(f"{s['kind']}@{where(s)}" for s in major(f)) or f.get("error", "")[-200:]))

w = max(len(x[0]) for x in rows)
print(f"{'case':<{w}}  {'kind':<18} found clean  syncs/step  ms/step (bug -> fixed)  measured  estimated")
for n, k, fo, cl, rs, fs, rm, fm, sp, est, why_r, why_f in rows:
    print(f"{n:<{w}}  {k:<18} {fo:<5} {cl:<5}  {rs:4.1f} -> {fs:3.1f}  {rm:7.2f} -> {fm:7.2f}       {1 - 1 / sp if sp else 0:+6.1%}    {est:5.1%}")
    if why_r: print(f"{'':<{w}}    bug run reported: {why_r}")
    if why_f: print(f"{'':<{w}}    fixed run reported: {why_f}")
print(f"\nfound at the right line: {sum(x[2] == 'yes' for x in rows)}/{len(rows)}   "
      f"fixed versions clean: {sum(x[3] == 'yes' for x in rows)}/{len(rows)}")
sys.exit(0 if ok_all else 1)
