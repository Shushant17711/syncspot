"""`syncspot compare before.py after.py`: measured speedup of a fix, with its noise range."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile

USAGE = """syncspot compare [--runs N] [--warmup N] [--steps N] [--min-seconds S] [--json FILE]
                 before.py after.py [-- args...]

Times both scripts without the profiler, alternating before/after runs (default 5 each),
and prints the median step time of each, the speedup, and how much it varied between
rounds. Steps are counted at optimizer.step(). Arguments after `--` go to both scripts.
Exit code: 0 after is faster beyond the noise, 1 otherwise, 2 a script failed."""


def _parse(argv: list[str]):
    args: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, args = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="syncspot compare", usage=USAGE)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--min-seconds", type=float, default=2.0)
    ap.add_argument("--json", metavar="FILE")
    ap.add_argument("before")
    ap.add_argument("after")
    a = ap.parse_args(argv)
    a.args = args
    return a


def _time_once(script: str, a) -> dict:
    fd, out = tempfile.mkstemp(prefix="syncspot-", suffix=".json")
    os.close(fd)
    try:
        cmd = [sys.executable, "-m", "syncspot._timer", "--warmup", str(a.warmup), "--steps", str(a.steps),
               "--min-seconds", str(a.min_seconds), script, *a.args]
        env = dict(os.environ, SYNCSPOT_TIMING_OUT=out)
        p = subprocess.run(cmd, env=env, cwd=os.path.dirname(os.path.abspath(script)) or None,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            with open(out) as f:
                r = json.load(f)
        except (OSError, ValueError):
            r = {"ms": 0.0, "steps": 0, "error": (p.stderr or "no result")[-400:]}
        return r
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass


def _fmt(x: float) -> str:
    return f"{x:+.1%}"


def compare(a) -> tuple[dict, str]:
    before, after, ratios = [], [], []
    for i in range(a.runs):
        # ABBA order: drift in GPU clocks or temperature hits both sides alike
        order = [("b", a.before), ("a", a.after)] if i % 2 == 0 else [("a", a.after), ("b", a.before)]
        got = {}
        for side, script in order:
            r = _time_once(script, a)
            if r.get("error") or not r.get("steps"):
                why = r.get("error") or f"no timed steps (saw {r.get('steps_seen', 0)} optimizer steps, " \
                                        f"warm-up is {a.warmup})"
                return {"error": f"{script}: {why}"}, f"syncspot compare: {script} failed: {why}"
            got[side] = r
        before.append(got["b"]); after.append(got["a"])
        ratios.append(got["b"]["ms"] / got["a"]["ms"] - 1)
        print(f"  round {i + 1}/{a.runs}: before {got['b']['ms']:.2f} ms/step, after {got['a']['ms']:.2f} ms/step "
              f"({_fmt(ratios[-1])})", file=sys.stderr)
    mb = statistics.median(r["ms"] for r in before)
    ma = statistics.median(r["ms"] for r in after)
    speedup = mb / ma - 1
    lo, hi = min(ratios), max(ratios)
    beyond = lo > 0
    res = {"before_ms": mb, "after_ms": ma, "speedup": speedup, "round_speedups": ratios,
           "range": [lo, hi], "runs": a.runs, "steps_each": [r["steps"] for r in before + after],
           "seconds_each": [r["seconds"] for r in before + after], "faster_beyond_noise": beyond}
    short = min(r["seconds"] for r in before + after) < 0.9 * a.min_seconds
    L = [f"syncspot compare: {a.runs} alternating runs each, no profiler",
         f"  before  {mb:.2f} ms/step   {a.before}",
         f"  after   {ma:.2f} ms/step   {a.after}",
         f"  after is {abs(speedup):.1%} {'faster' if speedup >= 0 else 'slower'} "
         f"(rounds ranged {_fmt(lo)} to {_fmt(hi)})"]
    if beyond:
        L.append("  every round was faster: the speedup is real")
    elif hi < 0:
        L.append("  every round was slower: the change made the step slower")
    else:
        L.append("  the rounds disagree: the difference is within the noise of this machine")
    if short:
        L.append(f"  (some scripts ended before {a.min_seconds:g} s of timing; let them run more steps "
                 "for a steadier number)")
    return res, "\n".join(L)


def run(argv: list[str]) -> int:
    a = _parse(argv)
    res, text = compare(a)
    print(text)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)
    if "error" in res:
        return 2
    return 0 if res["faster_beyond_noise"] else 1
