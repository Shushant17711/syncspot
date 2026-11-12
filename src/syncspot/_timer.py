"""Time a training script without the profiler: `python -m syncspot._timer [opts] script [args]`.

Used by `syncspot compare`. Steps are counted at optimizer.step(). Writes a JSON result to the
file named by $SYNCSPOT_TIMING_OUT so the script's own output can't get mixed into it.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time


class _Done(BaseException):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--min-seconds", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("-m", dest="module", action="store_true")
    ap.add_argument("target")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()

    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook

    st = {"n": 0, "t0": None, "timed": 0, "ms": 0.0, "s": 0.0}

    def finish():
        if st["t0"] is not None and st["n"] > a.warmup:
            torch.cuda.synchronize()
            st["s"] = time.perf_counter() - st["t0"]
            st["timed"] = st["n"] - a.warmup
            st["ms"] = st["s"] * 1000 / st["timed"]

    def hook(*_):
        st["n"] += 1
        if st["n"] == a.warmup:
            torch.cuda.synchronize()
            st["t0"] = time.perf_counter()
        elif st["n"] > a.warmup:
            timed = st["n"] - a.warmup
            if timed >= a.max_steps or (timed >= a.steps and time.perf_counter() - st["t0"] >= a.min_seconds):
                raise _Done()

    if a.warmup <= 0:
        a.warmup = 0
        torch.cuda.synchronize()
        st["t0"] = time.perf_counter()
    register_optimizer_step_post_hook(hook)
    sys.argv = [a.target, *a.args]
    error = None
    try:
        if a.module:
            runpy.run_module(a.target, run_name="__main__", alter_sys=True)
        else:
            sys.path.insert(0, os.path.dirname(os.path.abspath(a.target)))
            runpy.run_path(a.target, run_name="__main__")
    except (_Done, SystemExit):
        pass
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
    finish()
    out = {"ms": st["ms"], "steps": st["timed"], "seconds": st["s"], "steps_seen": st["n"], "error": error}
    path = os.environ.get("SYNCSPOT_TIMING_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    else:
        print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
