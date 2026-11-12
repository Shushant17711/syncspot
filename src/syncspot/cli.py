"""Command line: `syncspot run train.py [args...]`."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys

from .session import Session, _Done

USAGE = """syncspot run [--warmup N] [--steps N] [--plain-steps N] [--keep-going] [--json FILE] (script.py | -m module) [args...]

Runs your training script, skips N warm-up optimizer steps (default 3), measures the next
N steps (default 10) with the PyTorch profiler, then times at least N more steps (--plain-steps,
default 20, and at least 1 s) without it, prints every line that made the GPU wait for Python, and stops
the script. Edit the script and run again to see the measured change in step time. Exit code: 0 no syncs worth fixing, 1 syncs found, 2 no GPU."""


def _parse(argv: list[str]):
    ap = argparse.ArgumentParser(prog="syncspot run", usage=USAGE)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--plain-steps", type=int, default=20, help="minimum steps timed without the profiler (0: skip)")
    ap.add_argument("--keep-going", action="store_true", help="let the script keep running after the report")
    ap.add_argument("--json", metavar="FILE", help="also write the report as JSON ('-' for stdout only JSON)")
    ap.add_argument("-m", dest="module", action="store_true", help="run a module, like python -m")
    ap.add_argument("target")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    return ap.parse_args(argv)


def _history_file(target: str) -> tuple[str, str]:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "syncspot", "last.json"), target


def _previous(target: str):
    path, key = _history_file(target)
    try:
        with open(path) as f:
            return json.load(f).get(key)
    except (OSError, ValueError):
        return None


def _remember(target: str, summary: dict) -> None:
    path, key = _history_file(target)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = {}
        data[key] = summary
        with open(path, "w") as f:
            json.dump(data, f)
    except OSError:
        pass


def run(argv: list[str]) -> int:
    a = _parse(argv)
    import torch

    if not torch.cuda.is_available():
        print("syncspot: no CUDA GPU found (torch.cuda.is_available() is False). GPU->CPU syncs only "
              "happen on a GPU, so there is nothing to measure.", file=sys.stderr)
        return 2
    s = Session(warmup=a.warmup, steps=a.steps, stop_at_limit=not a.keep_going, auto_steps=True,
                plain_steps=a.plain_steps)
    old_argv = sys.argv[:]
    sys.argv = [a.target, *a.args]
    if not a.module:
        sys.path.insert(0, os.path.dirname(os.path.abspath(a.target)))
    error = None
    s.start()
    try:
        if a.module:
            runpy.run_module(a.target, run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(a.target, run_name="__main__")
    except _Done:
        pass
    except SystemExit:
        pass
    except BaseException as e:  # the script crashed: still report what we saw
        error = e
    finally:
        sys.argv = old_argv
    rep = s.stop()
    if os.environ.get("RANK", "0") != "0":  # under torchrun every rank sees the same code
        return 0
    if rep.steps:
        run_key = " ".join([os.path.abspath(a.target) if not a.module else a.target, *a.args])
        rep.previous = _previous(run_key)
        _remember(run_key, rep.summary())
    if a.json == "-":
        print(rep.to_json())
    else:
        print(rep, file=sys.stderr if a.keep_going else sys.stdout)
        if a.json:
            with open(a.json, "w") as f:
                f.write(rep.to_json())
    if error is not None:
        print(f"\n(your script raised {type(error).__name__}: {error})", file=sys.stderr)
    return 1 if rep.major else 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE + "\n\nAlso: syncspot compare before.py after.py  (measured speedup of a fix; --help for more)")
        return 0
    if argv[0] == "run":
        return run(argv[1:])
    if argv[0] == "compare":
        from .compare import USAGE as CU, run as compare_run

        if len(argv) == 1 or argv[1] in ("-h", "--help"):
            print(CU)
            return 0
        return compare_run(argv[1:])
    if argv[0] in ("--version", "version"):
        from . import __version__
        print(__version__)
        return 0
    print(f"unknown command {argv[0]!r}\n\n{USAGE}", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main())
