"""`syncspot compare` runs both scripts without the profiler and reports the speedup."""

import json
import os
import subprocess
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

SCRIPT = """
import torch
m = torch.nn.Linear(256, 256).cuda()
opt = torch.optim.SGD(m.parameters(), 0.01)
x = torch.randn(64, 256, device="cuda")
for _ in range(STEPS):
    loss = m(x).square().mean()
    loss.backward(); opt.step(); opt.zero_grad()
    EXTRA
"""


def _write(tmp_path, name, steps, extra="pass"):
    p = tmp_path / name
    p.write_text(SCRIPT.replace("STEPS", str(steps)).replace("EXTRA", extra))
    return str(p)


def _compare(*args):
    return subprocess.run([sys.executable, "-m", "syncspot", "compare", *args],
                          capture_output=True, text=True, timeout=300)


def test_compare_reports_both_and_json(tmp_path):
    b = _write(tmp_path, "before.py", 200, "loss.item()")
    a = _write(tmp_path, "after.py", 200)
    out = tmp_path / "r.json"
    p = _compare("--runs", "2", "--min-seconds", "0.1", "--json", str(out), b, a)
    assert p.returncode in (0, 1), p.stderr
    assert "before" in p.stdout and "after" in p.stdout and "ms/step" in p.stdout
    r = json.loads(out.read_text())
    assert r["before_ms"] > 0 and r["after_ms"] > 0 and len(r["round_speedups"]) == 2


def test_compare_too_few_steps_is_an_error(tmp_path):
    b = _write(tmp_path, "before.py", 3)
    a = _write(tmp_path, "after.py", 3)
    p = _compare("--runs", "1", b, a)
    assert p.returncode == 2 and "no timed steps" in p.stdout


def test_compare_script_crash_is_reported(tmp_path):
    b = _write(tmp_path, "before.py", 50, "raise ValueError('boom')")
    a = _write(tmp_path, "after.py", 50)
    p = _compare("--runs", "1", b, a)
    assert p.returncode == 2 and "boom" in p.stdout
