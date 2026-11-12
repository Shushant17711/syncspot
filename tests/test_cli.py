"""Command-line checks that need no GPU (these are what CI runs)."""

import subprocess
import sys

import torch

import syncspot
from syncspot.cli import main


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "syncspot", *args], capture_output=True, text=True, timeout=120)


def test_help_and_version(capsys):
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "syncspot run" in out and "syncspot compare" in out
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == syncspot.__version__


def test_compare_help(capsys):
    assert main(["compare", "--help"]) == 0
    assert "alternating" in capsys.readouterr().out


def test_unknown_command():
    assert main(["frobnicate"]) == 64


def test_run_without_gpu_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    script = tmp_path / "t.py"
    script.write_text("print('should not run')\n")
    assert main(["run", str(script)]) == 2


def test_module_entry_point():
    p = _cli("--version")
    assert p.returncode == 0 and p.stdout.strip() == syncspot.__version__


def test_report_formats_without_gpu():
    from syncspot.report import Report, Site
    from syncspot._where import Where

    w = Where("train.py", 12, "main", "x = loss.item()", False)
    s = Site(kind="item", title=".item()", why="w", fix="f", level="sync", user=w, lib=None, op="aten::item",
             count=10, wait_ns=10_000_000, idle_ns=5_000_000, saving_ns=5_000_000, steps=10, step_ns=20_000_000)
    r = Report(device="test", warmup=3, steps_seen=13, steps=10, step_ms=20.0, gpu_busy=0.7, sites=[s],
               plain_ms=18.0, plain_steps=40, plain_s=1.2)
    text = str(r)
    assert "train.py:12" in text and "without the profiler: 18.0 ms/step" in text
    assert r.to_dict()["sites"][0]["kind"] == "item"
