"""Report: which lines made the GPU wait, what it cost per step, how to fix it."""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field

from ._where import Where

MINOR_FRACTION = 0.01  # sites saving less than 1% of a step are listed in one line each


@dataclass
class Site:
    kind: str
    title: str
    why: str
    fix: str
    level: str
    user: Where | None  # first frame outside torch (may be inside a package)
    lib: Where | None  # your own line that called into that package
    op: str | None
    count: int = 0
    wait_ns: int = 0
    idle_ns: int = 0
    saving_ns: int = 0
    steps: int = 1
    step_ns: float = 0.0

    @property
    def per_step(self) -> float:
        return self.count / max(1, self.steps)

    @property
    def saving_ms(self) -> float:
        """Estimated time saved per step if this sync were removed."""
        return self.saving_ns / max(1, self.steps) / 1e6

    @property
    def fraction(self) -> float:
        return self.saving_ns / max(1, self.steps) / max(1.0, self.step_ns)

    @property
    def minor(self) -> bool:
        return self.fraction < MINOR_FRACTION

    def where(self) -> str:
        return self.user.short() if self.user else "(no Python line)"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "title": self.title, "level": self.level,
            "where": self.user.to_dict() if self.user else None,
            "called_from": self.lib.to_dict() if self.lib else None,
            "op": self.op, "count": self.count, "per_step": round(self.per_step, 3),
            "wait_ms_each": round(self.wait_ns / max(1, self.count) / 1e6, 3),
            "gpu_idle_ms_each": round(self.idle_ns / max(1, self.count) / 1e6, 3),
            "saving_ms_per_step": round(self.saving_ms, 3),
            "saving_fraction": round(self.fraction, 4),
            "why": self.why, "fix": self.fix,
        }


def _times(x: float) -> str:
    if abs(x - round(x)) < 0.05:
        return f"{round(x)}x per step"
    if 0 < x < 1 and round(1 / x) >= 2 and abs(1 / x - round(1 / x)) < 0.1:
        return f"once every {round(1 / x)} steps"
    return f"{x:.2g}x per step" if x < 1 else f"{x:.1f}x per step"


@dataclass
class Report:
    device: str = ""
    warmup: int = 0
    steps_seen: int = 0
    steps: int = 0
    step_ms: float = 0.0
    gpu_busy: float = 0.0
    idle_ms: float = 0.0
    plain_ms: float = 0.0  # ms/step without the profiler (0: not timed)
    plain_steps: int = 0
    plain_s: float = 0.0
    sites: list[Site] = field(default_factory=list)
    note: str = ""
    previous: dict | None = None  # summary of the last run of the same script, if any

    @property
    def syncs_per_step(self) -> float:
        return sum(s.count for s in self.sites) / max(1, self.steps)

    @property
    def saving_ms(self) -> float:
        return sum(s.saving_ms for s in self.sites if s.level != "expected")

    @property
    def major(self) -> list[Site]:
        return [s for s in self.sites if not s.minor and s.level != "expected"]

    def summary(self) -> dict:
        return {"step_ms": round(self.step_ms, 3),
                "gpu_busy": round(self.gpu_busy, 4), "syncs_per_step": round(self.syncs_per_step, 2),
                "saving_ms": round(self.saving_ms, 3), "steps": self.steps,
                "plain_ms": round(self.plain_ms, 3), "plain_steps": self.plain_steps}

    def to_dict(self) -> dict:
        return {"device": self.device, "warmup": self.warmup, **self.summary(),
                "sites": [s.to_dict() for s in self.sites], "note": self.note, "previous": self.previous}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def __str__(self) -> str:
        if not self.steps:
            return f"syncspot: {self.note}"
        L = [f"syncspot: measured {self.steps} steps on {self.device} (after {self.warmup} warm-up steps)",
             f"  step time {self.step_ms:.1f} ms on average, GPU busy {self.gpu_busy:.0%} of the time"]
        if self.plain_ms:
            L.append(f"  without the profiler: {self.plain_ms:.1f} ms/step over {self.plain_steps} steps "
                     f"(the profiler made steps {self.step_ms / self.plain_ms - 1:+.0%} slower)")
            if self.plain_s < 0.9:
                L.append(f"  (the script ended after {self.plain_s * 1000:.0f} ms of plain timing; changes under "
                         "about 20% can be noise, let it run longer for a steadier number)")
        if self.previous:
            p = self.previous
            key = "plain_ms" if self.plain_ms and p.get("plain_ms") else "step_ms"
            was, now = p[key], getattr(self, key)
            how = "without the profiler" if key == "plain_ms" else "profiled"
            L.append(f"  last run of this script: {was:.1f} ms/step, {p['syncs_per_step']:.1f} syncs/step "
                     f"-> now {now:.1f} ms/step ({(now - was) / was:+.1%}, {how}), "
                     f"{self.syncs_per_step:.1f} syncs/step")
        if not self.sites:
            L.append("  no GPU->CPU syncs in the measured steps")
            if self.gpu_busy < 0.8:
                L.append(f"  the GPU is idle {1 - self.gpu_busy:.0%} of the time anyway: the loop is limited by "
                         "Python, launch overhead or data loading, not by syncs")
            return "\n".join(L)
        n_lines = len({s.where() for s in self.sites})
        frac = self.saving_ms / max(1e-9, self.step_ms)
        L.append(f"  {self.syncs_per_step:.1f} syncs per step at {n_lines} line(s); removing them could save "
                 f"up to {self.saving_ms:.1f} ms per step ({frac:.0%})")
        L.append("  (an upper bound: the profiler slows each step, which makes syncs look costlier; "
                 "time the fix to know)")
        if frac < 0.03 and self.gpu_busy < 0.8:
            L.append(f"  the GPU is idle {1 - self.gpu_busy:.0%} of the time, but syncs explain little of it: the "
                     "loop is limited by Python, launch overhead or data loading")
        elif frac < 0.03:
            L.append("  syncs cost little here: the GPU stays busy, so there is not much to gain")
        major = self.major
        for i, s in enumerate(major, 1):
            L.append("")
            L.append(f"[{i}] up to {s.saving_ms:.1f} ms/step ({s.fraction:.0%})   {s.where()}")
            if s.user and s.user.code:
                L.append(f"      {s.user.code}")
            if s.lib:
                L.append(f"    called from {s.lib.short()}: {s.lib.code}")
            L.append(f"    what: {s.title}, {_times(s.per_step)}")
            w = s.wait_ns / max(1, s.count) / 1e6
            idle = s.idle_ns / max(1, s.count) / 1e6
            L.append(f"    cost: each time, Python waited {w:.2f} ms for the GPU, then the GPU sat idle {idle:.2f} ms")
            L += textwrap.wrap(f"why: {s.why}", 96, initial_indent="    ", subsequent_indent="         ")
            L += textwrap.wrap(f"fix: {s.fix}", 96, initial_indent="    ", subsequent_indent="         ")
        rest = [s for s in self.sites if s not in major]
        if rest:
            L.append("")
            L.append("small or expected (no need to act):")
            for s in rest:
                tag = " [part of a torch feature]" if s.level == "expected" else ""
                L.append(f"  {s.where()}  {s.title}, {_times(s.per_step)}, up to {s.saving_ms:.2f} ms/step "
                         f"({s.fraction:.1%}){tag}")
        return "\n".join(L)
