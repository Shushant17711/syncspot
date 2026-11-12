"""Watch a few training steps: record where the GPU made Python wait, with a profiler trace."""

from __future__ import annotations

import sys
import threading
import time
import warnings
from dataclasses import dataclass, field

import torch

from ._where import Where, torch_frame, where

SYNC_MESSAGE = "called a synchronizing CUDA operation"


class _Done(BaseException):
    """Raised from the optimizer hook to stop the script once enough steps were measured."""


@dataclass
class Hit:
    """One sync seen from Python: when it finished and which line caused it."""

    t_ns: int  # time.time_ns() just after the sync returned (same clock as the profiler)
    user: Where | None
    lib: Where | None  # first frame in your own code when `user` is inside a package
    torch_fn: tuple[str, str] | None  # (file inside torch, function) if the sync came through torch's Python code
    explicit: str | None = None  # "synchronize", "empty_cache", "event.synchronize" for calls we wrap
    t0_ns: int | None = None  # start, for wrapped calls
    thread: int = 0


@dataclass
class Capture:
    hits: list[Hit] = field(default_factory=list)
    step_ns: list[int] = field(default_factory=list)  # step boundaries, first is the start of the window
    end_ns: int = 0  # when the GPU finished the measured steps (0: not known, use step_ns[-1])
    events: list = field(default_factory=list)
    device: str = ""
    warmup: int = 0
    steps_seen: int = 0
    plain_ms: float = 0.0  # ms/step timed after profiling, with no profiler or hooks (0: not timed)
    plain_steps: int = 0
    plain_s: float = 0.0  # length of the plain timing window


PLAIN_SKIP = 2  # steps after the profiler stops that are not timed (profiler teardown, re-warm)
PLAIN_MIN_S = 1.0  # time at least this long so short steps still give a steady average
PLAIN_MAX_STEPS = 2000


class Session:
    def __init__(self, warmup: int = 3, steps: int = 10, stop_at_limit: bool = False, auto_steps: bool = True,
                 plain_steps: int = 0):
        self.warmup = warmup
        self.plain_steps = plain_steps
        self._plain_n = -1  # -1: not in the plain timing phase
        self._plain_t0 = 0.0
        self.steps = steps
        self.stop_at_limit = stop_at_limit
        self.auto_steps = auto_steps
        self.cap = Capture(warmup=warmup)
        self._n = 0
        self._measuring = False
        self._finished = False
        self._prof = None
        self._handle = None
        self._patched: list[tuple[object, str, object]] = []
        self._old_showwarning = None
        self._old_filters = None
        self._lock = threading.Lock()
        self.report = None

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self) -> "Session":
        if not torch.cuda.is_available():
            raise RuntimeError("syncspot needs a CUDA GPU: torch.cuda.is_available() is False")
        if self.auto_steps:
            from torch.optim.optimizer import register_optimizer_step_post_hook

            self._handle = register_optimizer_step_post_hook(self._on_opt_step)
        if self.warmup <= 0:
            self._begin()
        return self

    def step(self) -> None:
        """Mark the end of one training step (for loops without a torch optimizer)."""
        self._on_step()

    def stop(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        if self._measuring:
            self._end()
        if self._plain_n >= 0:  # script ended during plain timing: keep what was timed
            self._finish_plain()
        if self.report is None:
            from .analyze import analyze

            self.report = analyze(self.cap)
        return self.report

    # ---- steps -------------------------------------------------------------------------------
    def _on_opt_step(self, opt, args, kwargs):
        self._on_step()

    def _on_step(self):
        if self._plain_n >= 0:
            self._plain_n += 1
            if self._plain_n == PLAIN_SKIP:
                torch.cuda.synchronize()
                self._plain_t0 = time.perf_counter()
            elif self._plain_n >= PLAIN_SKIP + self.plain_steps and (
                    time.perf_counter() - self._plain_t0 >= PLAIN_MIN_S
                    or self._plain_n >= PLAIN_SKIP + PLAIN_MAX_STEPS):
                self._finish_plain()
                if self.stop_at_limit:
                    raise _Done()
            return
        if self._finished:
            return
        self._n += 1
        self.cap.steps_seen = self._n
        if not self._measuring:
            if self._n >= self.warmup:
                self._begin()
            return
        self.cap.step_ns.append(time.time_ns())
        if len(self.cap.step_ns) - 1 >= self.steps:
            self._end(complete=True)
            if self.plain_steps > 0:
                self._plain_n = 0
                return
            if self.stop_at_limit:
                raise _Done()

    def _finish_plain(self):
        timed = self._plain_n - PLAIN_SKIP
        if timed > 0:
            torch.cuda.synchronize()
            self.cap.plain_ms = (time.perf_counter() - self._plain_t0) * 1000 / timed
            self.cap.plain_steps = timed
            self.cap.plain_s = time.perf_counter() - self._plain_t0
        self._plain_n = -1

    def _begin(self):
        torch.cuda.synchronize()
        self.cap.device = torch.cuda.get_device_name()
        from torch.profiler import ProfilerActivity, profile

        self._prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True)
        self._prof.__enter__()
        self._install()
        self._measuring = True
        self.cap.step_ns.append(time.time_ns())

    def _end(self, complete: bool = False):
        """complete: the last step boundary closes a full step, so the GPU work still queued
        belongs to the measured steps and the window ends when the GPU finishes it."""
        self._measuring = False
        self._finished = True
        self._uninstall()
        torch.cuda.synchronize()
        if self.cap.step_ns:
            self.cap.end_ns = time.time_ns() if complete else self.cap.step_ns[-1]
        self._prof.__exit__(None, None, None)
        self.cap.events = list(self._prof.profiler.kineto_results.events())
        self._prof = None

    # ---- hooks -------------------------------------------------------------------------------
    def _install(self):
        self._old_filters = warnings.filters[:]
        warnings.filterwarnings("always", message=SYNC_MESSAGE)
        self._old_showwarning = warnings.showwarning
        warnings.showwarning = self._showwarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "prototype feature" notice
            torch.cuda.set_sync_debug_mode("warn")
        warnings.filterwarnings("always", message=SYNC_MESSAGE)
        self._wrap(torch.cuda, "synchronize", "synchronize")
        self._wrap(torch.cuda, "empty_cache", "empty_cache")
        self._wrap(torch.cuda.Event, "synchronize", "event.synchronize")

    def _uninstall(self):
        torch.cuda.set_sync_debug_mode(0)
        for obj, name, orig in reversed(self._patched):
            setattr(obj, name, orig)
        self._patched.clear()
        if warnings.showwarning == self._showwarning:  # bound methods: == not is
            warnings.showwarning = self._old_showwarning
        if self._old_filters is not None:
            warnings.filters[:] = self._old_filters
            warnings._filters_mutated() if hasattr(warnings, "_filters_mutated") else None

    def _wrap(self, obj, name, kind):
        orig = getattr(obj, name)
        session = self

        def wrapper(*a, **k):
            if not session._measuring:
                return orig(*a, **k)
            t0 = time.time_ns()
            try:
                return orig(*a, **k)
            finally:
                f = sys._getframe(1)
                user, lib = where(f)
                session._add(Hit(time.time_ns(), user, lib, None, kind, t0, threading.get_ident()))

        wrapper.__wrapped__ = orig
        setattr(obj, name, wrapper)
        self._patched.append((obj, name, orig))

    def _showwarning(self, message, category, filename, lineno, file=None, line=None):
        if self._measuring and SYNC_MESSAGE in str(message):
            t = time.time_ns()
            f = sys._getframe(1)
            user, lib = where(f)
            self._add(Hit(t, user, lib, torch_frame(f), thread=threading.get_ident()))
            return
        if self._old_showwarning is not None:
            return self._old_showwarning(message, category, filename, lineno, file, line)

    def _add(self, hit: Hit):
        with self._lock:
            self.cap.hits.append(hit)

    # make sure the user's own filters can't hide sync warnings once measuring started
    def _refilter(self):
        if self._measuring and not any(f[0] == "always" and f[1] is not None and f[1].pattern == SYNC_MESSAGE for f in warnings.filters[:1]):
            warnings.filterwarnings("always", message=SYNC_MESSAGE)


class watch:
    """Context manager: `with syncspot.watch() as w: ...` then `print(w.report)`.

    Steps are counted at each `optimizer.step()`; call `w.step()` yourself in loops without one.
    With warmup=0 the whole block is measured.
    """

    def __init__(self, warmup: int = 0, steps: int = 10**9):
        self.session = Session(warmup=warmup, steps=steps)
        self.report = None

    def step(self):
        self.session.step()

    def __enter__(self):
        self.session.start()
        return self

    def __exit__(self, *exc):
        # no step boundaries inside the block: measure the whole block as one step.
        # Otherwise work after the last step() is a partial step and is left out.
        if self.session._measuring and len(self.session.cap.step_ns) == 1:
            self.session.cap.step_ns.append(time.time_ns())
            self.session._end(complete=True)
        self.report = self.session.stop()
        return False
