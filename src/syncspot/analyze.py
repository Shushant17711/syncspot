"""Turn a profiler trace plus the Python lines we saw into per-line sync costs."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import torch

from .explain import classify
from .report import Report, Site
from .session import Capture, Hit

# CUDA runtime/driver calls that make the CPU wait for the GPU
SYNC_CALLS = {
    "cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy",
    "cudaFree", "cudaFreeHost", "cuStreamSynchronize", "cuCtxSynchronize", "cuEventSynchronize",
    "cuMemFree", "cuMemFree_v2", "cudaMemcpy2D",
}
# calls the debug mode warns about (c10::cuda::stream_synchronize / memcpy_and_sync)
WARNED_CALLS = {"cudaStreamSynchronize", "cuStreamSynchronize"}
NOISE_NS = 100_000
_COPY_OPS = {"aten::to", "aten::_to_copy", "aten::copy_"}
# kinds that only say "a value was read"; a more specific kind seen at the same line wins
_GENERIC = {"item", "python-number", "other"}  # unexplained syncs shorter than 0.1 ms are allocator noise


@dataclass
class _Ev:
    name: str
    kind: str
    tid: int
    t0: int
    t1: int
    corr: int
    shape0: list | None = None  # shape of the first input (copy ops only)


@dataclass
class Instance:
    tid: int
    t0: int
    t1: int
    wait: int
    calls: list[str]
    chain: list[str]  # enclosing CPU events, outermost first
    memcpy: list[str] = field(default_factory=list)
    hit: Hit | None = None
    idle_after: int = 0
    saving: int = 0
    scalar_copy: bool = False  # the copy inside this sync is of a 0-d value, e.g. x[idx] = 1.0

    @property
    def op(self) -> str | None:
        return next((n for n in self.chain if n.startswith("aten::")), None)


def _events(raw) -> tuple[list[_Ev], list[tuple[int, int]], dict[int, str]]:
    cpu: list[_Ev] = []
    gpu: list[tuple[int, int]] = []
    memcpy_by_corr: dict[int, str] = {}
    CUDA = torch.autograd.DeviceType.CUDA
    for e in raw:
        try:
            kind = e.activity_type()
        except Exception:
            kind = ""
        t0 = e.start_ns()
        t1 = t0 + e.duration_ns()
        if e.device_type() == CUDA:
            if e.is_user_annotation() or "annotation" in kind:
                continue
            gpu.append((t0, t1))
            if "memcpy" in kind or e.name().startswith("Memcpy"):
                memcpy_by_corr[e.correlation_id()] = e.name()
            continue
        shape0 = None
        if e.name() in _COPY_OPS:
            try:
                shape0 = list(e.shapes()[0])
            except Exception:
                pass
        cpu.append(_Ev(e.name(), kind, e.start_thread_id(), t0, t1, e.correlation_id(), shape0))
    return cpu, gpu, memcpy_by_corr


def _merge(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    iv.sort()
    out: list[list[int]] = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


class _Busy:
    def __init__(self, merged):
        self.iv = merged
        self.starts = [a for a, _ in merged]
        self.prefix = [0]
        for a, b in merged:
            self.prefix.append(self.prefix[-1] + (b - a))

    def busy(self, lo: int, hi: int) -> int:
        if hi <= lo:
            return 0
        iv, total = self.iv, 0
        i = max(0, bisect.bisect_right(self.starts, lo) - 1)
        while i < len(iv) and iv[i][0] < hi:
            a, b = iv[i]
            total += max(0, min(b, hi) - max(a, lo))
            i += 1
        return total

    def idle(self, lo: int, hi: int) -> int:
        return max(0, (hi - lo) - self.busy(lo, hi))


def _instances(cpu: list[_Ev], memcpy_by_corr: dict[int, str]) -> list[Instance]:
    by_tid: dict[int, list[_Ev]] = {}
    for e in cpu:
        by_tid.setdefault(e.tid, []).append(e)
    out: list[Instance] = []
    for tid, evs in by_tid.items():
        evs.sort(key=lambda e: (e.t0, -(e.t1 - e.t0)))
        copies = [e for e in evs if e.name.startswith("cudaMemcpy") and e.corr in memcpy_by_corr]
        copy_t0 = [e.t0 for e in copies]
        stack: list[_Ev] = []
        cur: Instance | None = None
        cur_top: _Ev | None = None
        for e in evs:
            while stack and stack[-1].t1 <= e.t0:
                stack.pop()
            if e.kind in ("cuda_runtime", "cuda_driver"):
                if e.name not in SYNC_CALLS:
                    continue
                top = next((s for s in stack if s.name.startswith("aten::")), None)
                if cur is not None and top is not None and top is cur_top:
                    cur.t1 = e.t1
                    cur.wait += e.t1 - e.t0
                    cur.calls.append(e.name)
                    continue
                cur = Instance(tid, e.t0, e.t1, e.t1 - e.t0, [e.name], [s.name for s in stack],
                               scalar_copy=any(s.name in _COPY_OPS and s.shape0 == [] for s in stack))
                if top is not None:
                    i = bisect.bisect_left(copy_t0, top.t0)
                    while i < len(copies) and copies[i].t0 < top.t1:
                        cur.memcpy.append(memcpy_by_corr[copies[i].corr])
                        i += 1
                cur_top = top
                out.append(cur)
                continue
            stack.append(e)
    out.sort(key=lambda i: i.t0)
    return out


def _match(insts: list[Instance], hits: list[Hit]) -> list[Hit]:
    """Give each instance the Python line that caused it. Returns hits that matched nothing."""
    lost: list[Hit] = []
    ends = [i.t1 for i in insts]
    for h in sorted(hits, key=lambda h: h.t_ns):
        if h.explicit:
            cands = [i for i in insts if i.hit is None and i.t0 >= h.t0_ns - 50_000 and i.t1 <= h.t_ns + 50_000]
            if cands:
                for c in cands:
                    c.hit = h
            else:
                lost.append(h)
            continue
        j = bisect.bisect_right(ends, h.t_ns + 50_000) - 1
        while j >= 0 and (insts[j].hit is not None or not any(c in WARNED_CALLS for c in insts[j].calls)):
            j -= 1
        if j >= 0:
            insts[j].hit = h
        else:
            lost.append(h)
    return lost


def _site(sites: dict, key: tuple, info, user, lib, op) -> Site:
    s = sites.get(key)
    if s is None:
        s = sites[key] = Site(kind=info.kind, title=info.title, why=info.why, fix=info.fix, level=info.level,
                              user=user, lib=lib, op=op)
    elif s.kind in _GENERIC and info.kind not in _GENERIC:
        s.kind, s.title, s.why, s.fix, s.level = info.kind, info.title, info.why, info.fix, info.level
    return s


def analyze(cap: Capture) -> Report:
    rep = Report(device=cap.device, warmup=cap.warmup, steps_seen=cap.steps_seen,
                 plain_ms=cap.plain_ms, plain_steps=cap.plain_steps, plain_s=cap.plain_s)
    if len(cap.step_ns) < 2:
        rep.note = (f"only {cap.steps_seen} step(s) ran, fewer than the {cap.warmup} warm-up steps, so nothing was "
                    "measured. Use --warmup 0, or call watch().step() in loops without a torch optimizer.")
        return rep
    # Step boundaries are CPU times. Python usually runs ahead of the GPU, so single step lengths
    # mostly show where Python waited; only the whole window (start to GPU finished) is a real time.
    lo, hi = cap.step_ns[0], cap.step_ns[-1]
    end = max(hi, cap.end_ns or hi)
    rep.steps = len(cap.step_ns) - 1
    rep.step_ms = (end - lo) / rep.steps / 1e6

    cpu, gpu, memcpy_by_corr = _events(cap.events)
    busy = _Busy(_merge(gpu))
    rep.gpu_busy = busy.busy(lo, end) / max(1, end - lo)

    insts = [i for i in _instances(cpu, memcpy_by_corr) if lo <= i.t0 <= hi]
    hits = [h for h in cap.hits if lo <= h.t_ns <= hi + 5_000_000]
    lost = _match(insts, hits)
    insts = [i for i in insts if i.hit is not None or i.wait >= NOISE_NS]

    for k, inst in enumerate(insts):
        nxt = insts[k + 1].t0 if k + 1 < len(insts) else end
        nxt = max(inst.t1, min(nxt, end))
        inst.idle_after = busy.idle(inst.t1, nxt)
        inst.saving = min(inst.wait, inst.idle_after)

    sites: dict[tuple, Site] = {}
    for inst in insts:
        h = inst.hit
        info = classify(inst.op, inst.chain, inst.memcpy, h, inst.calls, scalar_copy=inst.scalar_copy)
        user = h.user if h else None
        # one line usually holds one pattern; torch.tensor([a, b]) of GPU scalars is several reads and a copy
        key = (user.file, user.line) if user else ("?", inst.op or inst.calls[0], info.kind)
        s = _site(sites, key, info, user, h.lib if h else None, inst.op)
        s.count += 1
        s.wait_ns += inst.wait
        s.idle_ns += inst.idle_after
        s.saving_ns += inst.saving
    for h in lost:  # a warning we could not tie to the trace: still worth listing
        info = classify(None, [], [], h, [])
        key = (h.user.file, h.user.line) if h.user else ("?", "?", info.kind)
        s = _site(sites, key, info, h.user, h.lib, None)
        s.count += 1
    rep.sites = sorted(sites.values(), key=lambda s: (-s.saving_ns, -s.count))
    for s in rep.sites:
        s.steps = rep.steps
        s.step_ns = rep.step_ms * 1e6
    rep.idle_ms = (1 - rep.gpu_busy) * rep.step_ms
    return rep
