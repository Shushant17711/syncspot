"""Each case makes one kind of GPU->CPU sync at the line marked `# <-`.

syncspot must name the right kind at the right line, and must stay quiet on the
sync-free rewrites. Needs a CUDA GPU; skipped otherwise."""

import inspect
import json
import warnings

import pytest
import torch

import syncspot

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
D = "cuda"


def _busy():
    a = torch.randn(1024, 1024, device=D)
    for _ in range(4):
        a = a @ a
        a = a / a.norm()
    return a


def _marked_line(fn) -> int:
    lines, start = inspect.getsourcelines(fn)
    for i, line in enumerate(lines):
        if "# <-" in line:
            return start + i
    raise AssertionError(f"{fn.__name__} has no `# <-` marker")


def _run(fn, steps=3):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = fn.setup() if hasattr(fn, "setup") else {}
        torch.cuda.synchronize()
        with syncspot.watch() as w:
            for _ in range(steps):
                _busy()
                fn(**env)
                w.step()
    return w.report


def _setup(**make):
    def deco(fn):
        fn.setup = lambda: {k: v() for k, v in make.items()}
        return fn
    return deco


def c_item(x):
    return x.sum().item()  # <-


def c_item_accumulate(x):
    total = 0.0
    total += x.sum().item()  # <-
    return total


def c_float(x):
    return float(x.sum())  # <-


def c_if(x):
    if (x > 0).any():  # <-
        return 1
    return 0


def c_print(x):
    return f"{x.sum():.3f}"  # <-


def c_cpu(x):
    return x.cpu()  # <-


def c_tolist(x):
    return x[:3].tolist()  # <-


def c_mask_index(x):
    return x[x > 0]  # <-


def c_mask_assign(x):
    x[x > 2] = x.new_zeros(())  # <-  (a tensor value; a plain number goes through masked_fill)
    return x


def c_nonzero(x):
    return torch.nonzero(x > 0)  # <-


def c_unique(i):
    return torch.unique(i)  # <-


def c_bincount(i):
    return torch.bincount(i)  # <-


def c_repeat_interleave(i):
    return torch.repeat_interleave(i, i)  # <-


def c_tensor_from_list(x):
    return torch.tensor([1.0, 2.0, 3.0], device=D)  # <-


def c_cpu_index(x):
    return x[[1, 2, 3]]  # <-


def c_allclose(x):
    return torch.allclose(x, x)  # <-


def c_synchronize(x):
    torch.cuda.synchronize()  # <-


def c_empty_cache(x):
    torch.cuda.empty_cache()  # <-


@_setup(x=lambda: torch.randn(1000, device=D), idx=lambda: torch.tensor([1, 2, 3], device=D))
def c_scalar_assign(x, idx):
    x[idx] = 1.0  # <-


def c_size_from_gpu(x):
    n = (x > 0).sum()
    return torch.arange(n, device=D)  # <-


def c_tensor_from_gpu_list(x):
    return torch.tensor([x[0], x[1]], device=D)  # <-


@_setup(cpu=lambda: torch.randn(1000))
def c_pageable_h2d(cpu):
    return cpu.to(D)  # <-


@_setup(pin=lambda: torch.randn(1000).pin_memory())
def c_blocking_h2d(pin):
    return pin.to(D)  # <-


@_setup(p=lambda: _param())
def c_clip_grad(p):
    torch.nn.utils.clip_grad_norm_([p], 1.0, error_if_nonfinite=True)  # <-


def _param():
    p = torch.nn.Parameter(torch.randn(100, device=D))
    p.grad = torch.randn(100, device=D)
    return p


CASES = [
    (c_item, "item"), (c_item_accumulate, "item"), (c_float, "python-number"), (c_if, "python-bool"),
    (c_print, "print-tensor"), (c_cpu, "to-cpu"), (c_tolist, "to-cpu"),
    (c_mask_index, "mask-index"), (c_mask_assign, "mask-assign"), (c_nonzero, "nonzero"),
    (c_unique, "unique"), (c_bincount, "bincount"), (c_repeat_interleave, "repeat-interleave"),
    (c_tensor_from_list, "tensor-from-python"), (c_cpu_index, "cpu-index"), (c_allclose, "compare-bool"),
    (c_synchronize, "synchronize"), (c_empty_cache, "empty-cache"),
    (c_scalar_assign, "scalar-assign"), (c_size_from_gpu, "size-from-gpu"),
    (c_tensor_from_gpu_list, "tensor-from-python"),
    (c_pageable_h2d, "pageable-h2d"), (c_blocking_h2d, "blocking-h2d"), (c_clip_grad, "clip-grad-check"),
]


def _default_env(fn):
    if hasattr(fn, "setup"):
        return fn
    if "i" in inspect.signature(fn).parameters:
        fn.setup = lambda: {"i": torch.randint(1, 4, (100,), device=D)}
    else:
        fn.setup = lambda: {"x": torch.randn(1000, device=D)}
    return fn


@pytest.mark.parametrize("fn,kind", CASES, ids=[c[0].__name__[2:] for c in CASES])
def test_finds_sync_at_line(fn, kind):
    rep = _run(_default_env(fn))
    line = _marked_line(fn)
    found = [(s.kind, s.user.line if s.user else None) for s in rep.sites]
    here = [s for s in rep.sites if s.user and s.user.file == __file__ and s.user.line == line]
    assert here, f"nothing reported at line {line}; got {found}"
    assert here[0].kind == kind, f"line {line}: expected {kind}, got {here[0].kind}"
    assert here[0].count >= 3 and here[0].count % 3 == 0, f"expected the same syncs every step, got {here[0].count}"
    assert here[0].fix


# ---- the rewrites suggested by the fixes must be sync-free --------------------------------------

def n_item_on_gpu(x):
    return x.sum().detach()


def n_where(x):
    return torch.where(x > 0, x, 0)


def n_mask_assign_number(x):
    x[x > 2] = 0.0
    return x


@_setup(x=lambda: torch.randn(1000, device=D), idx=lambda: torch.tensor([1, 2, 3], device=D))
def n_index_fill(x, idx):
    return x.index_fill_(0, idx, 1.0)


def n_stack(x):
    return torch.stack([x[0], x[1]])


def n_masked_fill(x):
    return x.masked_fill_(x > 2, 0)


def n_repeat_interleave_sized(i):
    return torch.repeat_interleave(i, torch.ones_like(i), output_size=100)


@_setup(pin=lambda: torch.randn(1000).pin_memory())
def n_pinned_non_blocking(pin):
    return pin.to(D, non_blocking=True)


@_setup(x=lambda: torch.randn(1000, device=D), idx=lambda: torch.tensor([1, 2, 3], device=D))
def n_gpu_index(x, idx):
    return x[idx]


def n_max(x):
    return x.max()


@_setup(p=lambda: _param())
def n_clip_grad(p):
    torch.nn.utils.clip_grad_norm_([p], 1.0)


QUIET = [n_item_on_gpu, n_where, n_index_fill, n_stack, n_mask_assign_number, n_masked_fill, n_repeat_interleave_sized, n_pinned_non_blocking,
         n_gpu_index, n_max, n_clip_grad]


@pytest.mark.parametrize("fn", QUIET, ids=[f.__name__[2:] for f in QUIET])
def test_sync_free_code_is_quiet(fn):
    rep = _run(_default_env(fn))
    mine = [s for s in rep.sites if s.user and s.user.file == __file__]
    assert not mine, [(s.kind, s.where()) for s in mine]


# ---- report and cost ------------------------------------------------------------------------------

def test_cost_is_measured():
    x = torch.randn(1000, device=D)
    torch.cuda.synchronize()
    with syncspot.watch() as w:
        for _ in range(5):
            _busy()
            x.sum().item()
            w.step()
    s = [s for s in w.report.sites if s.kind == "item"][0]
    assert s.wait_ns / s.count > 0.2e6, "Python should wait for the queued matmuls"
    assert s.saving_ms > 0
    assert 0 < w.report.step_ms
    text = str(w.report)
    assert "test_patterns.py" in text and ".item()" in text


def test_json_report():
    import json
    x = torch.randn(1000, device=D)
    with syncspot.watch() as w:
        for _ in range(2):
            x.sum().item()
            w.step()
    d = json.loads(w.report.to_json())
    assert d["steps"] == 2
    assert d["sites"][0]["kind"] == "item"
    assert d["sites"][0]["where"]["line"] > 0


def test_optimizer_steps_are_counted():
    m = torch.nn.Linear(64, 64).to(D)
    opt = torch.optim.SGD(m.parameters(), 0.1)
    x = torch.randn(32, 64, device=D)
    with syncspot.watch() as w:
        for _ in range(4):
            loss = m(x).square().mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
            loss.item()
    assert w.report.steps == 4


def test_warmup_steps_are_skipped():
    x = torch.randn(1000, device=D)
    with syncspot.watch(warmup=2, steps=2) as w:
        for i in range(6):
            if i < 2:
                torch.cuda.synchronize()  # only during warm-up
            x.sum().item()
            w.step()
    kinds = {s.kind for s in w.report.sites}
    assert "synchronize" not in kinds
    assert w.report.steps == 2


def test_no_syncs_no_sites():
    x = torch.randn(1000, device=D)
    with syncspot.watch() as w:
        for _ in range(3):
            _busy()
            x.mul_(1.0)
            w.step()
    assert not [s for s in w.report.sites if s.user and s.user.file == __file__]


def test_warnings_state_restored():
    before = warnings.showwarning, warnings.filters[:]
    with syncspot.watch() as w:
        torch.randn(10, device=D).sum().item()
        w.step()
    assert warnings.showwarning is before[0]
    assert warnings.filters == before[1]
    assert torch.cuda.get_sync_debug_mode() == 0


# ---- plain timing after the profiled steps --------------------------------------------------

def test_plain_timing_after_profile():
    s = syncspot.Session(warmup=1, steps=3, plain_steps=5)
    s.start()
    x = torch.randn(1000, device=D)
    for _ in range(1 + 3 + 2 + 5):
        _busy()
        x.sum().item()
        s.step()
    rep = s.stop()
    assert rep.steps == 3
    assert rep.plain_steps == 5 and rep.plain_ms > 0
    assert "without the profiler" in str(rep)
    assert json.loads(rep.to_json())["plain_ms"] > 0
    assert torch.cuda.get_sync_debug_mode() == 0


def test_plain_timing_cut_short_is_kept():
    s = syncspot.Session(warmup=0, steps=2, plain_steps=50)
    s.start()
    for _ in range(2 + 2 + 3):
        _busy()
        s.step()
    rep = s.stop()
    assert rep.plain_steps == 3 and rep.plain_ms > 0
    assert "ended after" in str(rep)


def test_no_plain_timing_by_default():
    with syncspot.watch() as w:
        for _ in range(3):
            _busy()
            w.step()
    assert w.report.plain_ms == 0 and "without the profiler" not in str(w.report)
