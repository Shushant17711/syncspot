# syncspot

Your training loop runs, but the GPU keeps waiting for Python. Somewhere a `.item()`, a boolean
mask, a `.tolist()` or a `torch.tensor([...], device="cuda")` makes Python stop until the GPU has
finished all its queued work, and then the GPU sits idle while Python catches up. Nothing errors;
training is just slower than it should be.

syncspot runs a few steps of your script and tells you **which line** made the GPU wait, **how
often** per step, **what it cost**, **why** it syncs and **how to rewrite it**.

```
$ syncspot run train.py
syncspot: measured 10 steps on NVIDIA GeForce RTX 4060 Laptop GPU (after 3 warm-up steps)
  step time 3.7 ms on average, GPU busy 77% of the time
  without the profiler: 3.7 ms/step over 271 steps (profiled steps took +1%)
  3.0 syncs per step at 2 line(s); removing them could save up to 0.2 ms per step (4%)
  (an upper bound: the profiler slows each step, which makes syncs look costlier; time the fix to know)

[1] up to 0.1 ms/step (4%)   train.py:15
      loss = F.cross_entropy(logits[mask], y[mask])
    what: selecting with a boolean mask: x[mask], 2x per step
    cost: each time, Python waited 0.78 ms for the GPU, then the GPU sat idle 0.22 ms
    why: the result size depends on how many entries are True, and only the GPU knows, so Python
         has to wait until the GPU has finished every kernel queued before it.
    fix: keep the shape fixed: torch.where(mask, x, 0) or x * mask, and divide by mask.sum() for
         a mean. If you know an upper bound, torch.nonzero_static(mask, size=K)
```

Then apply the fix and check whether it actually got faster:

```
$ syncspot compare train_old.py train.py
syncspot compare: 5 alternating runs each, no profiler
  before  3.33 ms/step   train_old.py
  after   3.09 ms/step   train.py
  after is 7.6% faster (rounds ranged +0.5% to +8.4%)
  every round was faster: the speedup is real
```

## Install

You need Python 3.10+, PyTorch 2.1+ and a CUDA GPU. It installs from GitHub:

```bash
pip install git+https://github.com/Shushant17711/syncspot
```

From a clone, for development:

```bash
git clone https://github.com/Shushant17711/syncspot && cd syncspot
pip install -e ".[test]" && pytest tests
```

## Use it

On a script, with no code changes. It skips 3 warm-up optimizer steps, records the next 10 with
the PyTorch profiler, times at least 20 more steps (and at least 1 s) without the profiler, prints
the report and stops the script:

```bash
syncspot run train.py --lr 3e-4         # your script's own arguments go after it
syncspot run --warmup 5 --steps 20 train.py
syncspot run --json - train.py          # JSON report on stdout
syncspot run -m mypackage.train         # like python -m
```

Steps are counted at each `optimizer.step()`. Running the same script with the same arguments
again also prints the change from the last run.

To measure a fix, keep a copy of the old version and compare the two. Both are timed without the
profiler, alternating which one runs first, so changes in GPU clock speed hit both alike:

```bash
syncspot compare before.py after.py              # 5 rounds each
syncspot compare --runs 9 before.py after.py -- --batch-size 64   # args after -- go to both
```

Exit codes: `run` gives 0 if nothing is worth fixing and 1 if syncs were found; `compare` gives
0 if every round was faster and 1 otherwise; both give 2 if the script failed or there is no GPU.

Or around a block of code, for example in a test (call `w.step()` yourself in loops without a
torch optimizer):

```python
import syncspot

with syncspot.watch(warmup=2, steps=10) as w:
    for step in range(20):
        loss = loss_fn(model(x), y)
        loss.backward(); opt.step(); opt.zero_grad()
print(w.report)
assert not w.report.major
```

## What it finds

| Kind | Example |
|---|---|
| `item` | `.item()` every step, or accumulating `total += loss.item()` |
| `to-cpu` | `.tolist()`, `.cpu()`, `.numpy()` on a GPU tensor |
| `print-tensor` | `print(t)`, f-strings of GPU tensors |
| `python-bool`, `python-number` | `if (x > 0).any():`, `float(t)`, `range(n_gpu)` |
| `mask-index`, `mask-assign` | `x[mask]`, `x[mask] = v` |
| `nonzero`, `unique`, `bincount` | output size depends on the data |
| `repeat-interleave` | `repeat_interleave` without `output_size` |
| `size-from-gpu` | `torch.arange(n)` where `n` is a GPU value |
| `tensor-from-python` | `torch.tensor([a, b], device="cuda")` of GPU scalars or Python lists |
| `cpu-index`, `scalar-assign` | `x[[1, 2, 3]]`, `x[idx] = 1.0` |
| `pageable-h2d`, `blocking-h2d` | `.to("cuda")` from unpinned memory, or pinned without `non_blocking` |
| `compare-bool` | `torch.equal`, `torch.allclose` |
| `clip-grad-check` | `clip_grad_norm_(..., error_if_nonfinite=True)` |
| `synchronize`, `empty-cache`, `event-synchronize` | explicit calls in the loop |
| `allocator-free`, `grad-scaler` | listed as expected: part of a torch feature, or near out-of-memory |

Each finding comes with a rewrite. The tests run every suggested rewrite under syncspot and
check that it really is sync-free.

## How it works

PyTorch's `torch.cuda.set_sync_debug_mode("warn")` warns when Python waits for the GPU, but it
names no line, gives no timing, and misses explicit `synchronize()`, events and allocator frees.
syncspot turns that warning on and also wraps those calls, then records the steps with the
PyTorch profiler. Each blocking CUDA call in the trace (`cudaStreamSynchronize`,
`cudaDeviceSynchronize`, a blocking `cudaMemcpy`, ...) is matched to the Python line that caused
it, which gives how long Python waited and how long the GPU then sat idle. The torch op around
the sync (`aten::nonzero`, `aten::item`, a pageable copy, ...) decides which pattern it is.

## Tested on real patterns

`benchmarks/real/` has 13 small training scripts, each with a sync pattern from a public fix
(torchtitan, diffusers, transformers, vLLM, Megatron-LM, pytorch) or a common training-loop
habit. Each has a fixed version (`f*.py`).

```bash
cd benchmarks/real && python score.py $(which syncspot)
```

| Case | Source | Kind | Found at the right line | Fixed version clean |
|---|---|---|---|---|
| r01 | pytorch/torchtitan#2440 | `repeat_interleave` without `output_size` | yes | yes |
| r02 | huggingface/diffusers#13564 | timesteps built from a Python list | yes | yes |
| r03 | huggingface/diffusers#13356 | `torch.tensor([gpu scalars])` | yes | yes |
| r04 | huggingface/transformers#42422 | `arange` of a GPU length | yes | yes |
| r05 | vllm-project/vllm#61132 | `.item()` per expert | yes | yes |
| r06 | NVIDIA/Megatron-LM#7528 | token count with `.item()` | yes | yes |
| r07 | vllm-project/vllm#51540 | `cu_seqlens.tolist()` | yes | yes |
| r08 | vllm-project/vllm#42574 | `.cpu().numpy()` every step | yes | yes |
| r09 | pytorch/pytorch#198811 | `x[gpu_idx] = 1.0` | yes | yes |
| r10 | common | loss over a boolean mask | yes | yes |
| r11 | common | `clip_grad_norm_(error_if_nonfinite=True)` | yes | yes |
| r12 | common | `loss.item()` every step | yes | yes |
| r13 | common | pageable batch copy | yes | yes |

Result: 13 of 13 found at the right line, 13 of 13 fixed versions report nothing worth fixing.
No false alarms on karpathy/nanoGPT with and without `torch.compile` (the one `.item()` there runs
every 10 steps and is listed as small).

**How much faster did the fixes make these scripts?** Mostly not by a measurable amount. With
`syncspot compare` (5 alternating rounds, 600 steps each, RTX 4060 laptop), only r10 was faster in
every round (+7.6%). The others were within the noise of the machine. These scripts keep the GPU
busy, so a sync has little idle time to waste. The large wins in the public PRs mostly came from
inference and decoding, which spend more time launching small operations. That is why syncspot
reports savings as "up to", and why `compare` exists: the timing of the fix is the real number.

## Limits

* Needs a CUDA GPU. Tested with PyTorch 2.14 / CUDA 13.0 on an RTX 4060 laptop; the unit tests
  that need no GPU also run on CPU-only PyTorch 2.15 in CI.
* The cost estimate is an upper bound. The profiler often slows each step (by up to about a third in our runs),
  which makes syncs look costlier than they are. Use `syncspot compare` to measure.
* Steps are counted at `optimizer.step()`. Loops without a torch optimizer need `watch()` and
  `w.step()`; `compare` cannot time them yet.
* Under `torch.compile`, syncs inside compiled graphs show as the compiled call, not your line.
* It only sees what runs during the steps it watches. A branch that runs every 100 steps is not
  seen.
* Not tested with DDP/FSDP or several GPUs. Under `torchrun` only rank 0 prints.
* Short scripts give noisy timings; the report warns when fewer than about 1 s was timed.

## Related tools

* [silentbug](https://github.com/Shushant17711/silentbug) finds silent correctness bugs
  (broadcasting, parameters that never learn). [nantrace](https://github.com/Optimus2007/nantrace)
  finds where NaN and Inf start. syncspot is about speed.
* [TraceLens](https://github.com/AMD-AGI/TraceLens) (`IdleTimeAnalyser`, since PR #620) ties GPU
  idle gaps to the sync that caused them, from a profiler trace you record. syncspot runs your
  script itself with no code changes, names the pattern with a rewrite, and times the fix.
* `torch.cuda.set_sync_debug_mode("warn")` is what syncspot builds on; NVIDIA Nsight Systems shows
  syncs and Python backtraces for the whole timeline.

## License

MIT. See [LICENSE](LICENSE).
