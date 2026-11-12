# Changelog

## v0.1.0 (2026-11-12)

First release.

**`syncspot run train.py`**

- Runs your training script with no code changes, skips 3 warm-up optimizer steps, records 10 steps
  with the PyTorch profiler and prints each line that made the GPU wait for Python: how often per
  step, how long Python waited, how long the GPU then sat idle, why it syncs and how to rewrite it.
- Catches the syncs `torch.cuda.set_sync_debug_mode` warns about, and also explicit
  `torch.cuda.synchronize()`, `empty_cache()`, `Event.synchronize()` and caching-allocator frees.
- Names 20+ patterns: `.item()`, `.tolist()`, `.cpu()`, `print(tensor)`, `if tensor:`, boolean
  masks, `nonzero`, `unique`, `bincount`, `repeat_interleave` without `output_size`,
  `torch.tensor([gpu scalars])`, Python-list indexing, `x[idx] = 1.0`, sizes read from the GPU,
  pageable and blocking host-to-device copies, `clip_grad_norm_(error_if_nonfinite=True)` and more.
  Syncs that belong to a torch feature (such as `GradScaler`) are listed separately as expected.
- After profiling, times more steps without the profiler, and compares with the last run of the
  same script and arguments, so you can apply a fix and see the step time change.
- `with syncspot.watch() as w:` for use inside code and tests; `--json` output.

**`syncspot compare before.py after.py`**

- Times both versions without the profiler in alternating rounds and reports the median step
  time, the speedup, and whether every round agreed (a real speedup) or not (noise).

**Tested**

- 13 reproducers of sync patterns from public PRs and issues (torchtitan, diffusers, transformers,
  vLLM, Megatron-LM, pytorch) plus common training-loop patterns, each found at the right line,
  with fixed versions that report nothing worth fixing (`benchmarks/real/`).
- No false alarms on karpathy/nanoGPT, with and without `torch.compile`.
