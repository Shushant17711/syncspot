"""Name each sync in plain words and suggest a rewrite that removes it."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Info:
    kind: str
    title: str
    why: str
    fix: str
    level: str = "sync"  # "sync": your code can avoid it; "expected": part of a torch feature you use


_WAIT = "Python has to wait until the GPU has finished every kernel queued before it"


def _has(chain, *names) -> bool:
    return any(n in chain for n in names)


def classify(op, chain, memcpy, hit, calls, scalar_copy: bool = False) -> Info:
    code = (hit.user.code if hit and hit.user else "") or ""
    tf = hit.torch_fn if hit else None
    tfile, tfunc = tf if tf else ("", "")
    explicit = hit.explicit if hit else None
    h2d = [m for m in memcpy if "HtoD" in m]
    d2h = [m for m in memcpy if "DtoH" in m]

    if explicit == "synchronize":
        return Info("synchronize", "torch.cuda.synchronize()",
                    "it waits for all GPU work on purpose. In a training loop this throws away the head start "
                    "Python normally has over the GPU.",
                    "remove it; if it is there for timing, time with torch.cuda.Event and synchronize once at the end")
    if explicit == "empty_cache":
        return Info("empty-cache", "torch.cuda.empty_cache()",
                    "it returns cached GPU memory to the driver, which waits for the GPU, and the memory then has "
                    "to be allocated again on the next step.",
                    "remove it from the loop; it does not give your own program more memory")
    if explicit == "event.synchronize":
        return Info("event-synchronize", "Event.synchronize()",
                    "Python waits until the GPU reaches the event.",
                    "check the event later (event.query()) or only when you need the result")
    if "amp" in tfile and "grad_scaler" in tfile:
        return Info("grad-scaler", "GradScaler checks the gradients for inf/NaN",
                    "GradScaler.step() reads a flag from the GPU to decide whether to skip the update.",
                    "nothing to do with fp16. If your GPU supports bf16, autocast(dtype=torch.bfloat16) needs no "
                    "GradScaler and no sync", level="expected")
    if "clip_grad" in tfile:
        return Info("clip-grad-check", "clip_grad_norm_(error_if_nonfinite=True)",
                    "checking the norm for inf/NaN reads it on the CPU every step.",
                    "drop error_if_nonfinite=True (the default is False); check the returned norm every N steps instead")
    if "_tensor_str" in tfile or tfunc in ("__repr__", "__format__", "__str__"):
        return Info("print-tensor", "printing or formatting a GPU tensor",
                    f"turning a GPU tensor into text copies it to the CPU, so {_WAIT}.",
                    "print every N steps, not every step; to accumulate a value, keep it on the GPU and "
                    "format it only when you print")
    if _has(chain, "aten::nonzero", "aten::masked_select", "aten::argwhere", "aten::nonzero_numpy"):
        if _has(chain, "aten::index_put_", "aten::index_put", "aten::_index_put_impl_"):
            return Info("mask-assign", "assigning through a boolean mask: x[mask] = v",
                        f"the mask is turned into a list of indices first, whose length lives on the GPU, so {_WAIT}.",
                        "x.masked_fill_(mask, v), or x = torch.where(mask, v, x). "
                        "Assigning a plain Python number (x[mask] = 0.0) does not sync")
        if _has(chain, "aten::index", "aten::masked_select"):
            return Info("mask-index", "selecting with a boolean mask: x[mask]",
                        f"the result size depends on how many entries are True, and only the GPU knows, so {_WAIT}.",
                        "keep the shape fixed: torch.where(mask, x, 0) or x * mask, and divide by mask.sum() for a mean. "
                        "If you know an upper bound, torch.nonzero_static(mask, size=K)")
        return Info("nonzero", "torch.nonzero / argwhere / where(cond)",
                    f"the output size depends on the data, so {_WAIT}.",
                    "use torch.where(cond, a, b) with three arguments, or torch.nonzero_static(x, size=K)")
    if _has(chain, "aten::_unique2", "aten::unique_dim", "aten::unique_consecutive", "aten::_unique", "aten::unique"):
        return Info("unique", "torch.unique",
                    f"the number of distinct values is only known on the GPU, so {_WAIT}.",
                    "if values lie in a known range [0, K), use a fixed-size count: "
                    "torch.zeros(K).scatter_add_(0, x, ones) or one_hot(x, K).sum(0)")
    if _has(chain, "aten::bincount", "aten::histc"):
        return Info("bincount", "torch.bincount / histc",
                    f"the output size (or range) is read from the GPU first, so {_WAIT}.",
                    "with K known bins: torch.zeros(K, device=x.device).scatter_add_(0, x, torch.ones_like(x, dtype=...))")
    if _has(chain, "aten::repeat_interleave"):
        return Info("repeat-interleave", "repeat_interleave without output_size",
                    f"the total length is the sum of the repeats, read from the GPU, so {_WAIT}.",
                    "pass output_size= (the total length, if you know it), or build the result with a fixed shape")
    if _has(chain, "aten::allclose", "aten::equal"):
        return Info("compare-bool", "torch.allclose / torch.equal",
                    f"they return a Python bool, so {_WAIT}.",
                    "keep the check off the hot path (every N steps), or keep the result as a tensor")
    if re.search(r"\b(torch\.)?(tensor|as_tensor)\(", code) and (h2d or _has(chain, "aten::item", "aten::_local_scalar_dense")):
        return Info("tensor-from-python", "building a GPU tensor from Python numbers or a list",
                    f"torch.tensor(..., device='cuda') copies from normal CPU memory and waits for the copy, and "
                    f"every GPU value in the list is read back first, so {_WAIT}.",
                    "create it once before the loop, or build it on the GPU (torch.full, torch.arange, "
                    "torch.stack of GPU tensors)")
    if h2d and scalar_copy and _has(chain, "aten::index_put_", "aten::index_put", "aten::_index_put_impl_"):
        return Info("scalar-assign", "assigning a Python number through a GPU index: x[idx] = 1.0",
                    f"the number is first copied to the GPU from normal memory, and that copy waits, so {_WAIT}.",
                    "x.index_fill_(0, idx, 1.0), or assign a GPU value: x[idx] = torch.ones((), device=x.device)")
    if h2d:
        pinned = all("Pinned" in m for m in h2d)
        if re.search(r"\b(torch\.)?(tensor|as_tensor|Tensor|from_numpy)\(", code):
            return Info("tensor-from-python", "building a GPU tensor from Python numbers or a list",
                        f"torch.tensor(..., device='cuda') copies from normal CPU memory and waits for the copy, so {_WAIT}.",
                        "create it once before the loop, or build it on the GPU (torch.full, torch.arange, torch.stack "
                        "of GPU tensors)")
        explicit_copy = re.search(r"\.(to|cuda|copy_)\(", code)
        if _has(chain, "aten::index", "aten::index_put_", "aten::index_put", "aten::_index_put_impl_") or (
                not explicit_copy and "[" in code):  # the index is copied before aten::index starts
            return Info("cpu-index", "indexing with a Python list, tuple or CPU tensor",
                        f"the index is copied to the GPU first, and that copy waits, so {_WAIT}.",
                        "make the index a GPU tensor once, before the loop: idx = torch.tensor([...], device='cuda')")
        if pinned:
            return Info("blocking-h2d", "copy to the GPU without non_blocking=True",
                        f"the source is pinned, but the copy still waits because it is blocking, so {_WAIT}.",
                        "x.to(device, non_blocking=True)")
        return Info("pageable-h2d", "copying a batch to the GPU from normal (pageable) memory",
                    f"a copy from pageable memory waits for the GPU, so {_WAIT}.",
                    "DataLoader(..., pin_memory=True) and x.to(device, non_blocking=True)")
    if _has(chain, "aten::is_nonzero"):
        return Info("python-bool", "Python `if`/`while`/`assert`/`and` on a GPU tensor",
                    f"Python needs a real True/False, so {_WAIT}.",
                    "keep the decision on the GPU (torch.where, multiply by a mask), or check it every N steps")
    if (_has(chain, "aten::item", "aten::_local_scalar_dense") and not tf and ".item()" not in code
            and re.search(r"\b(arange|zeros|ones|empty|full|randn|rand|randint|linspace|range|repeat|expand|view|reshape)\(", code)):
        return Info("size-from-gpu", "a size or length taken from a GPU value",
                    f"a shape must be a Python number, so torch reads the GPU value first, and {_WAIT}.",
                    "take the size from shapes the CPU already knows (x.shape[1], len(batch)), or use a fixed "
                    "maximum size and a mask")
    if _has(chain, "aten::item", "aten::_local_scalar_dense"):
        if ".item()" in code:
            if re.search(r"\+=|append\(|(?<![.\w])sum\(", code):
                return Info("item", ".item() to accumulate a value",
                            f".item() copies one number to the CPU, so {_WAIT}.",
                            "accumulate on the GPU (total += loss.detach()) and call .item() once, when you log")
            return Info("item", ".item()",
                        f".item() copies one number to the CPU, so {_WAIT}.",
                        "call it only on the steps where you log (every N steps), or keep the value as a tensor")
        if re.search(r"\b(float|int|round|range|bool)\(", code):
            return Info("python-number", "a Python number from a GPU tensor (float()/int()/range())",
                        f"Python needs the actual value, so {_WAIT}.",
                        "keep it as a tensor; if it is a size or a count, compute it on the CPU instead")
        if tf:
            return Info("item", f"a value read on the CPU inside torch ({tfunc})",
                        f"torch's {tfunc} reads a GPU value as a Python number, so {_WAIT}.",
                        "see if that call has an option that avoids the check, or call it less often")
        return Info("item", "a GPU value read as a Python number",
                    f"it copies one number to the CPU, so {_WAIT}.",
                    "keep the value as a tensor, or read it only every N steps")
    if d2h:
        if ".tolist()" in code:
            return Info("to-cpu", ".tolist()", f"it copies the tensor to the CPU, so {_WAIT}.",
                        "collect results on the GPU and convert once at the end (or every N steps)")
        return Info("to-cpu", "copying a tensor to the CPU (.cpu() / .numpy() / .to('cpu'))",
                    f"the copy needs the finished values, so {_WAIT}.",
                    "do it once at the end or every N steps; for overlap, copy with non_blocking=True into pinned "
                    "memory and wait on a CUDA event before reading it")
    if any(c in ("cudaFree", "cuMemFree", "cuMemFree_v2", "cudaFreeHost") for c in calls) and not hit:
        return Info("allocator-free", "the CUDA memory allocator freed cached memory",
                    "this happens near out-of-memory: freeing GPU memory waits for the GPU.",
                    "lower peak memory, or set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", level="expected")
    if any("Optimizer.step" in c for c in chain):
        return Info("optimizer", "a sync inside optimizer.step()",
                    f"the optimizer reads a value on the CPU, so {_WAIT}.",
                    "use the optimizer's capturable=True / fused=True options if it has them")
    return Info("other", f"a sync in {op or (calls[0] if calls else 'an unknown op')}",
                f"{_WAIT}.", "check whether this value is needed on the CPU every step")
