"""GPU safety for long unattended runs: cap memory, avoid fragmentation, survive out-of-memory.

  limit_gpu(0.85)        call at the start of a script: this process may use at most 85% of VRAM, and the
                         allocator uses expandable segments (less fragmentation over hours of runs)
  safe_call(fn, ...)     run fn; on CUDA out-of-memory free the cache and retry once; if it fails again,
                         return None instead of crashing (the caller records the value as missing)
"""
from __future__ import annotations

import gc
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402


def limit_gpu(fraction: float = 0.85) -> None:
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safe_call(fn, *args, retries: int = 1, **kwargs):
    for attempt in range(retries + 1):
        try:
            return fn(*args, **kwargs)
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower() and not isinstance(e, torch.OutOfMemoryError):
                raise
            free_gpu()
            print(f"  [gpu] out of memory (attempt {attempt + 1}); {'retrying' if attempt < retries else 'skipping'}",
                  flush=True)
    return None
