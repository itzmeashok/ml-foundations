from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch


# ── Config ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Config:
    n: int = 4096
    iters: int = 50
    warmup: int = 5


CFG = Config()


# ── Helpers ─────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def timeit(fn, iters: int, warmup: int, device: torch.device) -> float:
    """Return mean ms/iter, with warmup and device sync."""
    for _ in range(warmup):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        fn()
    if device.type == "mps":
        torch.mps.synchronize()
    return (time.perf_counter_ns() - t0) / iters / 1e6


# ── Sections ────────────────────────────────────────────────────────────

def show_shapes(device: torch.device) -> None:
    a = torch.randn(2, 3, 4, device=device)
    print(f"shape:   {a.shape}")
    print(f"ndim:    {a.ndim}")
    print(f"numel:   {a.numel()}")
    print(f"view:    {a.view(6, 4).shape}")
    print(f"permute: {a.permute(2, 0, 1).shape}")


def show_dtypes(device: torch.device) -> None:
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int64):
        t = torch.zeros(2, dtype=dt, device=device)
        print(f"  {str(dt):22s}  itemsize={t.element_size()} B")


def show_broadcasting(device: torch.device) -> None:
    x = torch.randn(4, 1, device=device)
    y = torch.randn(1, 5, device=device)
    z = x + y
    print(f"  {x.shape} + {y.shape} → {z.shape}")


def show_indexing(device: torch.device) -> None:
    m = torch.arange(20, device=device).reshape(4, 5)
    print(f"  m[1, 3]    = {m[1, 3].item()}")
    print(f"  m[:, 0]    = {m[:, 0].tolist()}")
    print(f"  m[1:3, 2:] =\n{m[1:3, 2:]}")
    print(f"  m[m > 10]  = {m[m > 10].tolist()}")


def benchmark_matmul(device: torch.device) -> None:
    n, iters, warmup = CFG.n, CFG.iters, CFG.warmup

    # NumPy (CPU)
    a_np = np.random.randn(n, n).astype(np.float32)
    b_np = np.random.randn(n, n).astype(np.float32)
    t_np = timeit(lambda: a_np @ b_np, iters, warmup, device)

    # Torch
    a_t = torch.randn(n, n, device=device)
    b_t = torch.randn(n, n, device=device)
    t_t = timeit(lambda: a_t @ b_t, iters, warmup, device)

    print(f"  {n}×{n} matmul ({iters} iters):")
    print(f"    NumPy (CPU)   {t_np:8.2f} ms/iter")
    print(f"    Torch ({device.type}) {t_t:8.2f} ms/iter")
    print(f"    Speedup       {t_np / t_t:.2f}×")


# ── Main ────────────────────────────────────────────────────────────────

def main() -> None:
    device = get_device()
    print(f"Device: {device}\n")

    print("Shapes")
    show_shapes(device)
    print()

    print("Dtypes")
    show_dtypes(device)
    print()

    print("Broadcasting")
    show_broadcasting(device)
    print()

    print("Indexing & Slicing")
    show_indexing(device)
    print()

    print("Benchmark")
    benchmark_matmul(device)


if __name__ == "__main__":
    main()
