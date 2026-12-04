# ml-foundations

## tensors
Pytorch fundamentals smoke test and CPU vs. MPS benchmark

## Setup 
```bash
uv sync
```

## Run
```bash
uv run tensors
```

### Example
```bash
% uv run tensors
Device: mps

Shapes
shape:   torch.Size([2, 3, 4])
ndim:    3
numel:   24
view:    torch.Size([6, 4])
permute: torch.Size([4, 2, 3])

Dtypes
  torch.float32           itemsize=4 B
  torch.float16           itemsize=2 B
  torch.bfloat16          itemsize=2 B
  torch.int64             itemsize=8 B

Broadcasting
  torch.Size([4, 1]) + torch.Size([1, 5]) → torch.Size([4, 5])

Indexing & Slicing
  m[1, 3]    = 8
  m[:, 0]    = [0, 5, 10, 15]
  m[1:3, 2:] =
tensor([[ 7,  8,  9],
        [12, 13, 14]], device='mps:0')
  m[m > 10]  = [11, 12, 13, 14, 15, 16, 17, 18, 19]

Benchmark
  4096×4096 matmul (50 iters):
    NumPy (CPU)     132.75 ms/iter
    Torch (mps)    57.02 ms/iter
    Speedup       2.33×
```

## What it does
|Section|Covers|
|---|---|
|Shapes|`shape`, `ndim`, `numel`, `view`, `permute`|
|Dtypes|float32, float16, bfloat16, int64 sizes|
|Broadcasting|(4,1) + (1,5) -> (4,5)|
|Indexing & sticking| element access, slices, broken masks|
|Benckmark|4096*4096 matmul: NumPy (CPU) vs Torch (MPS)

## Benchmark
On a Mac Air (M-series), MPS is ~2.3× faster than NumPy for a 4096×4096 matmul because the GPU's parallel compute cores handle the ~137 billion multiply-adds concurrently, while NumPy is limited to the CPU's cores.
