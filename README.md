# ml-foundations

## Setup 
```bash
uv sync
```

## tensors
Pytorch fundamentals smoke test and CPU vs. MPS benchmark

### Run
```bash
uv run tensors
```

#### Example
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

### What it does
|Section|Covers|
|---|---|
|Shapes|`shape`, `ndim`, `numel`, `view`, `permute`|
|Dtypes|float32, float16, bfloat16, int64 sizes|
|Broadcasting|(4,1) + (1,5) -> (4,5)|
|Indexing & sticking| element access, slices, broken masks|
|Benckmark|4096*4096 matmul: NumPy (CPU) vs Torch (MPS)

### Benchmark
On a Mac Air (M-series), MPS is ~2.3× faster than NumPy for a 4096×4096 matmul because the GPU's parallel compute cores handle the ~137 billion multiply-adds concurrently, while NumPy is limited to the CPU's cores.


## Linear Regression
Raw PyTorch linear regression — no `nn.Module`, no `torch.optim`.

### Run
```bash
uv run linear_regression
```

### What it does
|Section|Details|
|---|---|
|Data|1000 points from y = 3x + 2 + N(0, 0.5²)|
|Model|y_pred = w *x + b (raw tensors, requires_grad=True) |
|Loss|MSE(.mean())
|Optimizer|Manual gradient descent (w -= lr * w.grad)|
|Loop|200 epochs. full-batch. logs every 20|

### Key concepts exercised 
- Autograd — loss.backward() fills .grad via chain rule 
- torch.no_grad() — wraps the in-place parameter update .
- grad.zero_() — resets accumulated gradients each step 
- Leaf vs. non-leaf tensors — why requires_grad=True must be set at creation 

### Expected output 
Converges to `w ≈ 3.0, b ≈ 2.0, loss ≈ 0.25` (= `noise_std²`). 

```bash
Data: 1000 points, true w=3.0, b=2.0 
epoch  20  loss 0.2512  w 2.9841  b 1.9873 
... 
epoch 200  loss 0.2480  w 3.0000  b 2.0000 
```

### Why no nn.Linear / torch.optim? 
`nn.Linear` is `x @ W.T` + b under the hood. `torch.optim.SGD` is `param -= lr * param.grad`. This script does both by hand to expose the 5-line training loop that every PyTorch model is built on: 
`forward → loss → backward → update → zero_grad`

