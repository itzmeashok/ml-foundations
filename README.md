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
|Indexing & slicing| element access, slices, broken masks|
|Benchmark|4096*4096 matmul: NumPy (CPU) vs Torch (MPS)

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

## Logistic Regression
Raw PyTorch logistic regression — no `nn.Module`, no `torch.optim`.

## Run
```bash
uv run logistic-regression
```
### What it does
|Section|Covers|
|---|---|
|Data| 1000 points (500 per class), 2-D Gaussian blobs as (-2,-2) and (+2,+2)|
|Model|`p = sigmoid(x @ w + b)` - raw tensors, `requires_grad=True`|
|Loss|BCE(manual, clamped)|
|Optimizer|Manual gradient descent inside `torch.no_grad()`|
|Loop|300 epochs, full-batch, logs every 30|

### Results
Ran on `torch.device('mps')`
Final accuracy: 99.6% (996/1000 correct)
```
uv run logistic-regression
Device: mps

Data: 1000 points, 2 features, 2 classes

  epoch  30  loss 0.0813  acc 0.996  w [+0.970, +0.579]  b -0.127
  epoch  60  loss 0.0508  acc 0.996  w [+1.159, +0.801]  b -0.104
  epoch  90  loss 0.0394  acc 0.996  w [+1.277, +0.939]  b -0.090
  epoch 120  loss 0.0333  acc 0.996  w [+1.365, +1.041]  b -0.079
  epoch 150  loss 0.0294  acc 0.996  w [+1.435, +1.122]  b -0.070
  epoch 180  loss 0.0266  acc 0.996  w [+1.495, +1.189]  b -0.063
  epoch 210  loss 0.0246  acc 0.996  w [+1.546, +1.248]  b -0.057
  epoch 240  loss 0.0230  acc 0.996  w [+1.592, +1.299]  b -0.052
  epoch 270  loss 0.0217  acc 0.996  w [+1.633, +1.345]  b -0.048
  epoch 300  loss 0.0206  acc 0.996  w [+1.670, +1.386]  b -0.044

Final: w=[+1.6701, +1.3865], b=-0.0435
Decision boundary: 1.670·x₁ + 1.386·x₂ + -0.044 = 0
```
The boundary is approximately `x1 + x2 ≈ 0` — the line that separates the two blobs symmetrically.

Loss Curve:
> uv run python -m tensors.plot_loss

![](./loss_curve.png)
Loss decays monotonically; accuracy plateaus at 99.6% by epoch 30 (the 4 misclassified points are in the overlap region between the two Gaussians).

### Key concepts exercised
- Sigmoid — numerically stable (branch on sign of `z`)
- BCE loss — manual, with clamp to avoid `log(0)`
- Gradient simplification — `∂L/∂z = p − y` (sigmoid derivative cancels the log)
- `torch.no_grad()` — wraps the in-place parameter update
- `.grad.zero_()` — resets accumulated gradients each step

## Fashion-MNIST MLP

Single hidden layer MLP on [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (10 clothing categories, 28×28 grayscale images).

### Architecture
784 (flattened image) → 128 (ReLU) → 10 (logits)
No softmax — `CrossEntropyLoss` handles it internally.

## Run
```bash
uv run python -m tensors.fashion_mnist_mlp
```

### Output (3 epochs, Adam @ 1e-3, batch 64):
```bash
uv run python -m tensors.fashion_mnist_mlp
epoch 1  train_loss 0.4618  train_acc 0.8341  test_loss 0.3973  test_acc 0.8529
epoch 2  train_loss 0.3499  train_acc 0.8731  test_loss 0.3669  test_acc 0.8683
epoch 3  train_loss 0.3138  train_acc 0.8831  test_loss 0.3721  test_acc 0.8633
  plot saved → fashion_minst_loss_curve.png
```

#### Loss Curve Plot
![](./fashion_minst_loss_curve.png)