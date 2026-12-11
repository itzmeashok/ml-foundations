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

### Run with optimizer as adam and regularization None
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer adam --regularization none
epoch 1  train_loss 0.4722  train_acc 0.8303  val_loss 0.4203  val_acc 0.8518
epoch 2  train_loss 0.3557  train_acc 0.8700  val_loss 0.3611  val_acc 0.8710
epoch 3  train_loss 0.3217  train_acc 0.8819  val_loss 0.3345  val_acc 0.8790

============================================================
optimizer=adam  regularization=none
train_acc=0.8819  val_acc=0.8790  test_loss=0.3538  test_acc=0.8746
============================================================
  plot saved → fashion_minst_loss_curve_adam_none.png
```

#### Loss Curve Plot
![](./fashion_minst_loss_curve_adam_none.png)

### Run with optimizer as adam and regularization dropout 
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer adam --regularization dropout
epoch 1  train_loss 0.4966  train_acc 0.8197  val_loss 0.4077  val_acc 0.8530
epoch 2  train_loss 0.3823  train_acc 0.8597  val_loss 0.3636  val_acc 0.8682
epoch 3  train_loss 0.3467  train_acc 0.8729  val_loss 0.3452  val_acc 0.8688

============================================================
optimizer=adam  regularization=dropout
train_acc=0.8729  val_acc=0.8688  test_loss=0.3584  test_acc=0.8694
============================================================
  plot saved → fashion_minst_loss_curve_adam_dropout.png
```

#### Loss Curve Plot
![](./fashion_minst_loss_curve_adam_dropout.png)

### Run with optimizer as adam and regularization weight decay
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer adam --regularization weight_decay
epoch 1  train_loss 0.5062  train_acc 0.8213  val_loss 0.4807  val_acc 0.8238
epoch 2  train_loss 0.4428  train_acc 0.8413  val_loss 0.4565  val_acc 0.8338
epoch 3  train_loss 0.4290  train_acc 0.8466  val_loss 0.4457  val_acc 0.8438

============================================================
optimizer=adam  regularization=weight_decay
train_acc=0.8466  val_acc=0.8438  test_loss=0.4529  test_acc=0.8418
============================================================
  plot saved → fashion_minst_loss_curve_adam_weight_decay.png
```

#### Loss Curve Plot
![](./fashion_minst_loss_curve_adam_weight_decay.png)

### Run with optimizer as sgd and regularization None
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer sgd --regularization none
epoch 1  train_loss 1.4110  train_acc 0.6195  val_loss 0.9996  val_acc 0.7008
epoch 2  train_loss 0.8665  train_acc 0.7278  val_loss 0.7963  val_acc 0.7414
epoch 3  train_loss 0.7330  train_acc 0.7588  val_loss 0.7095  val_acc 0.7676

============================================================
optimizer=sgd  regularization=none
train_acc=0.7588  val_acc=0.7676  test_loss=0.7079  test_acc=0.7630
============================================================
  plot saved → fashion_minst_loss_curve_sgd_none.png
```

#### Loss Curve Plot
![](./fashion_minst_loss_curve_sgd_none.png)

### Results analysis
**Experiment Table**
| # | Optimizer | Regularization | Train Acc | Val Acc | Test Acc | Test Loss |
|---|-----------|---------------|-----------|---------|----------|-----------|
| 1 | Adam | none | 0.8819 | 0.8790 | 0.8746 | 0.3538 |
| 2 | Adam | dropout (p=0.2) | 0.8729 | 0.8688  | 0.8694 | 0.3584 |
| 3 | Adam | weight decay (1e-2) | 0.8466 | 0.8438 | 0.8418 | 0.4529 |
| 4 | SGD | none | 0.7588 | 0.7676 | 0.7630 | 0.7079 |

**Observations**
Adam vs SGD (rows 1 vs 4): Adam wins by a large margin (~13 points). This is expected — SGD at lr=1e-3 with no momentum is very slow for this architecture. SGD typically needs a higher LR (e.g. 0.1) or momentum (0.9) to be competitive, but we kept LR identical to isolate the optimizer as the only variable.

Regularization (rows 1 vs 2 vs 3):
- Dropout barely moves the needle (−0.1% test acc). With only 128 hidden units and 55k training samples, the model isn't overfitting much, so dropout has little to regularize.
- Weight decay (1e-2) hurts more (−3% test acc). The penalty is too aggressive for a model this small — it's shrinking weights the model actually needs.

Gap between train and val (row 1):
- train_acc 0.8832 vs val_acc 0.8748 — a ~1 point gap. That's mild overfitting, which is why dropout didn't help much (the problem is small) and why weight decay at 1e-2 was overkill.

**Takeaway:** For this architecture and dataset size, the baseline (Adam, no regularization) is already near-optimal. The model is too small to overfit badly, so regularization knobs only add noise or mild harm. 

### Identifying best state and stopping epochs early if there is no improvement in val_loss
**With 5 epochs**
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer adam  --number_of_epochs 5
epoch 1  train_loss 0.4680  train_acc 0.8314  val_loss 0.4117  val_acc 0.8548
epoch 2  train_loss 0.3546  train_acc 0.8698  val_loss 0.3642  val_acc 0.8714
epoch 3  train_loss 0.3153  train_acc 0.8829  val_loss 0.3562  val_acc 0.8710
epoch 4  train_loss 0.2941  train_acc 0.8908  val_loss 0.3366  val_acc 0.8762
epoch 5  train_loss 0.2766  train_acc 0.8965  val_loss 0.3463  val_acc 0.8708

============================================================
optimizer=adam  regularization=none
best_epoch=4  best_val_loss=0.3366
train_acc=0.8965  val_acc=0.8708  test_loss=0.3557  test_acc=0.8713
============================================================
  plot saved → fashion_minst_loss_curve_adam_none_5.png
```

**With 10 epochs**
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer adam  --number_of_epochs 10
epoch 1  train_loss 0.4699  train_acc 0.8310  val_loss 0.3873  val_acc 0.8580
epoch 2  train_loss 0.3522  train_acc 0.8699  val_loss 0.3504  val_acc 0.8706
epoch 3  train_loss 0.3129  train_acc 0.8846  val_loss 0.3358  val_acc 0.8760
epoch 4  train_loss 0.2906  train_acc 0.8916  val_loss 0.3338  val_acc 0.8824
epoch 5  train_loss 0.2758  train_acc 0.8972  val_loss 0.3327  val_acc 0.8778
epoch 6  train_loss 0.2596  train_acc 0.9033  val_loss 0.3319  val_acc 0.8822
epoch 7  train_loss 0.2487  train_acc 0.9083  val_loss 0.3322  val_acc 0.8742
epoch 8  train_loss 0.2360  train_acc 0.9111  val_loss 0.3295  val_acc 0.8850
epoch 9  train_loss 0.2250  train_acc 0.9140  val_loss 0.3316  val_acc 0.8836
epoch 10  train_loss 0.2163  train_acc 0.9189  val_loss 0.3295  val_acc 0.8876

============================================================
optimizer=adam  regularization=none
best_epoch=10  best_val_loss=0.3295
train_acc=0.9189  val_acc=0.8876  test_loss=0.3511  test_acc=0.8828
============================================================
  plot saved → fashion_minst_loss_curve_adam_none_10.png
```

**With 20 epochs**
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer adam  --number_of_epochs 20
epoch 1  train_loss 0.4677  train_acc 0.8317  val_loss 0.4050  val_acc 0.8586
epoch 2  train_loss 0.3544  train_acc 0.8695  val_loss 0.3681  val_acc 0.8674
epoch 3  train_loss 0.3174  train_acc 0.8834  val_loss 0.3440  val_acc 0.8740
epoch 4  train_loss 0.2903  train_acc 0.8925  val_loss 0.3478  val_acc 0.8686
epoch 5  train_loss 0.2766  train_acc 0.8974  val_loss 0.3241  val_acc 0.8856
epoch 6  train_loss 0.2580  train_acc 0.9038  val_loss 0.3390  val_acc 0.8770
epoch 7  train_loss 0.2467  train_acc 0.9067  val_loss 0.3389  val_acc 0.8786
epoch 8  train_loss 0.2355  train_acc 0.9126  val_loss 0.3320  val_acc 0.8840
  ⏹ early stop at epoch 8 (no improvement for 3 epochs)

============================================================
optimizer=adam  regularization=none
best_epoch=5  best_val_loss=0.3241
train_acc=0.9126  val_acc=0.8840  test_loss=0.3370  test_acc=0.8777
============================================================
  plot saved → fashion_minst_loss_curve_adam_none_20.png
```

**Results**:
| Epochs | Best Epoch | Stopped At | Train Acc (final) | Val Acc (best) | Test Acc | Train–Val Gap |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 5 | 4 | 5 | 0.8965 | 0.8762 | 0.8713 | 2.0% |
| 10 | 10 | 10 | 0.9189 | 0.8876 | **0.8828** | 3.1% |
| 20 | 5 | **8** (early stop) | 0.9126 | 0.8856 | 0.8777 | 2.7% |

**Diagnosis**
1. Early stopping worked (20-epoch run): Val loss peaked at epoch 5 (0.3241), then epochs 6–8 all failed to beat it → stopped at 8. The model was overfitting (train loss kept dropping: 0.2580 → 0.2467 → 0.2355, while val loss was flat/rising). Restoring the epoch-5 checkpoint gave test acc 0.8777.
2. The 10-epoch run is the "lucky" one: Val loss was still decreasing at epoch 10 (0.3327 → 0.3295), so early stopping never triggered. The model hadn't peaked yet — it was still in the "learning" phase. That's why it got the best test acc (0.8828). If you'd run it for 15 or 20 epochs, it would've eventually peaked and early-stopped, probably around epoch 12–14.
3. The 5-epoch run stopped too early: Best was epoch 4, but the model was still improving (val loss: 0.3642 → 0.3562 → 0.3366). It just ran out of budget. Test acc (0.8713) is the lowest of the three — the model was underfitting.
4. Train–val gap grows with epochs:
```bash
epoch 5:  train 0.897  val 0.878  → gap 1.9%
epoch 10: train 0.919  val 0.888  → gap 3.1%
epoch 20: train 0.913  val 0.886  → gap 2.7%
```

The gap widening is the signature of overfitting. Early stopping catches this by freezing the model before the gap gets too large.

**Mechanics**
- Weight Decay penalizes large weights, by adding the 𝛌.w to the gradient(from the L2 penality Σw^2). It shrinks weight towards 0
- Adam keeps per-parameter running averages of gradients and squared gradients, so each weight gets its own adaaptive step size, that's why it moved at 1e-3 where SGD barely did.
- Inverted dropout scales surviving activations by 1/(1-p) during training so expected activation magnitude is preserved at eval time.

**Conclusion**
Early stopping correctly identified the overfitting point (epoch 5 in the 20-epoch run), but the "best" test accuracy across all three runs (88.3%) came from the 10-epoch run where the model was still improving when the budget ran out.

### Runs with different widths
**Run with 256 hidden size with 10 epochs**
```bash
 uv run python -m tensors.fashion_mnist_mlp --optimizer adam  --number_of_epochs 10 --hidden_size 256
epoch 1  train_loss 0.4540  train_acc 0.8343  val_loss 0.3701  val_acc 0.8634
epoch 2  train_loss 0.3452  train_acc 0.8735  val_loss 0.3972  val_acc 0.8502
epoch 3  train_loss 0.3090  train_acc 0.8845  val_loss 0.3430  val_acc 0.8736
epoch 4  train_loss 0.2863  train_acc 0.8931  val_loss 0.3525  val_acc 0.8626
epoch 5  train_loss 0.2666  train_acc 0.9006  val_loss 0.3345  val_acc 0.8718
epoch 6  train_loss 0.2507  train_acc 0.9057  val_loss 0.3345  val_acc 0.8808
epoch 7  train_loss 0.2363  train_acc 0.9114  val_loss 0.3702  val_acc 0.8762
epoch 8  train_loss 0.2255  train_acc 0.9147  val_loss 0.3239  val_acc 0.8836
epoch 9  train_loss 0.2144  train_acc 0.9187  val_loss 0.3376  val_acc 0.8768
epoch 10  train_loss 0.2042  train_acc 0.9221  val_loss 0.3435  val_acc 0.8822

============================================================
optimizer=adam  regularization=none
best_epoch=8  best_val_loss=0.3239
train_acc=0.9147  val_acc=0.8836  test_loss=0.3475  test_acc=0.8813
============================================================
```

**Run with 128 hidden size with 10 epochs**
```bash
uv run python -m tensors.fashion_mnist_mlp --optimizer adam  --number_of_epochs 10 --hidden_size 128
epoch 1  train_loss 0.4668  train_acc 0.8325  val_loss 0.3822  val_acc 0.8612
epoch 2  train_loss 0.3530  train_acc 0.8712  val_loss 0.3557  val_acc 0.8720
epoch 3  train_loss 0.3156  train_acc 0.8834  val_loss 0.3431  val_acc 0.8786
epoch 4  train_loss 0.2926  train_acc 0.8913  val_loss 0.3361  val_acc 0.8778
epoch 5  train_loss 0.2759  train_acc 0.8967  val_loss 0.3661  val_acc 0.8778
epoch 6  train_loss 0.2631  train_acc 0.9009  val_loss 0.3624  val_acc 0.8648
epoch 7  train_loss 0.2478  train_acc 0.9076  val_loss 0.3356  val_acc 0.8864
epoch 8  train_loss 0.2384  train_acc 0.9099  val_loss 0.3373  val_acc 0.8778
epoch 9  train_loss 0.2259  train_acc 0.9152  val_loss 0.3332  val_acc 0.8816
epoch 10  train_loss 0.2158  train_acc 0.9194  val_loss 0.3301  val_acc 0.8864

============================================================
optimizer=adam  regularization=none
best_epoch=10  best_val_loss=0.3301
train_acc=0.9194  val_acc=0.8864  test_loss=0.3511  test_acc=0.8782
============================================================
```

**Comparison**
| # | Optimizer | Reg | Hidden | Epochs | Best Epoch | Train Acc | Val Acc | Test Acc | Train–Val Gap |
|---|-----------|-----|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | Adam | none | 128 | 10 | 10 | 0.9194 | 0.8864 | 0.8782 | 3.3% |
| 2 | Adam | none | 256 | 10 | 8 | 0.9147 | 0.8836 | 0.8813 | 3.1% |

**Conclusion**
Doubling the hidden layers has no significant improvement in the gain. The 256 model's val loss starts rising after epoch 8. The 128 model is still improving at epoch 10. That rise is the overfitting signal, suggesting it overfits slightly faster without any accuracy benefit.

**Closing**
Best config: Adam, no regularization, 128 hidden, 10 epochs → 88.3% test accuracy 

What I'd try next with another day:
- A 2-layer MLP (784 → 256 → ReLU → 256 → ReLU → 10) — adds one more nonlinearity without changing the input representation. 
- Learning rate change

