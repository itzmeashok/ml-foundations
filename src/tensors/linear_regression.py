from __future__ import annotations

import torch

# Set device to MPS
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}\n")

# ── Config ──────────────────────────────────────────────────────────────

LR = 0.01
EPOCHS = 200
LOG_EVERY = 20
N = 1000
NOISE_STD = 0.5
SEED = 42


def make_data(n: int, noise_std: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    x = torch.randn(n, 1, device=device)
    y = 3.0 * x + 2.0 + noise_std * torch.randn(n, 1, device=device)
    return x, y

def train(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Parameters — raw tensors, no nn.Parameter, no nn.Linear
    w = torch.randn(1, 1, device=device, requires_grad=True)
    b = torch.randn(1, device=device, requires_grad=True)

    for epoch in range(1, EPOCHS + 1):
        # Forward
        y_pred = w * x + b

        # Loss
        loss = ((y_pred - y) ** 2).mean()

        # Backward
        loss.backward()

        # Manual update (no optimizer)
        with torch.no_grad():
            w -= LR * w.grad
            b -= LR * b.grad

        # Zero grads for next iteration
        w.grad.zero_()
        b.grad.zero_()

        if epoch % LOG_EVERY == 0:
            print(f"  epoch {epoch:3d}  loss {loss.item():.4f}  w {w.item():.4f}  b {b.item():.4f}")

    return w, b


def main() -> None:
    x, y = make_data(N, NOISE_STD, SEED)
    print(f"Data: {N} points, true w=3.0, b=2.0\n")
    w, b = train(x, y)
    print(f"\nFinal: w={w.item():.4f}, b={b.item():.4f}")


if __name__ == "__main__":
    main()   