from __future__ import annotations

import torch
from dataclasses import dataclass
from typing import Tuple


# Set device to MPS
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}\n")

# Config
class Config:
    lr: float = 0.1
    epochs: int = 300
    log_every: int = 30
    n_per_class: int = 500
    noise_std: float = 1.0
    seed: int = 42


CFG = Config()


# Data
def make_data(
    n_per_class: int, noise_std: float, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two Gaussian blobs in 2-D: class 0 at (-2,-2), class 1 at (2,2)."""
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = noise_std * torch.randn(n_per_class, 2, device=device, generator=g) + torch.tensor([-2.0, -2.0], device=device)
    x1 = noise_std * torch.randn(n_per_class, 2, device=device, generator=g) + torch.tensor([2.0, 2.0], device=device)
    x = torch.cat([x0, x1], dim=0)
    y = torch.cat([
        torch.zeros(n_per_class, 1, device=device),
        torch.ones(n_per_class, 1, device=device),
    ])
    # Shuffle
    perm = torch.randperm(2 * n_per_class, generator=g, device=device)
    return x[perm], y[perm]


# Math 
def sigmoid(z: torch.Tensor) -> torch.Tensor:
    """Numerically stable sigmoid."""
    return torch.where(
        z >= 0,
        torch.reciprocal(1 + torch.exp(-z)),
        torch.exp(z) / (1 + torch.exp(z)),
    )


def bce_loss(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy: -mean(y·log(p) + (1-y)·log(1-p)).

    Uses the log-sum-exp trick for numerical stability.
    """
    # Stable: max(z,0) - z*y + log(1+exp(-|z|))  — but we receive p, not z.
    # For clarity in a teaching script, use the direct form with clamping.
    eps = 1e-7
    p = torch.clamp(p, eps, 1 - eps)
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()


# Train
def train(
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: Config,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Parameters: w is (2,1) for 2 features, b is scalar
    w = torch.randn(2, 1, device=device, requires_grad=True)
    b = torch.randn(1, device=device, requires_grad=True)

    for epoch in range(1, cfg.epochs + 1):
        # Forward: z = x @ w + b  →  p = sigmoid(z)
        z = x @ w + b
        p = sigmoid(z)

        # Loss
        loss = bce_loss(p, y)

        # Backward
        loss.backward()

        # Manual update
        with torch.no_grad():
            w -= cfg.lr * w.grad
            b -= cfg.lr * b.grad

        # Zero grads
        w.grad.zero_()
        b.grad.zero_()

        # Log
        if epoch % cfg.log_every == 0:
            with torch.no_grad():
                acc = ((p > 0.5).float() == y).float().mean().item()
            print(
                f"  epoch {epoch:3d}  loss {loss.item():.4f}  "
                f"acc {acc:.3f}  w [{w[0,0].item():+.3f}, {w[1,0].item():+.3f}]  b {b.item():+.3f}"
            )

    return w, b


# Main
def main() -> None:
    x, y = make_data(CFG.n_per_class, CFG.noise_std, CFG.seed)
    x = x.to(device)
    y = y.to(device)

    print(f"Data: {x.shape[0]} points, 2 features, 2 classes\n")

    w, b = train(x, y, CFG, device)

    print(f"\nFinal: w=[{w[0,0].item():+.4f}, {w[1,0].item():+.4f}], b={b.item():+.4f}")

    # Verify: decision boundary is w·x + b = 0
    print(f"Decision boundary: {w[0,0].item():.3f}·x₁ + {w[1,0].item():.3f}·x₂ + {b.item():.3f} = 0")


if __name__ == "__main__":
    main()   