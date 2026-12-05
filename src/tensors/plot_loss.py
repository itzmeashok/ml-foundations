
from __future__ import annotations

import matplotlib.pyplot as plt
import torch

from tensors.logistic_regression import Config, make_data, sigmoid, bce_loss

CFG = Config()


def collect_losses(device: torch.device) -> tuple[list[int], list[float]]:
    """Run training, collect loss at every epoch."""
    x, y = make_data(CFG.n_per_class, CFG.noise_std, CFG.seed)
    x, y = x.to(device), y.to(device)

    w = torch.randn(2, 1, device=device, requires_grad=True)
    b = torch.randn(1, device=device, requires_grad=True)

    epochs: list[int] = []
    losses: list[float] = []

    for epoch in range(1, CFG.epochs + 1):
        z = x @ w + b
        p = sigmoid(z)
        loss = bce_loss(p, y)
        loss.backward()

        with torch.no_grad():
            w -= CFG.lr * w.grad
            b -= CFG.lr * b.grad

        w.grad.zero_()
        b.grad.zero_()

        epochs.append(epoch)
        losses.append(loss.item())

    return epochs, losses


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    epochs, losses = collect_losses(device)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, losses, color="#e63946", linewidth=1.5, label="BCE loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Logistic Regression — Loss Curve ({device.type})")
    ax.set_xlim(0, CFG.epochs)
    ax.set_ylim(0, max(losses) * 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("loss_curve.png", dpi=150)
    print("Saved → loss_curve.png")


if __name__ == "__main__":
    main()   