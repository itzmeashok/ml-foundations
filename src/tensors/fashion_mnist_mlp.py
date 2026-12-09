from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless backend, write to file
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate(
    model: Net,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> tuple[float, float]:
    """Run model over a full dataset, return (mean_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)

            running_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)

    return running_loss / total, correct / total


def plot_loss(
    epochs: list[int],
    train_losses: list[float],
    test_losses: list[float],
    path: str = "fashion_minst_loss_curve.png",
) -> None:
    """Plot train and test loss per epoch, save to file."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train_losses, "o-", label="train")
    ax.plot(epochs, test_losses, "s--", label="test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Fashion-MNIST MLP — Loss per Epoch")
    ax.legend()
    ax.set_xticks(epochs)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  plot saved → {path}")


def main() -> None:
    device = torch.device("mps")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_set = datasets.FashionMNIST(
        root="data", train=True, download=True, transform=transform
    )
    test_set = datasets.FashionMNIST(
        root="data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs: list[int] = []
    train_losses: list[float] = []
    test_losses: list[float] = []

    for epoch in range(1, 4):
        # --- Train ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # --- Test ---
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        epochs.append(epoch)
        train_losses.append(train_loss)
        test_losses.append(test_loss)

        print(
            f"epoch {epoch}  "
            f"train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
            f"test_loss {test_loss:.4f}  test_acc {test_acc:.4f}"
        )

    # --- Plot ---
    plot_loss(epochs, train_losses, test_losses)


if __name__ == "__main__":
    main()   