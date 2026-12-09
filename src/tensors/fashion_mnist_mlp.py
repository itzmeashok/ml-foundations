from __future__ import annotations

import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Config
EPOCHS = 3
BATCH_SIZE = 64
VAL_FRAC = 5_000  # 5k out of 60k
LR = 1e-3
DROPOUT_P = 0.2
WEIGHT_DECAY = 1e-2


# Model
class Net(nn.Module):
    def __init__(self, dropout_p: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout(dropout_p))
        layers.append(nn.Linear(128, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Eval
@torch.no_grad()
def evaluate(
    model: Net,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        running_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += xb.size(0)
    return running_loss / total, correct / total


# Train
def train_one_epoch(
    model: Net,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * xb.size(0)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += xb.size(0)
    return running_loss / total, correct / total


# Plot
def plot_loss(
    epochs: list[int],
    train_losses: list[float],
    val_losses: list[float],
    title: str = "Fashion-MNIST MLP — Loss per Epoch",
    path: str = "fashion_minst_loss_curve.png",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, train_losses, "o-", label="train")
    ax.plot(epochs, val_losses, "s--", label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.set_xticks(epochs)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  plot saved → {path}")


# Main
def main() -> None:
    parser = argparse.ArgumentParser(description="Fashion-MNIST MLP experiments")
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument(
        "--regularization",
        choices=["none", "dropout", "weight_decay"],
        default="none",
    )
    args = parser.parse_args()

    device = torch.device("mps")

    # Data: split 60k → 55k train / 5k val
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    full_train = datasets.FashionMNIST(
        root="data", train=True, download=True, transform=transform
    )
    test_set = datasets.FashionMNIST(
        root="data", train=False, download=True, transform=transform
    )
    train_set, val_set = random_split(
        full_train,
        [len(full_train) - VAL_FRAC, VAL_FRAC],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    # Model
    dropout_p = DROPOUT_P if args.regularization == "dropout" else 0.0
    model = Net(dropout_p=dropout_p).to(device)
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    wd = WEIGHT_DECAY if args.regularization == "weight_decay" else 0.0
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=LR, weight_decay=wd)

    # Training loop
    epochs: list[int] = []
    train_losses: list[float] = []
    val_losses: list[float] = []

    for epoch in range(1, EPOCHS + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc = evaluate(model, val_loader, criterion, device)

        epochs.append(epoch)
        train_losses.append(t_loss)
        val_losses.append(v_loss)

        print(
            f"epoch {epoch}  "
            f"train_loss {t_loss:.4f}  train_acc {t_acc:.4f}  "
            f"val_loss {v_loss:.4f}  val_acc {v_acc:.4f}"
        )

    # Final test
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    # Summary line for README table
    reg_label = args.regularization
    print(f"\n{'='*60}")
    print(f"optimizer={args.optimizer}  regularization={reg_label}")
    print(f"train_acc={t_acc:.4f}  val_acc={v_acc:.4f}  test_loss={test_loss:.4f}  test_acc={test_acc:.4f}")
    print(f"{'='*60}")

    title = f"Fashion-MNIST MLP with {args.optimizer} optimer & {reg_label} regularization — Loss per Epoch"
    path = f"fashion_minst_loss_curve_{args.optimizer}_{reg_label}.png"
    plot_loss(epochs, train_losses, val_losses, title, path)


if __name__ == "__main__":
    main()   