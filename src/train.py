import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

from src.data import SEED, get_loaders
from src.models import MLP, SimpleCNN, count_params, resnet18_transfer

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"
RES_DIR = ROOT / "results"

EXPERIMENTS = {
    "E1": dict(
        build=lambda: MLP(img_size=128),
        img_size=128,
        augment=False,
        imagenet_norm=False,
        lr=1e-3,
    ),
    "E2": dict(
        build=lambda: SimpleCNN(img_size=128),
        img_size=128,
        augment=False,
        imagenet_norm=False,
        lr=1e-3,
    ),
    "E3": dict(
        build=lambda: SimpleCNN(img_size=128),
        img_size=128,
        augment=True,
        imagenet_norm=False,
        lr=1e-3,
    ),
    "E4": dict(
        build=lambda: resnet18_transfer(num_classes=6),
        img_size=128,
        augment=False,
        imagenet_norm=False,
        lr=1e-3,
    ),
    "E4a": dict(
        build=lambda: resnet18_transfer(freeze=True),
        img_size=224,
        augment=True,
        imagenet_norm=True,
        lr=1e-3,
    ),
    "E4b": dict(
        build=lambda: resnet18_transfer(freeze=False),
        img_size=224,
        augment=True,
        imagenet_norm=True,
        lr=1e-4,
    ),
}


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def class_weights(train_loader, num_classes):
    subset = train_loader.dataset
    labels = torch.tensor([subset.dataset.targets[i] for i in subset.indices])
    counts = torch.bincount(labels, minlength=num_classes).float()
    return counts.sum() / (num_classes * counts)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            n += len(labels)
    return total_loss / n, correct / n


def plot_curves(history, name):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"], label="validation")
    ax1.set_title(f"{name} loss")
    ax1.set_xlabel("epoch")
    ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"], label="validation")
    ax2.set_title(f"{name} accuracy")
    ax2.set_xlabel("epoch")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(RES_DIR / f"{name}_curves.png", dpi=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="E1", choices=EXPERIMENTS.keys())
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    cfg = EXPERIMENTS[args.exp]

    torch.manual_seed(SEED)
    device = get_device()
    train_loader, val_loader, _, classes = get_loaders(
        img_size=cfg["img_size"],
        augment=cfg["augment"],
        imagenet_norm=cfg["imagenet_norm"],
    )

    model = cfg["build"]().to(device)
    print(
        f"{args.exp} on {device} | parameters: {count_params(model):,} "
        f"| trainable: {count_params(model, trainable_only=True):,}"
    )

    weights = class_weights(train_loader, len(classes)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=cfg["lr"]
    )

    CKPT_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        for key, value in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[key].append(value)

        marker = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {"model": model.state_dict(), "classes": classes, "exp": args.exp},
                CKPT_DIR / f"{args.exp}_best.pt",
            )
            marker = "  <- best, saved"
        print(
            f"epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.1%} "
            f"| val loss {va_loss:.3f} acc {va_acc:.1%} | {time.time() - start:.0f}s{marker}"
        )

    with open(RES_DIR / f"{args.exp}_history.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_curves(history, args.exp)


if __name__ == "__main__":
    main()
