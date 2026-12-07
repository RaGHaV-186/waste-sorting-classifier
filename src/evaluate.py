import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.data import get_loaders
from src.train import CKPT_DIR, EXPERIMENTS, RES_DIR, get_device


def predict(model, loader, device):
    model.eval()
    trues, preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            preds += outputs.argmax(dim=1).cpu().tolist()
            trues += labels.tolist()
    return trues, preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, choices=EXPERIMENTS.keys())
    args = parser.parse_args()
    cfg = EXPERIMENTS[args.exp]
    device = get_device()

    _, val_loader, _, classes = get_loaders(
        img_size=cfg["img_size"], augment=False, imagenet_norm=cfg["imagenet_norm"]
    )

    model = cfg["build"]()
    checkpoint = torch.load(CKPT_DIR / f"{args.exp}_best.pt", map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.to(device)

    trues, preds = predict(model, val_loader, device)
    report = classification_report(trues, preds, target_names=classes, digits=3)
    macro = f1_score(trues, preds, average="macro")
    print(report)
    print(f"macro-F1: {macro:.3f}")
    (RES_DIR / f"{args.exp}_val_report.txt").write_text(
        report + f"\nmacro-F1: {macro:.3f}\n"
    )

    cm = confusion_matrix(trues, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=ax, cmap="Greens", colorbar=False
    )
    ax.set_title(f"{args.exp} confusion matrix (validation)")
    plt.xticks(rotation=45)
    fig.tight_layout()
    fig.savefig(RES_DIR / f"{args.exp}_confusion.png", dpi=120)


if __name__ == "__main__":
    main()
