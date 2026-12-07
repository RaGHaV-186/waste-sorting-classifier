from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "dataset-resized"
SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size, augment, imagenet_norm=True):
    if imagenet_norm:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

    if augment:
        steps = [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    else:
        steps = [transforms.Resize((img_size, img_size))]

    return transforms.Compose(
        steps + [transforms.ToTensor(), transforms.Normalize(mean, std)]
    )


def split_indices(targets, seed=SEED):
    all_idx = list(range(len(targets)))
    train_idx, rest_idx = train_test_split(
        all_idx, test_size=0.30, stratify=targets, random_state=seed
    )
    rest_targets = [targets[i] for i in rest_idx]
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.50, stratify=rest_targets, random_state=seed
    )
    return train_idx, val_idx, test_idx


def get_loaders(img_size=224, batch_size=32, augment=True, imagenet_norm=True):
    train_tf = get_transforms(img_size, augment, imagenet_norm)
    eval_tf = get_transforms(img_size, False, imagenet_norm)

    train_full = datasets.ImageFolder(DATA_DIR, transform=train_tf)
    eval_full = datasets.ImageFolder(DATA_DIR, transform=eval_tf)

    train_idx, val_idx, test_idx = split_indices(train_full.targets)

    train_loader = DataLoader(
        Subset(train_full, train_idx), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        Subset(eval_full, val_idx), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        Subset(eval_full, test_idx), batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader, test_loader, train_full.classes


if __name__ == "__main__":
    torch.manual_seed(SEED)
    train_loader, val_loader, test_loader, classes = get_loaders()
    print("classes:", classes)

    tr = train_loader.dataset.indices
    va = val_loader.dataset.indices
    te = test_loader.dataset.indices
    print(f"sizes: train {len(tr)} | val {len(va)} | test {len(te)}")

    targets = train_loader.dataset.dataset.targets
    trash = classes.index("trash")
    print(
        "trash in val:",
        sum(targets[i] == trash for i in va),
        "| trash in test:",
        sum(targets[i] == trash for i in te),
    )
    print(
        "overlap between splits:",
        len(set(tr) & set(va)) + len(set(tr) & set(te)) + len(set(va) & set(te)),
    )

    images, labels = next(iter(train_loader))
    print("batch:", images.shape, images.dtype, "| labels", labels.shape, labels.dtype)
    print(f"pixel range after normalize: {images.min():.2f} to {images.max():.2f}")
