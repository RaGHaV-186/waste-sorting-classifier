import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, img_size=128, num_classes=6):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(3 * img_size * img_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


def count_params(model, trainable_only=False):
    return sum(
        p.numel() for p in model.parameters() if p.requires_grad or not trainable_only
    )


if __name__ == "__main__":
    x = torch.randn(32, 3, 128, 128)
    mlp = MLP()
    print("MLP output:", mlp(x).shape, "| parameters:", f"{count_params(mlp):,}")
