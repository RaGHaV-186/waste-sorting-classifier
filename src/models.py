import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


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


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=6, img_size=128):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        side = img_size // 4
        self.fc1 = nn.Linear(32 * side * side, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def resnet18_transfer(num_classes=6, freeze=True):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    if freeze:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def count_params(model, trainable_only=False):
    return sum(
        p.numel() for p in model.parameters() if p.requires_grad or not trainable_only
    )


if __name__ == "__main__":
    x = torch.randn(32, 3, 128, 128)
    for name, model in [("MLP", MLP()), ("SimpleCNN", SimpleCNN())]:
        print(
            f"{name}: output {tuple(model(x).shape)} | parameters: {count_params(model):,}"
        )
