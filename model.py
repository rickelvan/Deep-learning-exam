"""
CIFAR-10 CNN Model Architecture
CSC3218 Deep Learning Practical Exam

Three-block CNN with BatchNorm, Dropout, and a classifier head.
"""

import torch
import torch.nn as nn


class CIFAR10CNN(nn.Module):
    """
    Three-block convolutional neural network for CIFAR-10 classification.

    Architecture:
        Block 1 (32 channels): Conv→BN→ReLU → Conv→BN→ReLU → MaxPool → Dropout
        Block 2 (64 channels): Conv→BN→ReLU → Conv→BN→ReLU → MaxPool → Dropout
        Block 3 (128 channels): Conv→BN→ReLU → Conv→BN→ReLU → MaxPool → Dropout
        Classifier: Flatten → Dense(256) → ReLU → Dropout → Dense(10)
    """

    def __init__(self, num_classes=10):
        super().__init__()

        # Block 1: 3 → 32 channels, spatial: 32×32 → 16×16
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )

        # Block 2: 32 → 64 channels, spatial: 16×16 → 8×8
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )

        # Block 3: 64 → 128 channels, spatial: 8×8 → 4×4
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.3),
        )

        # Classifier head: 128 * 4 * 4 = 2048 → 256 → 10
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x


def get_model_summary(model, input_size=(1, 3, 32, 32)):
    """Print model summary with parameter counts."""
    print(model)
    print(f"\n{'='*60}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"{'='*60}")

    dummy = torch.randn(*input_size)
    model.eval()
    with torch.no_grad():
        output = model(dummy)
    print(f"Input shape:  {list(input_size)}")
    print(f"Output shape: {list(output.shape)}")
    return total_params, trainable_params


if __name__ == "__main__":
    model = CIFAR10CNN(num_classes=10)
    get_model_summary(model)
