"""
Utility functions for CIFAR-10 CNN project.
CSC3218 Deep Learning Practical Exam

Handles data loading, transforms, visualization, seeding, and early stopping.
"""

import os
import random
import json
import csv

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed=42):
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Return the best available device (CUDA → CPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def get_transforms():
    """
    Return train/test transform pipelines.

    Training: RandomCrop(32, pad=4) + RandomHorizontalFlip + Normalize
    Test/Val: Normalize only
    """
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(10),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    return train_transform, test_transform


def load_cifar10(data_dir, val_ratio=0.1, batch_size=64, num_workers=0):
    """
    Load CIFAR-10 and split into train / validation / test loaders.

    Returns:
        train_loader, val_loader, test_loader, dataset_info dict
    """
    train_transform, test_transform = get_transforms()

    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    full_train_no_aug = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=test_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    num_train = len(full_train)
    num_val = int(num_train * val_ratio)
    num_train_split = num_train - num_val

    indices = list(range(num_train))
    np.random.shuffle(indices)
    train_indices = indices[:num_train_split]
    val_indices = indices[num_train_split:]

    train_subset = Subset(full_train, train_indices)
    val_subset = Subset(full_train_no_aug, val_indices)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    dataset_info = {
        "total_train_images": num_train,
        "train_split": num_train_split,
        "val_split": num_val,
        "test_images": len(test_dataset),
        "image_shape": "3x32x32",
        "num_classes": 10,
        "classes": CIFAR10_CLASSES,
    }

    print(f"\nDataset loaded:")
    print(f"  Training images:   {num_train_split}")
    print(f"  Validation images: {num_val}")
    print(f"  Test images:       {len(test_dataset)}")
    print(f"  Image shape:       3 x 32 x 32")
    print(f"  Number of classes: 10")
    print(f"  Batch size:        {batch_size}")
    print(f"  Train batches:     {len(train_loader)}")
    print(f"  Val batches:       {len(val_loader)}")
    print(f"  Test batches:      {len(test_loader)}")

    return train_loader, val_loader, test_loader, dataset_info


def visualize_samples(loader, classes, save_path, title="Sample Images", n=16):
    """Save a grid of sample images with class labels."""
    images, labels = next(iter(loader))
    images = images[:n]
    labels = labels[:n]

    images_denorm = denormalize(images)

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        if i < len(images_denorm):
            img = images_denorm[i].permute(1, 2, 0).numpy()
            img = np.clip(img, 0, 1)
            ax.imshow(img)
            ax.set_title(classes[labels[i]], fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def denormalize(tensor, mean=CIFAR10_MEAN, std=CIFAR10_STD):
    """Reverse normalization for display."""
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    return tensor * std + mean


def check_class_balance(loader, classes):
    """Print class distribution of a data loader."""
    counts = np.zeros(len(classes), dtype=int)
    for _, labels in loader:
        for label in labels:
            counts[label.item()] += 1
    print("\n  Class distribution:")
    for i, name in enumerate(classes):
        print(f"    {name:12s}: {counts[i]:5d}")
    return counts


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience=5, min_delta=0.0, save_path="best_model.pth"):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.best_loss = None
        self.counter = 0
        self.should_stop = False

    def __call__(self, val_loss, model):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.save_path)
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
            return False


def save_training_history(history, save_path):
    """Save training history to CSV."""
    keys = history[0].keys()
    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    print(f"  Training history saved: {save_path}")


def load_training_history(path):
    """Load training history from CSV."""
    history = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            history.append({k: float(v) for k, v in row.items()})
    return history
