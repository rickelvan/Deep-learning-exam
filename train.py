"""
CIFAR-10 CNN Training Script
CSC3218 Deep Learning Practical Exam

Trains the three-block CNN on CIFAR-10 with:
  - Adam optimizer (LR=0.001, weight_decay=1e-4)
  - ReduceLROnPlateau scheduler
  - Early stopping (patience=5)
  - Data augmentation (random crop, flip, rotation on training set only)
"""

import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from model import CIFAR10CNN, get_model_summary
from utils import (
    set_seed, get_device, load_cifar10, visualize_samples,
    check_class_balance, EarlyStopping, save_training_history, CIFAR10_CLASSES,
)

# ─── Configuration ───────────────────────────────────────────────────────────
SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 5
VAL_RATIO = 0.1

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
MODELS_DIR = os.path.join(PROJECT_ROOT, "outputs", "models")
LOGS_DIR = os.path.join(PROJECT_ROOT, "outputs", "logs")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc


def main():
    print("=" * 70)
    print("  CIFAR-10 CNN Training Pipeline")
    print("  CSC3218 Deep Learning Practical Exam")
    print("=" * 70)

    # Reproducibility
    set_seed(SEED)
    device = get_device()

    # Data loading
    print("\n[1/6] Loading CIFAR-10 dataset...")
    train_loader, val_loader, test_loader, dataset_info = load_cifar10(
        DATA_DIR, val_ratio=VAL_RATIO, batch_size=BATCH_SIZE
    )

    # Verify loader shapes
    sample_imgs, sample_labels = next(iter(train_loader))
    print(f"\n  Batch image shape: {list(sample_imgs.shape)}")
    print(f"  Batch label shape: {list(sample_labels.shape)}")

    # Visualize samples
    print("\n[2/6] Visualizing samples...")
    visualize_samples(
        train_loader, CIFAR10_CLASSES,
        os.path.join(FIGURES_DIR, "training_samples.png"),
        title="Training Samples (with augmentation)",
    )

    # Class balance
    print("\n[3/6] Checking class balance (train split)...")
    check_class_balance(train_loader, CIFAR10_CLASSES)

    # Model
    print("\n[4/6] Building model...")
    model = CIFAR10CNN(num_classes=10).to(device)
    get_model_summary(model)

    # Training setup
    print("\n[5/6] Configuring training...")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    early_stopping = EarlyStopping(
        patience=PATIENCE,
        save_path=os.path.join(MODELS_DIR, "best_model.pth"),
    )

    print(f"  Optimizer:      Adam (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
    print(f"  Loss:           CrossEntropyLoss")
    print(f"  Scheduler:      ReduceLROnPlateau (factor=0.5, patience=3)")
    print(f"  Early stopping: patience={PATIENCE}")
    print(f"  Epochs:         {EPOCHS}")
    print(f"  Batch size:     {BATCH_SIZE}")

    # Training loop
    print(f"\n[6/6] Training...\n")
    print(f"{'Epoch':>7}  {'Train Loss':>10}  {'Train Acc':>9}  "
          f"{'Val Loss':>10}  {'Val Acc':>9}  {'LR':>10}  {'Time':>6}")
    print("-" * 75)

    history = []
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        elapsed = time.time() - epoch_start

        improved = ""
        if early_stopping.best_loss is None or val_loss < early_stopping.best_loss:
            improved = " *"

        stopped = early_stopping(val_loss, model)

        print(f"{epoch:>3}/{EPOCHS}  {train_loss:>10.4f}  {train_acc:>8.2f}%  "
              f"{val_loss:>10.4f}  {val_acc:>8.2f}%  {current_lr:>10.6f}  "
              f"{elapsed:>5.1f}s{improved}")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_acc": round(train_acc, 3),
            "val_acc": round(val_acc, 3),
            "lr": current_lr,
        })

        if stopped:
            print(f"\n  Early stopping triggered at epoch {epoch}.")
            break

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f}s ({total_time/60:.1f} min)")

    # Save final model
    final_path = os.path.join(MODELS_DIR, "final_model.pth")
    torch.save(model.state_dict(), final_path)
    print(f"  Final model saved: {final_path}")
    print(f"  Best model saved:  {early_stopping.save_path}")

    # Save training history
    history_path = os.path.join(LOGS_DIR, "training_history.csv")
    save_training_history(history, history_path)

    print("\nTraining pipeline complete. Run evaluate.py next.")


if __name__ == "__main__":
    main()
