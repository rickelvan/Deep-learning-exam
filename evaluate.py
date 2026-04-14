"""
CIFAR-10 CNN Evaluation Script
CSC3218 Deep Learning Practical Exam

Loads the best saved model and produces:
  - Test accuracy, precision, recall, F1 score
  - Accuracy and loss curves
  - Confusion matrix
  - Sample predictions figure
  - Per-class classification report
  - Test metrics summary
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
)

sys.path.insert(0, os.path.dirname(__file__))
from model import CIFAR10CNN
from utils import (
    set_seed, get_device, load_cifar10, denormalize,
    load_training_history, CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "outputs", "figures")
METRICS_DIR = os.path.join(PROJECT_ROOT, "outputs", "metrics")
MODELS_DIR = os.path.join(PROJECT_ROOT, "outputs", "models")
LOGS_DIR = os.path.join(PROJECT_ROOT, "outputs", "logs")

BATCH_SIZE = 64
SEED = 42


def evaluate_model(model, loader, criterion, device):
    """Run full evaluation, returning loss, accuracy, all true labels and predictions."""
    model.eval()
    running_loss = 0.0
    all_true = []
    all_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            all_true.extend(labels.cpu().numpy())
            all_pred.extend(predicted.cpu().numpy())

    total = len(all_true)
    avg_loss = running_loss / total
    acc = accuracy_score(all_true, all_pred) * 100
    return avg_loss, acc, np.array(all_true), np.array(all_pred)


def plot_accuracy_curve(history, save_path):
    """Plot and save training/validation accuracy curves."""
    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc, "b-o", markersize=4, label="Training Accuracy")
    ax.plot(epochs, val_acc, "r-s", markersize=4, label="Validation Accuracy")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Training and Validation Accuracy", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_loss_curve(history, save_path):
    """Plot and save training/validation loss curves."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, "b-o", markersize=4, label="Training Loss")
    ax.plot(epochs, val_loss, "r-s", markersize=4, label="Validation Loss")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Training and Validation Loss", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    """Plot and save a labeled confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=45)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_sample_predictions(model, loader, classes, device, save_path, n=16):
    """Show a grid of test images with true vs predicted labels."""
    model.eval()
    images, labels = next(iter(loader))
    images_device = images[:n].to(device)
    labels = labels[:n]

    with torch.no_grad():
        outputs = model(images_device)
        _, preds = outputs.max(1)
    preds = preds.cpu()

    images_denorm = denormalize(images[:n])
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle("Sample Predictions (Test Set)", fontsize=14, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        if i < n:
            img = images_denorm[i].permute(1, 2, 0).numpy()
            img = np.clip(img, 0, 1)
            ax.imshow(img)

            true_label = classes[labels[i]]
            pred_label = classes[preds[i]]
            is_correct = labels[i] == preds[i]

            color = "green" if is_correct else "red"
            symbol = "\u2713" if is_correct else "\u2717"
            ax.set_title(
                f"True: {true_label}\nPred: {pred_label} {symbol}",
                fontsize=9, color=color, fontweight="bold",
            )
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def save_test_metrics(test_loss, test_acc, y_true, y_pred, classes, metrics_dir):
    """Save overall metrics and per-class classification report."""
    macro_prec = precision_score(y_true, y_pred, average="macro") * 100
    macro_rec = recall_score(y_true, y_pred, average="macro") * 100
    macro_f1 = f1_score(y_true, y_pred, average="macro") * 100

    summary = (
        f"CIFAR-10 CNN - Test Set Evaluation\n"
        f"{'='*45}\n"
        f"Test Loss:          {test_loss:.4f}\n"
        f"Test Accuracy:      {test_acc:.2f}%\n"
        f"Macro Precision:    {macro_prec:.2f}%\n"
        f"Macro Recall:       {macro_rec:.2f}%\n"
        f"Macro F1 Score:     {macro_f1:.2f}%\n"
        f"{'='*45}\n"
    )
    print(summary)

    metrics_path = os.path.join(metrics_dir, "test_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(summary)
    print(f"  Saved: {metrics_path}")

    report = classification_report(
        y_true, y_pred, target_names=classes, digits=4
    )
    report_path = os.path.join(metrics_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write("CIFAR-10 CNN - Per-Class Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
    print(f"  Saved: {report_path}")

    return {
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 2),
        "macro_precision": round(macro_prec, 2),
        "macro_recall": round(macro_rec, 2),
        "macro_f1": round(macro_f1, 2),
    }


def diagnose_fit(history, metrics):
    """Produce a short diagnosis of overfitting / underfitting / good fit."""
    if len(history) < 2:
        return "Insufficient training data for diagnosis."

    final_train_acc = history[-1]["train_acc"]
    final_val_acc = history[-1]["val_acc"]
    test_acc = metrics["test_accuracy"]

    gap = final_train_acc - final_val_acc
    val_losses = [h["val_loss"] for h in history]
    best_val_epoch = int(np.argmin(val_losses)) + 1
    total_epochs = len(history)

    lines = []
    lines.append(f"Training epochs completed: {total_epochs}")
    lines.append(f"Best validation loss at epoch: {best_val_epoch}")
    lines.append(f"Final train accuracy: {final_train_acc:.2f}%")
    lines.append(f"Final validation accuracy: {final_val_acc:.2f}%")
    lines.append(f"Test accuracy: {test_acc:.2f}%")
    lines.append(f"Train-Val accuracy gap: {gap:.2f}%")
    lines.append("")

    if gap > 15:
        lines.append("DIAGNOSIS: Significant overfitting detected.")
        lines.append("The model memorizes training data but fails to generalize.")
        lines.append("Recommendations: increase dropout, add more augmentation, reduce model size.")
    elif gap > 5:
        lines.append("DIAGNOSIS: Mild overfitting observed.")
        lines.append("The model generalizes reasonably but shows some memorization.")
        lines.append("The gap is manageable and regularization strategies are partially effective.")
    elif final_train_acc < 60:
        lines.append("DIAGNOSIS: Underfitting detected.")
        lines.append("The model has not learned enough features from the data.")
        lines.append("Recommendations: increase model capacity, train for more epochs, or reduce regularization.")
    else:
        lines.append("DIAGNOSIS: Good generalization.")
        lines.append("Training and validation performance are close, indicating effective regularization.")

    val_loss_trend = val_losses[-5:] if len(val_losses) >= 5 else val_losses
    if len(val_loss_trend) >= 3 and all(
        val_loss_trend[i] <= val_loss_trend[i + 1] for i in range(len(val_loss_trend) - 1)
    ):
        lines.append("Note: Validation loss was increasing in the last epochs, indicating the model should not train further.")

    return "\n".join(lines)


def main():
    print("=" * 70)
    print("  CIFAR-10 CNN Evaluation Pipeline")
    print("  CSC3218 Deep Learning Practical Exam")
    print("=" * 70)

    set_seed(SEED)
    device = get_device()

    # Load data
    print("\n[1/7] Loading test data...")
    _, val_loader, test_loader, _ = load_cifar10(
        DATA_DIR, val_ratio=0.1, batch_size=BATCH_SIZE
    )

    # Load best model
    print("\n[2/7] Loading best model checkpoint...")
    model = CIFAR10CNN(num_classes=10).to(device)
    best_path = os.path.join(MODELS_DIR, "best_model.pth")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    print(f"  Loaded: {best_path}")

    criterion = nn.CrossEntropyLoss()

    # Evaluate on validation and test sets
    print("\n[3/7] Running evaluation...")
    val_loss, val_acc, _, _ = evaluate_model(model, val_loader, criterion, device)
    test_loss, test_acc, y_true, y_pred = evaluate_model(model, test_loader, criterion, device)

    print(f"  Validation Loss: {val_loss:.4f}  |  Validation Acc: {val_acc:.2f}%")
    print(f"  Test Loss:       {test_loss:.4f}  |  Test Acc:       {test_acc:.2f}%")

    # Save metrics
    print("\n[4/7] Computing and saving metrics...")
    metrics = save_test_metrics(test_loss, test_acc, y_true, y_pred, CIFAR10_CLASSES, METRICS_DIR)

    # Load training history and plot curves
    print("\n[5/7] Generating training curves...")
    history_path = os.path.join(LOGS_DIR, "training_history.csv")
    history = load_training_history(history_path)

    plot_accuracy_curve(history, os.path.join(FIGURES_DIR, "accuracy_curve.png"))
    plot_loss_curve(history, os.path.join(FIGURES_DIR, "loss_curve.png"))

    # Confusion matrix
    print("\n[6/7] Generating confusion matrix...")
    plot_confusion_matrix(
        y_true, y_pred, CIFAR10_CLASSES,
        os.path.join(FIGURES_DIR, "confusion_matrix.png"),
    )

    # Sample predictions
    print("\n[7/7] Generating sample predictions figure...")
    plot_sample_predictions(
        model, test_loader, CIFAR10_CLASSES, device,
        os.path.join(FIGURES_DIR, "sample_predictions.png"), n=16,
    )

    # Diagnosis
    print("\n" + "=" * 70)
    print("  Overfitting / Underfitting Diagnosis")
    print("=" * 70)
    diagnosis = diagnose_fit(history, metrics)
    print(diagnosis)

    diagnosis_path = os.path.join(METRICS_DIR, "fit_diagnosis.txt")
    with open(diagnosis_path, "w") as f:
        f.write("Overfitting / Underfitting Diagnosis\n")
        f.write("=" * 50 + "\n\n")
        f.write(diagnosis)
    print(f"\n  Saved: {diagnosis_path}")

    print("\n" + "=" * 70)
    print("  Evaluation complete. All outputs saved.")
    print("=" * 70)


if __name__ == "__main__":
    main()
