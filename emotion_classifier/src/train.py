# src/train.py
"""
Training loop for EmotionClassifier on RAVDESS.
Uses M1 MPS acceleration, cosine LR schedule, and saves best checkpoint.
"""

import os
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Processor
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score
)
from tqdm import tqdm

from dataset import (
    load_and_filter_ravdess, split_dataset,
    EmotionDataset, LABEL_TO_EMOTION
)
from model import EmotionClassifier

# ── Config ─────────────────────────────────────────────────────────────────
CONFIG = {
    "model_name":              "facebook/wav2vec2-base",
    "n_classes":               4,
    "freeze_transformer_layers": 8,
    "dropout":                 0.3,
    "batch_size":              8,     # keep small for M1 RAM
    "epochs":                  15,
    "lr":                      3e-5,
    "weight_decay":            1e-4,
    "num_workers":             0,     # 0 is safest on macOS MPS
    "output_dir":              "../checkpoints",
    "seed":                    42,
}

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

def get_device():
    if torch.backends.mps.is_available():
        print("✓ Using MPS (M1 GPU)")
        return torch.device("mps")
    print("⚠ MPS not available — falling back to CPU")
    return torch.device("cpu")

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in tqdm(loader, desc="  Train", leave=False):
        input_values = batch["input_values"].to(device)
        labels       = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_values)
        loss   = criterion(logits, labels)
        loss.backward()

        # Gradient clipping — important for transformer fine-tuning
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        preds       = logits.argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total      += len(labels)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for batch in tqdm(loader, desc="  Eval ", leave=False):
        input_values = batch["input_values"].to(device)
        labels       = batch["label"].to(device)

        logits = model(input_values)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * len(labels)
        preds       = logits.argmax(dim=-1)
        correct    += (preds == labels).sum().item()
        total      += len(labels)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / total, correct / total, f1, all_preds, all_labels


def plot_confusion_matrix(labels, preds, output_dir):
    cm = confusion_matrix(labels, preds)
    emotion_names = [LABEL_TO_EMOTION[i] for i in range(4)]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=emotion_names, yticklabels=emotion_names, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix — Test Set")
    fig.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=150)
    print(f"Confusion matrix saved → {path}")


def plot_training_curves(train_losses, val_losses, val_f1s, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label="Train Loss", color="steelblue")
    ax1.plot(val_losses,   label="Val Loss",   color="orange")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(val_f1s, color="green", marker="o")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro F1")
    ax2.set_title("Validation Macro F1")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    fig.savefig(path, dpi=150)
    print(f"Training curves saved → {path}")


def main():
    set_seed(CONFIG["seed"])
    device = get_device()
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────
    samples = load_and_filter_ravdess()
    train_samples, val_samples, test_samples = split_dataset(samples)

    processor = Wav2Vec2Processor.from_pretrained(CONFIG["model_name"])

    train_ds = EmotionDataset(train_samples, processor)
    val_ds   = EmotionDataset(val_samples,   processor)
    test_ds  = EmotionDataset(test_samples,  processor)

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG["batch_size"],
        shuffle=True,  num_workers=CONFIG["num_workers"]
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=CONFIG["num_workers"]
    )
    test_loader = DataLoader(
        test_ds, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=CONFIG["num_workers"]
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = EmotionClassifier(
        n_classes=CONFIG["n_classes"],
        model_name=CONFIG["model_name"],
        freeze_transformer_layers=CONFIG["freeze_transformer_layers"],
        dropout=CONFIG["dropout"],
    ).to(device)

    # ── Optimizer + Scheduler ──────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"], eta_min=1e-6
    )
    criterion = nn.CrossEntropyLoss()

    # ── Training loop ──────────────────────────────────────────────────────
    best_val_f1   = 0.0
    train_losses, val_losses, val_f1s = [], [], []

    print("\n" + "="*50)
    print("TRAINING EMOTION CLASSIFIER")
    print("="*50)

    for epoch in range(CONFIG["epochs"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_acc, val_f1, _, _ = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_f1s.append(val_f1)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f}")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.3f} | Val F1: {val_f1:.3f}")

        # Save best checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            ckpt_path = os.path.join(CONFIG["output_dir"], "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ Best model saved (F1={val_f1:.3f})")

    # ── Test evaluation ────────────────────────────────────────────────────
    print("\n" + "="*50)
    print("TEST SET EVALUATION")
    print("="*50)

    model.load_state_dict(torch.load(
        os.path.join(CONFIG["output_dir"], "best_model.pt"),
        map_location=device
    ))
    _, test_acc, test_f1, test_preds, test_labels = evaluate(
        model, test_loader, criterion, device
    )

    print(f"\nTest Accuracy : {test_acc:.4f}")
    print(f"Test Macro F1 : {test_f1:.4f}")
    print("\nPer-class report:")
    emotion_names = [LABEL_TO_EMOTION[i] for i in range(4)]
    print(classification_report(test_labels, test_preds, target_names=emotion_names))

    # ── Save plots + config ────────────────────────────────────────────────
    plot_confusion_matrix(test_labels, test_preds, CONFIG["output_dir"])
    plot_training_curves(train_losses, val_losses, val_f1s, CONFIG["output_dir"])

    results = {
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "best_val_f1":   best_val_f1,
        "config":        CONFIG,
    }
    with open(os.path.join(CONFIG["output_dir"], "results.json"), "w") as f:
        json.dump(results, f, indent=4)
    print("\n✅ Training complete! All outputs in checkpoints/")


if __name__ == "__main__":
    main()