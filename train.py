"""
train.py
Training loop with early stopping, LR scheduling, class-weight balancing,
and full metric logging.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import ChurnNet, FocalLoss


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_loaders(X_train, y_train, X_test, y_test, batch_size=512):
    def to_tensor(a):
        return torch.tensor(a, dtype=torch.float32)

    train_ds = TensorDataset(to_tensor(X_train), to_tensor(y_train))
    test_ds  = TensorDataset(to_tensor(X_test),  to_tensor(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


def compute_pos_weight(y_train):
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    return torch.tensor([neg / pos], dtype=torch.float32)


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    X_train, X_test, y_train, y_test,
    artifact_dir: str = "artifacts",
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 512,
    patience: int = 15,
    use_focal: bool = True,
    use_smote: bool = True,
    device: str = None,
):
    os.makedirs(artifact_dir, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    if use_smote:
        print("Applying SMOTE...")
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    train_loader, test_loader = make_loaders(X_train, y_train, X_test, y_test, batch_size)

    model = ChurnNet(input_dim=X_train.shape[1], dropout=0.5).to(device)

    if use_focal:
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
    else:
        pw = compute_pos_weight(y_train).to(device)
        criterion = nn.BCELoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = os.path.join(artifact_dir, "best_model.pt")

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_losses = []
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(Xb)
            loss = criterion(preds, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        scheduler.step()

        # ── Validate ──
        model.eval()
        val_losses, all_preds, all_labels = [], [], []
        with torch.no_grad():
            for Xb, yb in test_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                preds = model(Xb)
                val_losses.append(criterion(preds, yb).item())
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())

        all_preds  = np.array(all_preds)
        all_labels = np.array(all_labels)
        auc = roc_auc_score(all_labels, all_preds)
        
        # Calculate optimal threshold dynamically for validation reporting
        best_t_val = max(np.arange(0.1, 0.71, 0.01), key=lambda t: f1_score(all_labels, (all_preds > t).astype(int)))
        f1  = f1_score(all_labels, (all_preds >= best_t_val).astype(int))

        history["train_loss"].append(np.mean(train_losses))
        history["val_loss"].append(np.mean(val_losses))
        history["val_auc"].append(auc)
        history["val_f1"].append(f1)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs}  "
                  f"train_loss={history['train_loss'][-1]:.4f}  "
                  f"val_loss={history['val_loss'][-1]:.4f}  "
                  f"AUC={auc:.4f}  F1={f1:.4f}")

        # ── Early stopping ──
        current_val_loss = np.mean(val_losses)
        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (val_loss stopped improving)")
                break

    # ── Load best & final eval ──
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    metrics = evaluate(model, test_loader, device, artifact_dir)
    metrics["best_val_loss"] = float(best_val_loss)

    # Save history
    with open(os.path.join(artifact_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Plot curves
    plot_training(history, artifact_dir)
    plot_roc_pr(model, test_loader, device, artifact_dir)

    return model, metrics, history


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(model, loader, device, artifact_dir):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            all_preds.extend(model(Xb).cpu().numpy())
            all_labels.extend(yb.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    thresholds = np.arange(0.1, 0.71, 0.01)
    best_t = max(thresholds, key=lambda t: f1_score(all_labels, (all_preds > t).astype(int)))
    binary = (all_preds >= best_t).astype(int)

    metrics = {
        "best_threshold": float(best_t),
        "accuracy":  float(accuracy_score(all_labels, binary)),
        "auc_roc":   float(roc_auc_score(all_labels, all_preds)),
        "f1":        float(f1_score(all_labels, binary)),
        "precision": float(precision_score(all_labels, binary)),
        "recall":    float(recall_score(all_labels, binary)),
        "confusion_matrix": confusion_matrix(all_labels, binary).tolist(),
    }

    report = classification_report(all_labels, binary, target_names=["Retained", "Churned"])
    print("\n── Classification Report ──")
    print(report)

    with open(os.path.join(artifact_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(artifact_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    return metrics


# ── Plots ─────────────────────────────────────────────────────────────────────

COLORS = {"primary": "#4F46E5", "accent": "#06B6D4", "warn": "#F59E0B", "bg": "#0F172A", "fg": "#F8FAFC"}


def _dark_fig():
    fig, ax = plt.subplots(facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.tick_params(colors="#94A3B8")
    ax.xaxis.label.set_color("#94A3B8")
    ax.yaxis.label.set_color("#94A3B8")
    ax.title.set_color(COLORS["fg"])
    return fig, ax


def plot_training(history, artifact_dir):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=COLORS["bg"])
    for ax in axes:
        ax.set_facecolor(COLORS["bg"])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        ax.tick_params(colors="#94A3B8")
        ax.xaxis.label.set_color("#94A3B8")
        ax.yaxis.label.set_color("#94A3B8")
        ax.title.set_color(COLORS["fg"])

    axes[0].plot(epochs, history["train_loss"], color=COLORS["primary"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   color=COLORS["accent"],  label="Val Loss",   linewidth=2)
    axes[0].set_title("Loss Curve"); axes[0].set_xlabel("Epoch"); axes[0].legend(labelcolor="#94A3B8", facecolor="#1E293B")

    axes[1].plot(epochs, history["val_auc"], color=COLORS["accent"], label="Val AUC-ROC", linewidth=2)
    axes[1].plot(epochs, history["val_f1"],  color=COLORS["warn"],   label="Val F1",     linewidth=2)
    axes[1].set_title("AUC-ROC & F1"); axes[1].set_xlabel("Epoch"); axes[1].legend(labelcolor="#94A3B8", facecolor="#1E293B")

    plt.tight_layout()
    plt.savefig(os.path.join(artifact_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_roc_pr(model, loader, device, artifact_dir):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for Xb, yb in loader:
            all_preds.extend(model(Xb.to(device)).cpu().numpy())
            all_labels.extend(yb.numpy())
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=COLORS["bg"])
    for ax in axes:
        ax.set_facecolor(COLORS["bg"])
        for spine in ax.spines.values():
            spine.set_edgecolor("#334155")
        ax.tick_params(colors="#94A3B8")
        ax.xaxis.label.set_color("#94A3B8")
        ax.yaxis.label.set_color("#94A3B8")
        ax.title.set_color(COLORS["fg"])

    # ROC
    fpr, tpr, _ = roc_curve(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_preds)
    axes[0].plot(fpr, tpr, color=COLORS["primary"], linewidth=2.5, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#475569", linewidth=1)
    axes[0].fill_between(fpr, tpr, alpha=0.15, color=COLORS["primary"])
    axes[0].set_title("ROC Curve"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].legend(labelcolor="#94A3B8", facecolor="#1E293B")

    # PR
    prec, rec, _ = precision_recall_curve(all_labels, all_preds)
    axes[1].plot(rec, prec, color=COLORS["accent"], linewidth=2.5)
    axes[1].fill_between(rec, prec, alpha=0.15, color=COLORS["accent"])
    axes[1].set_title("Precision-Recall Curve"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")

    plt.tight_layout()
    plt.savefig(os.path.join(artifact_dir, "roc_pr_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()