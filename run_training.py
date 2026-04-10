"""
run_training.py
Entry point: downloads Telco dataset → preprocesses → trains ChurnNet → saves artifacts.

Usage:
    python run_training.py
    python run_training.py --epochs 150 --lr 0.0005
"""

import argparse
import os
import sys
import json
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import prepare_data
from train import train

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_DIR     = "data"
ARTIFACT_DIR = "artifacts"


def download_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, "telco_churn.csv")
    if not os.path.exists(path):
        print(f"Downloading Telco dataset → {path}")
        urllib.request.urlretrieve(DATASET_URL, path)
        print("Download complete.")
    else:
        print(f"Dataset already exists at {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=100)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int,   default=512)
    parser.add_argument("--patience",   type=int,   default=15)
    parser.add_argument("--no_focal",   action="store_true")
    args = parser.parse_args()

    csv_path = download_dataset()

    print("\n── Preprocessing ──")
    X_train, X_test, y_train, y_test, feature_cols = prepare_data(
        csv_path, artifact_dir=ARTIFACT_DIR
    )
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"Churn rate (train): {y_train.mean():.2%}")

    # Save metadata needed by inference
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    with open(os.path.join(ARTIFACT_DIR, "model_meta.json"), "w") as f:
        json.dump({"input_dim": X_train.shape[1], "feature_cols": feature_cols}, f, indent=2)

    print("\n── Training ChurnNet ──")
    model, metrics, history = train(
        X_train, X_test, y_train, y_test,
        artifact_dir=ARTIFACT_DIR,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        patience=args.patience,
        use_focal=not args.no_focal,
    )

    print("\n── Final Metrics ──")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}")

    cm = metrics["confusion_matrix"]
    print(f"\n  Confusion Matrix:\n"
          f"    TN={cm[0][0]}  FP={cm[0][1]}\n"
          f"    FN={cm[1][0]}  TP={cm[1][1]}")

    print(f"\n✅ Artifacts saved to ./{ARTIFACT_DIR}/")
    print("   Run: streamlit run app.py   to launch the dashboard")


if __name__ == "__main__":
    main()