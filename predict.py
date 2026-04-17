"""
predict.py
Inference pipeline: load trained model, preprocess a new customer record,
return churn probability + intervention plan.
"""

import os
import json
import numpy as np
import torch
import pandas as pd
from model import ChurnNet
from preprocess import load_and_clean, engineer_features, encode_and_scale
from intervention import generate_plan, plan_to_dict


ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")


def load_model(artifact_dir: str = ARTIFACT_DIR, input_dim: int = None) -> ChurnNet:
    meta_path = os.path.join(artifact_dir, "model_meta.json")
    if input_dim is None:
        with open(meta_path) as f:
            input_dim = json.load(f)["input_dim"]

    model = ChurnNet(input_dim=input_dim)
    model.load_state_dict(
        torch.load(os.path.join(artifact_dir, "best_model.pt"), map_location="cpu")
    )
    model.eval()
    return model


def predict_single(customer_dict: dict, artifact_dir: str = ARTIFACT_DIR) -> dict:
    """
    Predict churn for a single customer dict and return full plan.

    customer_dict: raw CSV-style fields e.g.
        {"gender": "Male", "tenure": 3, "Contract": "Month-to-month", ...}
    """
    df = pd.DataFrame([customer_dict])

    # We need to add a dummy target column for the preprocessor
    from preprocess import TARGET_COL
    if TARGET_COL not in df.columns:
        df[TARGET_COL] = 0

    df = engineer_features(df)
    X, _, _ = encode_and_scale(df, fit=False, artifact_dir=artifact_dir)

    model = load_model(artifact_dir=artifact_dir, input_dim=X.shape[1])

    with torch.no_grad():
        prob = model(torch.tensor(X, dtype=torch.float32)).item()

    # Build features dict for intervention engine
    features = {
        "tenure":          customer_dict.get("tenure", 12),
        "contract":        customer_dict.get("Contract", "Month-to-month"),
        "monthly_charges": float(customer_dict.get("MonthlyCharges", 50.0)),
        "num_add_ons":     int(customer_dict.get("_num_add_ons", 0)),
        "has_internet":    customer_dict.get("InternetService", "DSL") not in ["No"],
        "tech_support":    customer_dict.get("TechSupport", "No"),
        "online_security": customer_dict.get("OnlineSecurity", "No"),
        "senior_citizen":  bool(customer_dict.get("SeniorCitizen", 0)),
    }

    plan = generate_plan(prob, features)
    result = plan_to_dict(plan)
    result["raw_probability"] = round(prob, 6)
    return result


def predict_batch(csv_path: str, artifact_dir: str = ARTIFACT_DIR) -> pd.DataFrame:
    """Run inference on an entire CSV file. Returns dataframe with churn_prob + risk_tier."""
    df = load_and_clean(csv_path)
    df_eng = engineer_features(df.copy())
    X, y, _ = encode_and_scale(df_eng, fit=False, artifact_dir=artifact_dir)

    model = load_model(artifact_dir=artifact_dir, input_dim=X.shape[1])

    with torch.no_grad():
        probs = model(torch.tensor(X, dtype=torch.float32)).numpy()

    threshold = 0.5
    metrics_path = os.path.join(artifact_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
            threshold = metrics.get("best_threshold", 0.5)

    df["churn_probability"] = probs
    df["predicted_churn"]   = (probs >= threshold).astype(int)
    df["risk_tier"] = pd.cut(
        probs,
        bins=[-0.001, 0.25, 0.50, 0.75, 1.001],
        labels=["Low", "Medium", "High", "Critical"],
    )
    return df


if __name__ == "__main__":
    # Quick smoke test
    # sample = {
    #     "gender": "Male", "SeniorCitizen": 0, "Partner": "No",
    #     "Dependents": "No", "tenure": 3, "PhoneService": "Yes",
    #     "MultipleLines": "No", "InternetService": "Fiber optic",
    #     "OnlineSecurity": "No", "OnlineBackup": "No",
    #     "DeviceProtection": "No", "TechSupport": "No",
    #     "StreamingTV": "No", "StreamingMovies": "No",
    #     "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    #     "PaymentMethod": "Electronic check",
    #     "MonthlyCharges": 85.0, "TotalCharges": "255.0",
    # }
    sample = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 72,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 20.0,
        "TotalCharges": "1440.0",
    }
    result = predict_single(sample)
    print(json.dumps(result, indent=2))