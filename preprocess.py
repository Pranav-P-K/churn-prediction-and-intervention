"""
preprocess.py
Data loading, cleaning, and feature engineering for Telco churn dataset.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
import os

# ── Column definitions ────────────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

NUMERICAL_COLS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
]

TARGET_COL = "Churn"


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # Drop customerID – not a feature
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # Ensure numeric columns are actually numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    # Encode target
    df[TARGET_COL] = (df[TARGET_COL].str.strip().str.lower() == "yes").astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Derived numeric features
    df["ChargePerMonth"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=[0, 1, 2, 3],
        include_lowest=True,
    ).astype(float)
    df["HasStreamingServices"] = (
        (df["StreamingTV"] == "Yes") | (df["StreamingMovies"] == "Yes")
    ).astype(int)
    df["HasSecurityServices"] = (
        (df["OnlineSecurity"] == "Yes") | (df["DeviceProtection"] == "Yes")
    ).astype(int)
    df["NumAddOns"] = (
        (df["OnlineSecurity"] == "Yes").astype(int)
        + (df["OnlineBackup"] == "Yes").astype(int)
        + (df["DeviceProtection"] == "Yes").astype(int)
        + (df["TechSupport"] == "Yes").astype(int)
        + (df["StreamingTV"] == "Yes").astype(int)
        + (df["StreamingMovies"] == "Yes").astype(int)
    )

    return df


def encode_and_scale(df: pd.DataFrame, fit: bool = True, artifact_dir: str = "artifacts"):
    """
    Encode categoricals + scale numerics.
    If fit=True → fit and save encoders/scaler.
    If fit=False → load saved encoders/scaler and transform.
    Returns (X_array, y_array, feature_names)
    """
    os.makedirs(artifact_dir, exist_ok=True)
    df = df.copy()

    extra_num = ["ChargePerMonth", "TenureGroup", "HasStreamingServices",
                 "HasSecurityServices", "NumAddOns"]
    all_num = NUMERICAL_COLS + [c for c in extra_num if c in df.columns]
    all_cat = [c for c in CATEGORICAL_COLS if c in df.columns]

    # Impute numerics
    imputer_path = os.path.join(artifact_dir, "imputer.pkl")
    if fit:
        imputer = SimpleImputer(strategy="median")
        df[all_num] = imputer.fit_transform(df[all_num])
        joblib.dump(imputer, imputer_path)
    else:
        imputer = joblib.load(imputer_path)
        df[all_num] = imputer.transform(df[all_num])

    # Encode categoricals
    encoders = {}
    enc_path = os.path.join(artifact_dir, "label_encoders.pkl")
    if fit:
        for col in all_cat:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        joblib.dump(encoders, enc_path)
    else:
        encoders = joblib.load(enc_path)
        for col in all_cat:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x, le=le: le.transform([x])[0]
                if x in le.classes_
                else 0
            )

    feature_cols = all_num + all_cat
    X = df[feature_cols].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32) if TARGET_COL in df.columns else None

    # Scale
    scaler_path = os.path.join(artifact_dir, "scaler.pkl")
    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        X = scaler.transform(X)

    return X, y, feature_cols


def prepare_data(csv_path: str, artifact_dir: str = "artifacts", test_size: float = 0.2):
    df = load_and_clean(csv_path)
    df = engineer_features(df)
    X, y, feature_cols = encode_and_scale(df, fit=True, artifact_dir=artifact_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test, feature_cols