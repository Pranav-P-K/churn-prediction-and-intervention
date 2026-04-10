# 🛡️ ChurnGuard — Deep Tabular Churn Prediction & Intervention System

> **Course**: BCSE332L – Deep Learning  
> **Team**: S Karthikeyan (23BLC1200) · Pranav P K (23BLC1268) · Divya Ranjith (23BLC1291)  
> **Faculty**: Dr. Vijayarajan R

---

## Overview

ChurnGuard is an **end-to-end churn prediction pipeline** that:
1. Trains a deep residual neural network (PyTorch) on the IBM Telco Customer Churn dataset
2. Evaluates it against classical baselines with full metrics (AUC-ROC, F1, Precision, Recall)
3. Maps churn risk scores to **actionable retention interventions** via a rule-based engine
4. Exposes everything through a **Streamlit dashboard** for interactive demos

---

## Project Structure

```
churn_project/
├── src/
│   ├── preprocess.py       # Data cleaning, feature engineering, encoding, scaling
│   ├── model.py            # ChurnNet – deep residual MLP + Focal Loss (PyTorch)
│   ├── train.py            # Training loop, early stopping, LR scheduling, plots
│   ├── predict.py          # Inference pipeline (single + batch)
│   └── intervention.py     # Rule-based intervention recommendation engine
├── app.py                  # Streamlit dashboard
├── run_training.py         # Entry point: download data → train → save artifacts
├── requirements.txt
└── README.md
```

After training, an `artifacts/` directory is created:
```
artifacts/
├── best_model.pt           # Best checkpoint (by validation AUC)
├── model_meta.json         # Input dimension + feature list
├── scaler.pkl              # StandardScaler
├── imputer.pkl             # Median imputer
├── label_encoders.pkl      # LabelEncoders per categorical column
├── metrics.json            # Final evaluation metrics
├── history.json            # Per-epoch loss / AUC / F1
├── classification_report.txt
├── training_curves.png     # Loss + AUC/F1 over epochs
└── roc_pr_curves.png       # ROC and Precision-Recall curves
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python run_training.py
# Options:
#   --epochs 150     (default: 100)
#   --lr 0.0005      (default: 0.001)
#   --patience 20    (default: 15)
#   --no_focal       (use BCE loss instead of Focal Loss)
```
This will automatically download the Telco dataset on first run.

### 3. Launch the dashboard
```bash
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

## Model Architecture — ChurnNet

```
Input (25 features)
    ↓
Linear(25 → 256) + BatchNorm + GELU + Dropout(0.3)
    ↓
ResidualBlock(256) × 2     ← skip connections for stability
    ↓
Linear(256 → 256) + BatchNorm + GELU + Dropout
Linear(256 → 128) + BatchNorm + GELU + Dropout
Linear(128 → 128) + BatchNorm + GELU + Dropout
Linear(128 → 64)  + BatchNorm + GELU + Dropout
    ↓
Linear(64 → 32) + GELU
Linear(32 → 1)  + Sigmoid
    ↓
Churn Probability ∈ [0, 1]
```

**Training recipe**:
- Loss: Focal Loss (α=0.25, γ=2.0) — handles class imbalance
- Optimiser: AdamW (weight_decay=1e-4)
- Scheduler: Cosine Annealing LR
- Early stopping on validation AUC (patience=15)
- Gradient clipping (max_norm=1.0)

---

## Intervention Engine

Risk tiers and actions:

| Tier | Probability | Urgency | Key Actions |
|------|-------------|---------|-------------|
| 🔴 Critical | ≥ 0.75 | Immediate | Escalate to Retention Specialist within 24h |
| 🟠 High | 0.50–0.75 | 72 hours | Discount offer, proactive support call |
| 🟡 Medium | 0.25–0.50 | Weekly | Nurture campaign, feature education |
| 🟢 Low | < 0.25 | Standard | Routine engagement |

Rules fire based on: contract type, monthly charges, tenure, add-ons, senior status, tech support usage.

---

## Feature Engineering

| Feature | Description |
|---------|-------------|
| `ChargePerMonth` | TotalCharges / tenure (spend rate) |
| `TenureGroup` | Binned tenure: 0–12, 13–24, 25–48, 49–72 months |
| `HasStreamingServices` | Binary: TV or Movies streaming active |
| `HasSecurityServices` | Binary: Security or Device Protection active |
| `NumAddOns` | Count of 6 possible add-on services |

---

## Dataset

**IBM Telco Customer Churn** — 7,043 customers, 21 features  
Source: [IBM GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)

- Churn rate ≈ 26.5% (class imbalance handled by Focal Loss)
- Train/Test split: 80/20 stratified

---

## Expected Results

| Metric | Expected Range |
|--------|----------------|
| AUC-ROC | 0.84 – 0.88 |
| Accuracy | 0.80 – 0.83 |
| F1 (Churn) | 0.62 – 0.68 |
| Recall (Churn) | 0.72 – 0.80 |

---

## Usage — Batch Inference

```python
from src.predict import predict_batch

df = predict_batch("data/new_customers.csv")
# Returns dataframe with: churn_probability, predicted_churn, risk_tier
high_risk = df[df["risk_tier"].isin(["Critical", "High"])]
```

## Usage — Single Customer

```python
from src.predict import predict_single

result = predict_single({
    "gender": "Female", "SeniorCitizen": 0, "tenure": 2,
    "Contract": "Month-to-month", "MonthlyCharges": 79.5,
    "InternetService": "Fiber optic", "TechSupport": "No",
    "OnlineSecurity": "No", "TotalCharges": "159.0",
    # ... other fields
})
print(result["risk_tier"])          # "High"
print(result["interventions"][0])   # First recommended action
```