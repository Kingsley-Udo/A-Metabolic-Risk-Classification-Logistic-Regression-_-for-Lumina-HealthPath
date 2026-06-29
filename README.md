# Lumina HealthPath — Metabolic Risk Classification (Logistic Regression)

A capstone data science project that replaces manual clinical screening with an interpretable, audit-ready **Logistic Regression** model for classifying patients as `High Risk` or `Stable` based on metabolic markers.

---

## 📋 Business Problem

**Lumina HealthPath**, a HealthTech & Preventative Diagnostics scale-up (Series B, $25M raised, 200+ partner hospitals), currently relies on **manual clinical review** and fragmented Excel `if-else` thresholds to flag patients at risk of metabolic complications. This process is slow, expensive, and doesn't scale — and the company expects a **500% increase in patient data** next quarter.

This project builds a statistically grounded, interpretable classification model to automate the initial screening step while meeting strict patient-safety and auditability requirements.

## 🎯 Project Constraints

| Constraint | Requirement |
|---|---|
| Model family | Logistic Regression only — must be interpretable for medical auditors |
| Minimum Recall (High Risk class) | ≥ 0.85 |
| Missing data | Handled without introducing significant bias |
| Feature scaling | Standardized prior to training |
| Required artifact | Confusion Matrix (False Positives vs. False Negatives) |

## 📊 Dataset

> **Note:** The original business brief references a live 50,000-record dataset in Lumina's PostgreSQL warehouse. That dataset was not available, so a **synthetic dataset of equivalent size and structure** (`data/lumina_patient_records.csv`) was generated for this capstone. It was built so that:
> - Metabolic markers (BMI, glucose, waist circumference, triglycerides, HDL, blood pressure) are **realistically correlated**, not independent random noise.
> - The risk label is generated from a **clinically weighted combination of features plus noise** — not assigned arbitrarily — so the resulting model coefficients behave the way they would on real clinical data.
> - Realistic **missingness** (~2.5%–4% per column, mimicking skipped labs and wearable sync gaps) is injected to make the imputation step meaningful.
> - Class balance mirrors a real screening population (~18% High Risk / 82% Stable).
>
> Full generation logic: [`data/generate_dataset.py`](data/generate_dataset.py)

| File | Description |
|---|---|
| `data/lumina_patient_records.csv` | 50,000 synthetic patient records, 15 features + target |
| `data/generate_dataset.py` | Reproducible script that generates the dataset (seeded, `random_state=42`) |

**Features:** age, sex, BMI, waist circumference, glucose, triglycerides, HDL cholesterol, systolic BP, resting heart rate, daily steps, active minutes/week, average sleep hours, family history of diabetes, smoking status.

**Target:** `risk_category` — `High Risk` or `Stable`

## 🧠 Methodology

1. **EDA & Data Quality Audit** — descriptive statistics, missing-value audit, outlier inspection, feature correlation heatmap, multicollinearity check.
2. **Preprocessing** — train/test split (stratified, 80/20) performed *before* any transformation → median imputation (fit on train only) → `StandardScaler` (fit on train only), preventing data leakage.
3. **Model Training** — `LogisticRegression(class_weight='balanced', solver='liblinear')`, with a regularization (`C`) sweep logged for transparency.
4. **Threshold Tuning** — classification threshold selected via the Precision-Recall curve to satisfy the **0.85 Recall floor** while maximizing Precision.
5. **Evaluation** — confusion matrix, precision-recall curve, ROC-AUC, and a direct comparison against a reconstructed legacy `if-else` baseline.
6. **Interpretability** — every coefficient mapped back to its clinical feature, converted to an odds ratio, and checked against expected clinical direction (e.g., higher glucose → higher risk; higher HDL → lower risk).

## ✅ Results

| Metric | Result | Target |
|---|---|---|
| Recall (High Risk) | **0.850** | ≥ 0.85 ✅ |
| Precision (High Risk) | 0.554 | — |
| False Negative Rate | **14.99%** | < 15% ✅ |
| ROC-AUC | 0.932 | — |
| Legacy if-else Recall (baseline) | 0.631 | Beaten by final model ✅ |

The final model **meaningfully outperforms the legacy threshold logic** on Recall — the metric that matters most for patient safety — while remaining fully interpretable for clinical and compliance audit.

## 📁 Repository Structure

```
lumina-healthpath/
├── data/
│   ├── generate_dataset.py          # Reproducible synthetic data generator
│   └── lumina_patient_records.csv   # 50,000-row patient dataset
├── notebooks/
│   └── Lumina_HealthPath_Risk_Classification.ipynb   # Full end-to-end pipeline
│       (model performance report → Section 3.5, coefficient/odds-ratio report → Section 4.1)
└── README.md
```

## 🚀 How to Run

```bash
# Clone the repository
git clone <your-repo-url>
cd lumina-healthpath

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# (Optional) Regenerate the dataset from scratch
python data/generate_dataset.py

# Launch the notebook
jupyter notebook notebooks/Lumina_HealthPath_Risk_Classification.ipynb
```

## 🛠️ Tech Stack

- **Python** — pandas, numpy
- **scikit-learn** — `LogisticRegression`, `StandardScaler`, `SimpleImputer`, metrics
- **matplotlib / seaborn** — visualizations (confusion matrix, PR curve, ROC curve, correlation heatmap)
- **Jupyter** — primary deliverable environment

## 📌 Key Takeaways

- Logistic Regression, properly tuned (class weighting + threshold selection), can satisfy strict Recall constraints **without sacrificing interpretability** — directly addressing the medical-auditor requirement.
- Data leakage was avoided throughout by strictly separating train-only fitting (imputer, scaler) from test-set transformation.
- The model's coefficient directions align with established clinical understanding of metabolic syndrome risk factors, supporting its credibility as a screening tool (not a diagnostic or causal claim).

---

*Capstone project — Data Science course submission.*
