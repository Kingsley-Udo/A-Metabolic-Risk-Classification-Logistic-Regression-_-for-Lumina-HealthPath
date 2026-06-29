"""
Lumina HealthPath — Synthetic Patient Dataset Generator
==========================================================
Generates a clinically-realistic synthetic dataset of 50,000 anonymized
patient records for the metabolic risk classification capstone project.

Design principles:
- Features are correlated the way real metabolic markers are (e.g. BMI,
  glucose, waist circumference, and triglycerides tend to move together).
- The 'High Risk' label is generated from an underlying *latent risk score*
  built from a weighted combination of features plus noise — not an
  arbitrary random assignment. This means a Logistic Regression model
  trained on it will recover meaningful, clinically-sane coefficients.
- Realistic missingness (MAR - missing at random conditioned on age/visit
  type) is injected into a few columns to justify the imputation phase.
- Mild class imbalance (~18% High Risk) mirrors real screening populations,
  motivating the class_weight='balanced' and Recall-first constraints.
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_PATIENTS = 50_000

rng = np.random.default_rng(RANDOM_STATE)

# ----------------------------------------------------------------------
# 1. Demographic backbone
# ----------------------------------------------------------------------
patient_id = [f"LHP-{100000 + i}" for i in range(N_PATIENTS)]

age = rng.normal(loc=47, scale=14, size=N_PATIENTS)
age = np.clip(age, 18, 90)

sex = rng.choice(["Female", "Male"], size=N_PATIENTS, p=[0.52, 0.48])

# ----------------------------------------------------------------------
# 2. Correlated metabolic markers
# ----------------------------------------------------------------------
# We build BMI, waist circumference, and resting heart rate from a shared
# latent "adiposity" factor so they move together realistically.
adiposity_factor = rng.normal(0, 1, N_PATIENTS)

bmi = 26 + 4.0 * adiposity_factor + rng.normal(0, 2.2, N_PATIENTS)
bmi += (age - 47) * 0.03  # mild upward drift with age
bmi = np.clip(bmi, 15, 55)

waist_circumference_cm = 90 + 9 * adiposity_factor + rng.normal(0, 5, N_PATIENTS)
waist_circumference_cm = np.clip(waist_circumference_cm, 60, 160)

# Glucose correlates with adiposity and age, plus its own noise
glucose_mg_dl = (
    95
    + 9 * adiposity_factor
    + 0.35 * (age - 47)
    + rng.normal(0, 10, N_PATIENTS)
)
glucose_mg_dl = np.clip(glucose_mg_dl, 65, 260)

# Triglycerides correlate with adiposity & glucose
triglycerides_mg_dl = (
    120
    + 18 * adiposity_factor
    + 0.6 * (glucose_mg_dl - 95)
    + rng.normal(0, 25, N_PATIENTS)
)
triglycerides_mg_dl = np.clip(triglycerides_mg_dl, 40, 600)

# HDL cholesterol is *inversely* related to adiposity (protective factor)
hdl_cholesterol_mg_dl = (
    55
    - 5 * adiposity_factor
    + rng.normal(0, 8, N_PATIENTS)
)
hdl_cholesterol_mg_dl = np.clip(hdl_cholesterol_mg_dl, 20, 100)

systolic_bp = (
    118
    + 6 * adiposity_factor
    + 0.25 * (age - 47)
    + rng.normal(0, 9, N_PATIENTS)
)
systolic_bp = np.clip(systolic_bp, 90, 200)

resting_heart_rate = (
    72
    + 3 * adiposity_factor
    + rng.normal(0, 7, N_PATIENTS)
)
resting_heart_rate = np.clip(resting_heart_rate, 45, 130)

# ----------------------------------------------------------------------
# 3. Wearable-derived activity metrics (protective factor — inversely
#    related to adiposity, since more active patients tend to carry less
#    metabolic risk)
# ----------------------------------------------------------------------
daily_steps = (
    7500
    - 1400 * adiposity_factor
    + rng.normal(0, 1800, N_PATIENTS)
)
daily_steps = np.clip(daily_steps, 500, 22000)

active_minutes_per_week = (
    150
    - 35 * adiposity_factor
    + rng.normal(0, 40, N_PATIENTS)
)
active_minutes_per_week = np.clip(active_minutes_per_week, 0, 600)

sleep_hours_avg = (
    7.0
    - 0.25 * adiposity_factor
    + rng.normal(0, 0.8, N_PATIENTS)
)
sleep_hours_avg = np.clip(sleep_hours_avg, 3, 11)

# ----------------------------------------------------------------------
# 4. Family history & smoking status (categorical clinical risk factors)
# ----------------------------------------------------------------------
family_history_diabetes = rng.choice([0, 1], size=N_PATIENTS, p=[0.72, 0.28])
smoker = rng.choice([0, 1], size=N_PATIENTS, p=[0.83, 0.17])

# ----------------------------------------------------------------------
# 5. Latent risk score -> probability -> binary label
# ----------------------------------------------------------------------
# Standardize the raw contributing features before combining, so each
# weight below reflects a genuine, comparable clinical contribution
# (this mirrors how real logistic risk scores are constructed).
def z(x):
    return (x - np.mean(x)) / np.std(x)

latent_score = (
    1.05 * z(glucose_mg_dl)
    + 0.85 * z(bmi)
    + 0.55 * z(waist_circumference_cm)
    + 0.45 * z(triglycerides_mg_dl)
    - 0.50 * z(hdl_cholesterol_mg_dl)
    + 0.40 * z(systolic_bp)
    - 0.35 * z(daily_steps)
    - 0.20 * z(active_minutes_per_week)
    + 0.30 * family_history_diabetes
    + 0.25 * smoker
    + 0.015 * (age - 47)
    + rng.normal(0, 1.0, N_PATIENTS)  # irreducible clinical noise
)

# Convert latent score to probability via sigmoid, then calibrate the
# intercept so prevalence lands close to ~18% High Risk (realistic for
# an early-screening population).
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Search for an intercept that yields ~18% positive rate
target_prevalence = 0.18
lo, hi = -10, 10
for _ in range(60):
    mid = (lo + hi) / 2
    p = sigmoid(latent_score + mid)
    if p.mean() > target_prevalence:
        hi = mid
    else:
        lo = mid
intercept = (lo + hi) / 2

risk_probability = sigmoid(latent_score + intercept)
risk_label = (rng.uniform(0, 1, N_PATIENTS) < risk_probability).astype(int)

# ----------------------------------------------------------------------
# 6. Assemble dataframe
# ----------------------------------------------------------------------
df = pd.DataFrame({
    "patient_id": patient_id,
    "age": np.round(age, 1),
    "sex": sex,
    "bmi": np.round(bmi, 2),
    "waist_circumference_cm": np.round(waist_circumference_cm, 1),
    "glucose_mg_dl": np.round(glucose_mg_dl, 1),
    "triglycerides_mg_dl": np.round(triglycerides_mg_dl, 1),
    "hdl_cholesterol_mg_dl": np.round(hdl_cholesterol_mg_dl, 1),
    "systolic_bp": np.round(systolic_bp, 1),
    "resting_heart_rate": np.round(resting_heart_rate, 1),
    "daily_steps": np.round(daily_steps).astype(int),
    "active_minutes_per_week": np.round(active_minutes_per_week, 1),
    "sleep_hours_avg": np.round(sleep_hours_avg, 2),
    "family_history_diabetes": family_history_diabetes,
    "smoker": smoker,
    "risk_category": np.where(risk_label == 1, "High Risk", "Stable"),
})

# ----------------------------------------------------------------------
# 7. Inject realistic missingness (Missing At Random conditioned on age
#    and a simulated "visit_type" — wearable sync gaps and skipped labs
#    are common in real remote-monitoring datasets)
# ----------------------------------------------------------------------
missing_mask_steps = rng.uniform(0, 1, N_PATIENTS) < (0.03 + 0.0015 * np.clip(age - 60, 0, None))
df.loc[missing_mask_steps, "daily_steps"] = np.nan

missing_mask_sleep = rng.uniform(0, 1, N_PATIENTS) < 0.025
df.loc[missing_mask_sleep, "sleep_hours_avg"] = np.nan

missing_mask_trig = rng.uniform(0, 1, N_PATIENTS) < 0.04  # lab sometimes not drawn
df.loc[missing_mask_trig, "triglycerides_mg_dl"] = np.nan

missing_mask_hdl = rng.uniform(0, 1, N_PATIENTS) < 0.035
df.loc[missing_mask_hdl, "hdl_cholesterol_mg_dl"] = np.nan

missing_mask_active = rng.uniform(0, 1, N_PATIENTS) < 0.03
df.loc[missing_mask_active, "active_minutes_per_week"] = np.nan

# Shuffle row order so it doesn't look generated in sequential blocks
df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

# ----------------------------------------------------------------------
# 8. Save
# ----------------------------------------------------------------------
output_path = "/home/claude/lumina-healthpath/data/lumina_patient_records.csv"
df.to_csv(output_path, index=False)

print(f"Saved {len(df):,} records to {output_path}")
print("\nClass balance:")
print(df["risk_category"].value_counts())
print(f"\nHigh Risk prevalence: {(df['risk_category'] == 'High Risk').mean():.3%}")
print("\nMissing values per column:")
print(df.isna().sum()[df.isna().sum() > 0])
print("\nSample rows:")
print(df.head())
