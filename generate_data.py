import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 2000

age = np.random.randint(16, 35, n)
attendance_rate = np.clip(np.random.normal(75, 15, n), 0, 100).round(1)
gpa = np.clip(np.random.normal(2.7, 0.8, n), 0, 4.0).round(2)
study_hours_per_week = np.clip(np.random.normal(12, 6, n), 0, 60).round(1)
assignments_submitted_pct = np.clip(np.random.normal(70, 20, n), 0, 100).round(1)
prior_failures = np.random.choice([0, 0, 0, 1, 1, 2, 3], n)

gender = np.random.choice(["M", "F", "Other"], n, p=[0.48, 0.48, 0.04])
family_income_band = np.random.choice(["low", "medium", "high"], n, p=[0.3, 0.5, 0.2])
parental_education = np.random.choice(["high_school", "bachelors", "masters", "phd"], n, p=[0.35, 0.35, 0.2, 0.1])
employment_status = np.random.choice(["full_time", "part_time", "unemployed"], n, p=[0.25, 0.35, 0.4])
internet_access = np.random.choice(["yes", "no"], n, p=[0.85, 0.15])

logits = (
    6.5
    + 0.02 * age
    - 0.05 * attendance_rate
    - 1.0 * gpa
    - 0.03 * study_hours_per_week
    - 0.02 * assignments_submitted_pct
    + 0.5 * prior_failures
    + 0.4 * (family_income_band == "low").astype(int)
    + 0.3 * (employment_status == "full_time").astype(int)
    - 0.3 * (internet_access == "yes").astype(int)
    + np.random.normal(0, 0.3, n)
)
prob = 1 / (1 + np.exp(-logits))
dropout = (prob > 0.5).astype(int)

df = pd.DataFrame({
    "age": age,
    "attendance_rate": attendance_rate,
    "gpa": gpa,
    "study_hours_per_week": study_hours_per_week,
    "assignments_submitted_pct": assignments_submitted_pct,
    "prior_failures": prior_failures,
    "gender": gender,
    "family_income_band": family_income_band,
    "parental_education": parental_education,
    "employment_status": employment_status,
    "internet_access": internet_access,
    "dropout": dropout
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/student_data.csv", index=False)
print(f"Generated {len(df)} records. Dropout rate: {dropout.mean():.2%}")
