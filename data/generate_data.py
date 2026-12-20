"""
STEP 0 - Create the dataset
---------------------------
This script creates a realistic dataset of 1,000 students and saves it as
data/student_data.csv.

Why generate data? It lets you start right away, and because we know the
"hidden rules" used to make the scores, we can later check whether our model
learned them. Later you can swap in a real dataset (see README).

On purpose, the data is a little "dirty" (some missing values and duplicate
rows), because real-world data is always dirty and cleaning it is a key ML skill.

Run:  python data/generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

# A fixed seed means you get the SAME random numbers every time you run this.
# This makes your results reproducible (very important in ML).
rng = np.random.default_rng(seed=42)
N = 1000  # number of students

# ---- 1. Create the input features (the "X") ---------------------------------
study_hours = rng.normal(15, 7, N).clip(0, 40).round(1)          # hours per week
attendance = rng.normal(80, 12, N).clip(40, 100).round(1)        # percent
previous_score = rng.normal(65, 15, N).clip(30, 100).round(0)    # last exam (out of 100)
sleep_hours = rng.normal(7, 1.2, N).clip(4, 10).round(1)         # hours per night
tuition_sessions = rng.integers(0, 13, N)                        # sessions per month
extracurricular = rng.choice(["Yes", "No"], N, p=[0.4, 0.6])
internet_access = rng.choice(["Yes", "No"], N, p=[0.85, 0.15])
parental_education = rng.choice(
    ["School", "Graduate", "Postgraduate"], N, p=[0.45, 0.40, 0.15]
)

# ---- 2. Create the target (the "y") using hidden rules ------------------------
# These are the rules the model will try to discover on its own.
parent_bonus = pd.Series(parental_education).map(
    {"School": 0, "Graduate": 2, "Postgraduate": 4}
).to_numpy()

final_score = (
    10
    + 0.60 * study_hours               # more study  -> higher score
    + 0.25 * attendance                # more classes -> higher score
    + 0.35 * previous_score            # good students stay good
    - 1.0 * (sleep_hours - 7.5) ** 2   # too little OR too much sleep hurts
    + 0.80 * tuition_sessions
    + np.where(internet_access == "Yes", 2, 0)
    + np.where(extracurricular == "Yes", 1, 0)
    + parent_bonus
    + rng.normal(0, 5, N)              # random noise: life is unpredictable!
).clip(0, 100).round(0)

df = pd.DataFrame(
    {
        "study_hours_per_week": study_hours,
        "attendance_percent": attendance,
        "previous_exam_score": previous_score,
        "sleep_hours": sleep_hours,
        "tuition_sessions_per_month": tuition_sessions,
        "extracurricular": extracurricular,
        "internet_access": internet_access,
        "parental_education": parental_education,
        "final_score": final_score,
    }
)

# ---- 3. Make the data a bit "dirty", like real data ---------------------------
for col in ["sleep_hours", "attendance_percent"]:
    missing_rows = rng.choice(N, size=30, replace=False)
    df.loc[missing_rows, col] = np.nan                 # 30 missing values each

df = pd.concat([df, df.sample(15, random_state=1)])    # 15 duplicate rows
df = df.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle

# ---- 4. Save ---------------------------------------------------------------
out_path = Path(__file__).resolve().parent / "student_data.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
print(df.head())
