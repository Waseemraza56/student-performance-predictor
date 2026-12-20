"""
STEP 1 - Explore and clean the data (EDA = Exploratory Data Analysis)
---------------------------------------------------------------------
Before training ANY model, a data scientist first looks at the data:
  - How many rows/columns? What types?
  - Are there missing values or duplicates?
  - Which features seem related to the score?

This script cleans the data, saves data/student_data_clean.csv, and saves
charts in the images/ folder (use these charts in your README and LinkedIn post!).

Run:  python src/explore.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files instead of opening windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "student_data.csv"
DATA_CLEAN = ROOT / "data" / "student_data_clean.csv"
IMAGES = ROOT / "images"
IMAGES.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# ---- 1. Load --------------------------------------------------------------
df = pd.read_csv(DATA_RAW)
print("Shape (rows, columns):", df.shape)
print("\nColumn types:")
print(df.dtypes)

# ---- 2. Check data quality ------------------------------------------------
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

# ---- 3. Clean -------------------------------------------------------------
df = df.drop_duplicates()

# Fill missing numbers with the MEDIAN (the middle value).
# Median is safer than mean because it is not pulled by extreme values.
for col in ["sleep_hours", "attendance_percent"]:
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)
    print(f"Filled missing '{col}' with median = {median_value}")

print("\nAfter cleaning -> shape:", df.shape, "| missing:", int(df.isnull().sum().sum()))
df.to_csv(DATA_CLEAN, index=False)

# ---- 4. Summary statistics ------------------------------------------------
print("\nSummary statistics:")
print(df.describe().round(2))

# ---- 5. Charts ------------------------------------------------------------
# 5a. How are final scores distributed?
plt.figure(figsize=(8, 5))
sns.histplot(df["final_score"], bins=30, kde=True, color="#3B6EA8")
plt.title("Distribution of Final Scores")
plt.xlabel("Final score")
plt.tight_layout()
plt.savefig(IMAGES / "score_distribution.png", dpi=120)
plt.close()

# 5b. Which numeric features are related to the score? (correlation heatmap)
#     Correlation goes from -1 (opposite) through 0 (no link) to +1 (strong link).
numeric_df = df.select_dtypes("number")
plt.figure(figsize=(9, 7))
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="Blues", square=True)
plt.title("Correlation Between Features")
plt.tight_layout()
plt.savefig(IMAGES / "correlation_heatmap.png", dpi=120)
plt.close()

# 5c. Study hours vs final score
plt.figure(figsize=(8, 5))
sns.regplot(
    data=df, x="study_hours_per_week", y="final_score",
    scatter_kws={"alpha": 0.4, "s": 15}, line_kws={"color": "#C0392B"},
)
plt.title("Study Hours vs Final Score")
plt.tight_layout()
plt.savefig(IMAGES / "study_hours_vs_score.png", dpi=120)
plt.close()

# 5d. Sleep hours vs final score (notice: NOT a straight line!)
plt.figure(figsize=(8, 5))
sns.regplot(
    data=df, x="sleep_hours", y="final_score", order=2,
    scatter_kws={"alpha": 0.4, "s": 15}, line_kws={"color": "#C0392B"},
)
plt.title("Sleep Hours vs Final Score (curved relationship)")
plt.tight_layout()
plt.savefig(IMAGES / "sleep_vs_score.png", dpi=120)
plt.close()

# 5e. Category features vs score
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col in zip(axes, ["internet_access", "extracurricular", "parental_education"]):
    order = ["School", "Graduate", "Postgraduate"] if col == "parental_education" else None
    sns.boxplot(data=df, x=col, y="final_score", ax=ax, order=order, color="#8FB3DE")
    ax.set_title(f"Final Score by {col.replace('_', ' ').title()}")
plt.tight_layout()
plt.savefig(IMAGES / "category_boxplots.png", dpi=120)
plt.close()

print(f"\nCharts saved in: {IMAGES}")
print("\nCorrelation of each feature with final_score:")
print(numeric_df.corr()["final_score"].drop("final_score").sort_values(ascending=False).round(3))
