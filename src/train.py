"""
STEP 2 - Train and compare models
---------------------------------
We train 3 different models, compare them fairly, and save the best one.

Key ideas you will learn here:
  - Train/Test split : test the model on data it has NEVER seen.
  - Preprocessing    : models need numbers, so text columns are one-hot encoded,
                       and numbers are scaled to a similar range.
  - Pipeline         : bundle preprocessing + model together, so the SAME steps
                       run during training and during prediction in the app.
  - Metrics          : MAE, RMSE and R2 tell us how good the predictions are.
  - Cross-validation : test on 5 different splits for a more reliable score.

Run:  python src/train.py   (run src/explore.py first)
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_CLEAN = ROOT / "data" / "student_data_clean.csv"
MODELS = ROOT / "models"
IMAGES = ROOT / "images"
MODELS.mkdir(exist_ok=True)
IMAGES.mkdir(exist_ok=True)

NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_percent",
    "previous_exam_score",
    "sleep_hours",
    "tuition_sessions_per_month",
]
CATEGORICAL_FEATURES = ["extracurricular", "internet_access", "parental_education"]
TARGET = "final_score"

# ---- 1. Load data and split into X (inputs) and y (answer) -------------------
df = pd.read_csv(DATA_CLEAN)
X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

# 80% for training, 20% kept hidden for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

# ---- 2. Preprocessing -------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        # drop="first" avoids redundant columns (e.g. "Yes" and "No" both)
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)

# ---- 3. The models we want to compare ---------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

# ---- 4. Train, evaluate and compare -----------------------------------------
results = []
pipelines = {}
for name, model in models.items():
    pipe = Pipeline([("preprocess", preprocessor), ("model", model)])

    # Cross-validation on the training data (5 folds)
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    results.append(
        {
            "Model": name,
            "MAE": mean_absolute_error(y_test, preds),           # avg error in marks
            "RMSE": np.sqrt(mean_squared_error(y_test, preds)),  # punishes big errors
            "R2": r2_score(y_test, preds),                       # 1.0 = perfect
            "CV R2 (mean)": cv_r2.mean(),
        }
    )
    pipelines[name] = pipe

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
print("\nModel comparison on the TEST set:")
print(results_df.round(3).to_string(index=False))

# ---- 5. Pick and save the best model ----------------------------------------
best_name = results_df.iloc[0]["Model"]
best_pipe = pipelines[best_name]
joblib.dump(best_pipe, MODELS / "model.pkl")

best_row = results_df.iloc[0]
metrics = {
    "best_model": best_name,
    "mae": round(float(best_row["MAE"]), 3),
    "rmse": round(float(best_row["RMSE"]), 3),
    "r2": round(float(best_row["R2"]), 3),
    "all_models": results_df.round(3).to_dict(orient="records"),
}
(MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"\nBest model: {best_name} -> saved to models/model.pkl")
print(f"On average, predictions are off by about {best_row['MAE']:.1f} marks.")

# ---- 6. Which features matter most? (Linear Regression coefficients) ---------
# Because numbers were scaled, a bigger coefficient = bigger effect on the score.
lr_pipe = pipelines["Linear Regression"]
feature_names = lr_pipe.named_steps["preprocess"].get_feature_names_out()
coefs = pd.Series(lr_pipe.named_steps["model"].coef_, index=feature_names)
coefs.index = [n.split("__", 1)[1] for n in coefs.index]
coefs = coefs.sort_values()
print("\nLinear Regression coefficients (effect on score):")
print(coefs.round(2).to_string())

plt.figure(figsize=(9, 5))
colors = ["#C0392B" if c < 0 else "#3B6EA8" for c in coefs]
coefs.plot(kind="barh", color=colors)
plt.title("Feature Importance (Linear Regression coefficients)")
plt.xlabel("Effect on final score")
plt.tight_layout()
plt.savefig(IMAGES / "feature_importance.png", dpi=120)
plt.close()

# ---- 7. Actual vs predicted chart for the best model ------------------------
best_preds = best_pipe.predict(X_test)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, best_preds, alpha=0.5, s=18, color="#3B6EA8")
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
plt.plot(lims, lims, "--", color="#C0392B", label="Perfect prediction")
plt.xlabel("Actual score")
plt.ylabel("Predicted score")
plt.title(f"Actual vs Predicted ({best_name})")
plt.legend()
plt.tight_layout()
plt.savefig(IMAGES / "actual_vs_predicted.png", dpi=120)
plt.close()
print(f"\nCharts saved in: {IMAGES}")
