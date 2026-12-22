import json
import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. Load data and drop exact duplicates
df = pd.read_csv("data/Student_Performance.csv").drop_duplicates()

target_col = "Performance Index"
X = df.drop(columns=[target_col])
y = df[target_col]

# 2. Split 80% training / 20% testing BEFORE preprocessing (prevents data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Define preprocessing steps
numeric_features = [
    "Hours Studied",
    "Previous Scores",
    "Sleep Hours",
    "Sample Question Papers Practiced",
]
categorical_features = ["Extracurricular Activities"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
    ]
)

# 4. Compare 4 regression algorithms with 5-fold cross-validation
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

best_name = None
best_cv_r2 = float("-inf")
best_pipeline = None
cv_summary = {}

print("--- 5-Fold Cross-Validation (Training Set Only) ---")
for name, regressor in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])
    scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
    mean_r2 = float(scores.mean())
    cv_summary[name] = round(mean_r2, 4)
    print(f"{name:20s} | CV R2: {mean_r2:.4f} (+/- {scores.std():.4f})")

    if mean_r2 > best_cv_r2:
        best_cv_r2 = mean_r2
        best_name = name
        best_pipeline = pipe

# 5. Train the winning pipeline and test on unseen 20% data
best_pipeline.fit(X_train, y_train)
y_pred = best_pipeline.predict(X_test)

test_mae = float(mean_absolute_error(y_test, y_pred))
test_rmse = float(root_mean_squared_error(y_test, y_pred))
test_r2 = float(r2_score(y_test, y_pred))

print(f"\n--- Winning Model: {best_name} ---")
print(f"Test MAE : {test_mae:.3f}")
print(f"Test RMSE: {test_rmse:.3f}")
print(f"Test R2  : {test_r2:.4f}")

# 6. Save Actual vs Predicted plot (great visual for teachers)
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.3, color="#2B6CB0", label="Test Students")
plt.plot([10, 100], [10, 100], color="#E53E3E", linestyle="--", linewidth=2, label="Ideal Prediction (y = x)")
plt.xlabel("Actual Performance Index")
plt.ylabel("Predicted Performance Index")
plt.title(f"Actual vs. Predicted Scores ({best_name})")
plt.legend()
plt.tight_layout()
plt.savefig("reports/actual_vs_predicted.png", dpi=150)
plt.close()

# 7. Save entire pipeline + metrics
joblib.dump(best_pipeline, "models/student_performance_pipeline.joblib")

metrics = {
    "best_model": best_name,
    "cv_r2_scores": cv_summary,
    "test_mae": round(test_mae, 3),
    "test_rmse": round(test_rmse, 3),
    "test_r2": round(test_r2, 4),
    "train_rows": len(X_train),
    "test_rows": len(X_test),
}
with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

# 8. Quick sanity-check prediction
sample = pd.DataFrame([{
    "Hours Studied": 7,
    "Previous Scores": 85,
    "Extracurricular Activities": "Yes",
    "Sleep Hours": 7,
    "Sample Question Papers Practiced": 5,
}])
sample_pred = float(best_pipeline.predict(sample)[0])
print(f"\nSample Student Prediction: {sample_pred:.2f} / 100")
print("Saved: models/student_performance_pipeline.joblib, models/metrics.json, reports/actual_vs_predicted.png")