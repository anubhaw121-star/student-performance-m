import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("reports", exist_ok=True)
df = pd.read_csv("data/Student_Performance.csv")

print("--- Dataset Shape (rows, columns) ---")
print(df.shape)
print("\n--- First 5 Rows ---")
print(df.head())
print("\n--- Missing Values ---")
print(df.isnull().sum())
print(f"\nDuplicate Rows: {df.duplicated().sum()}")
print("\n--- Summary Statistics ---")
print(df.describe().round(2))

# 1. Distribution plots (histograms)
numeric_cols = df.select_dtypes(include="number").columns
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    sns.histplot(df[col], kde=True, ax=axes[i], color="#2B6CB0")
    axes[i].set_title(f"Distribution: {col}")
for j in range(len(numeric_cols), len(axes)):
    axes[j].axis("off")
plt.tight_layout()
plt.savefig("reports/distributions.png", dpi=150)
plt.close()

# 2. Correlation heatmap
corr_df = df.copy()
corr_df["Extracurricular Activities"] = (
    corr_df["Extracurricular Activities"].map({"Yes": 1, "No": 0})
)
plt.figure(figsize=(8, 6))
sns.heatmap(
    corr_df.corr(numeric_only=True),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png", dpi=150)
plt.close()

print("\nCharts saved in reports/: distributions.png and correlation_heatmap.png")