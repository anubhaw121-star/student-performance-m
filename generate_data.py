import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(42)
n = 10000

hours_studied = rng.integers(1, 10, size=n)
previous_scores = rng.integers(40, 100, size=n)
extracurricular = rng.choice(["Yes", "No"], size=n)
sleep_hours = rng.integers(4, 10, size=n)
sample_papers = rng.integers(0, 10, size=n)

extra_bonus = np.where(extracurricular == "Yes", 0.6, 0.0)
noise = rng.normal(0, 2.0, size=n)

performance_index = (
    -34.0
    + 2.85 * hours_studied
    + 1.02 * previous_scores
    + extra_bonus
    + 0.48 * sleep_hours
    + 0.19 * sample_papers
    + noise
)
performance_index = np.clip(np.round(performance_index), 10, 100).astype(int)

df = pd.DataFrame({
    "Hours Studied": hours_studied,
    "Previous Scores": previous_scores,
    "Extracurricular Activities": extracurricular,
    "Sleep Hours": sleep_hours,
    "Sample Question Papers Practiced": sample_papers,
    "Performance Index": performance_index,
})

df.to_csv("data/Student_Performance.csv", index=False)
print(f"Saved {len(df)} student records to data/Student_Performance.csv")