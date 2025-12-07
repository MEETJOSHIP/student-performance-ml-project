# --------------------------------------------------------------------
# Machine Learning Model Application on Student Performance
# FINAL FULL CODE - Compatible with Python 3.13 + Latest Scikit-Learn
# --------------------------------------------------------------------

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


# -------------------------------
# Load Dataset
# -------------------------------
FILE_NAME = "StudentsPerformance.csv"

if not os.path.exists(FILE_NAME):
    raise SystemExit(f"ERROR: '{FILE_NAME}' not found. Put it in this folder and run again.")

df = pd.read_csv(FILE_NAME)

# Clean column names
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# Create average score column
df["avg_score"] = df[["math_score", "reading_score", "writing_score"]].mean(axis=1)

# Define features and target
X = df.drop(columns=["math_score", "reading_score", "writing_score", "avg_score"])
y = df["avg_score"]

cat_cols = X.columns.tolist()


# -------------------------------
# Preprocessing
# -------------------------------
# sklearn >= 1.4 removed 'sparse' → use 'sparse_output=False'
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), cat_cols)
    ],
    remainder="drop"
)

# helper function for pipeline
def make_pipeline(model):
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("scaler", StandardScaler(with_mean=False)),
        ("model", model)
    ])


# -------------------------------
# Train / Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -------------------------------
# Models
# -------------------------------
models = {
    "Linear Regression": make_pipeline(LinearRegression()),
    "Random Forest": make_pipeline(RandomForestRegressor(n_estimators=120, random_state=42)),
    "Decision Tree": make_pipeline(DecisionTreeRegressor(random_state=42))
}

results = []
best_model_name = None
best_r2 = -999
best_pipeline = None


# -------------------------------
# Train All Models
# -------------------------------
for name, pipe in models.items():
    print(f"\nTraining {name}...")

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5   # sklearn removed squared=False
    r2 = r2_score(y_test, y_pred)

    results.append([name, mae, rmse, r2])

    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_pipeline = pipe


# -------------------------------
# Save Best Model
# -------------------------------
pickle.dump(best_pipeline, open("best_model_pipeline.pkl", "wb"))

print("\n-------------------------------------------")
print("TRAINING COMPLETE!")
print("-------------------------------------------")
print(f"Best Model: {best_model_name}  (R2 = {best_r2:.4f})")
print("Saved as: best_model_pipeline.pkl\n")

# Show results table
results_df = pd.DataFrame(results, columns=["Model", "MAE", "RMSE", "R2 Score"])
print(results_df)

# Save metrics
results_df.to_csv("model_results.csv", index=False)
print("\nModel metrics saved to model_results.csv")
