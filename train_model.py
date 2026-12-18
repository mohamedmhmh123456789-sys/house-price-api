"""Train the House Price Classification model and save it with joblib.

Reproduces data_science_project.ipynb:
  * drop duplicate rows
  * target = pd.qcut(Price, 3)  ->  0 = Low, 1 = Medium, 2 = High
  * 80/20 stratified split, random_state=42
  * GradientBoostingClassifier(random_state=42)  (RandomForest is evaluated for comparison)

Unlike the notebook, all preprocessing statistics (medians, mode, IQR fences,
one-hot categories) are fitted on the TRAINING split only, inside a Pipeline.

Usage:
    python train_model.py
    python train_model.py --data path/to/house_price_prediction.csv
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from preprocessing import (
    CATEGORICAL_COLS, FEATURE_COLUMNS, FURNISHING_COL, FURNISHING_ORDER,
    NUMERIC_IQR_COLS, PASSTHROUGH_COLS, FurnishingEncoder, IQRClipper,
    clean_furnishing,
)

CLASS_LABELS = {0: "Low Price", 1: "Medium Price", 2: "High Price"}
MODEL_PATH = Path(__file__).with_name("house_price_model.joblib")


def build_pipeline(classifier) -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("clip", IQRClipper()),
            ]), NUMERIC_IQR_COLS),
            ("furnishing", Pipeline([
                ("encode", FurnishingEncoder()),
                ("impute", SimpleImputer(strategy="most_frequent")),
            ]), [FURNISHING_COL]),
            ("category", OneHotEncoder(handle_unknown="ignore", dtype=int), CATEGORICAL_COLS),
            ("passthrough", "passthrough", PASSTHROUGH_COLS),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocess), ("model", classifier)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(Path(__file__).with_name("house_price_prediction.csv")))
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    rows_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)          # same as notebook
    print(f"Rows: {rows_raw} raw -> {len(df)} after dropping duplicates")

    # --- Target: same qcut(Price, 3) as the notebook -------------------------
    df["Price_Category"], bins = pd.qcut(df["Price"], 3, labels=False, retbins=True)
    y = df["Price_Category"]
    X = df[FEATURE_COLUMNS]                                    # raw features, fixed order
    print("Class counts:", y.value_counts().sort_index().to_dict())
    print("Price cut-offs (qcut):", [round(float(b), 2) for b in bins])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Train both notebook models, keep Gradient Boosting ------------------
    candidates = {
        "Random Forest": RandomForestClassifier(random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    results = {}
    for name, clf in candidates.items():
        pipe = build_pipeline(clf).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, pred)
        results[name] = (pipe, acc, pred)
        print(f"\n{name}: test accuracy = {acc:.4f}")

    pipeline, accuracy, pred = results["Gradient Boosting"]
    cm = confusion_matrix(y_test, pred)
    print("\nGradient Boosting confusion matrix:\n", cm)
    print(classification_report(y_test, pred, target_names=list(CLASS_LABELS.values())))
    report = classification_report(y_test, pred, target_names=list(CLASS_LABELS.values()), output_dict=True)

    # --- Metadata for the app ------------------------------------------------
    clean_all = clean_furnishing(df[FURNISHING_COL])
    fitted_clip = pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["clip"]
    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "class_labels": CLASS_LABELS,
        "price_cutoffs": [float(b) for b in bins],             # min, 33.3%, 66.7%, max
        "categories": {
            "Location": sorted(df["Location"].dropna().unique().tolist()),
            "Property_Type": sorted(df["Property_Type"].dropna().unique().tolist()),
            "Furnishing_Status": [c for c in FURNISHING_ORDER if c in set(clean_all.dropna())],
        },
        "typical_range": {                                      # IQR fences learned on training data
            col: [float(lo), float(hi)]
            for col, lo, hi in zip(NUMERIC_IQR_COLS, fitted_clip.lower_, fitted_clip.upper_)
        },
        "defaults": {
            "Area_Sqft": float(X_train["Area_Sqft"].median()),
            "Age_Years": float(X_train["Age_Years"].median()),
            "Distance_To_City_Center_Km": float(X_train["Distance_To_City_Center_Km"].median()),
            "Bedrooms": int(X_train["Bedrooms"].median()),
            "Bathrooms": int(X_train["Bathrooms"].median()),
            "Parking_Spaces": int(X_train["Parking_Spaces"].median()),
        },
        "observed_range": {
            "Bedrooms": [int(df["Bedrooms"].min()), int(df["Bedrooms"].max())],
            "Bathrooms": [int(df["Bathrooms"].min()), int(df["Bathrooms"].max())],
            "Parking_Spaces": [int(df["Parking_Spaces"].min()), int(df["Parking_Spaces"].max())],
        },
        "model_name": "Gradient Boosting",
        "test_accuracy": float(accuracy),
        "random_forest_test_accuracy": float(results["Random Forest"][1]),
        "per_class": {
            name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score")}
                  | {"support": int(report[name]["support"])}
            for name in CLASS_LABELS.values()
        },
        "confusion_matrix": cm.tolist(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
    }

    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL_PATH)
    print(f"\nSaved model + metadata to {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
