"""Preprocessing components shared by train_model.py and app.py.

These reproduce the cleaning steps of data_science_project.ipynb, but as
sklearn transformers so that every statistic (median, mode, IQR fences) is
learned from the TRAINING data only and reused unchanged at prediction time.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Feature order used by the model (identifiers House_ID / Property_Code excluded).
NUMERIC_IQR_COLS = ["Area_Sqft", "Age_Years", "Distance_To_City_Center_Km"]
PASSTHROUGH_COLS = ["Bedrooms", "Bathrooms", "Parking_Spaces", "Garden_Available"]
FURNISHING_COL = "Furnishing_Status"
CATEGORICAL_COLS = ["Location", "Property_Type"]
FEATURE_COLUMNS = [
    "Area_Sqft", "Bedrooms", "Bathrooms", "Age_Years", "Location",
    "Furnishing_Status", "Property_Type", "Parking_Spaces",
    "Garden_Available", "Distance_To_City_Center_Km",
]

# Same label mapping as the notebook: Unfurnished=0, Semi-Furnished=1, Furnished=2
FURNISHING_ORDER = ["Unfurnished", "Semi-Furnished", "Furnished"]
FURNISHING_TO_CODE = {name: i for i, name in enumerate(FURNISHING_ORDER)}


def clean_furnishing(series: pd.Series) -> pd.Series:
    """Fix inconsistent spelling exactly like the notebook (lower, strip #, _, -)."""
    s = (
        series.astype("string")
        .str.lower()
        .str.replace("#", " ", regex=False)
        .str.replace("_", " ", regex=False)
        .str.replace("-", " ", regex=False)
        .str.strip()
        .replace({
            "semi furnished": "Semi-Furnished",
            "unfurnished": "Unfurnished",
            "un furnished": "Unfurnished",
            "furnished": "Furnished",
        })
    )
    return s


class FurnishingEncoder(BaseEstimator, TransformerMixin):
    """Clean the spelling, then map to 0/1/2. Unknown or missing -> NaN (imputed later)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = pd.Series(np.asarray(X, dtype=object).ravel())
        cleaned = clean_furnishing(values)
        codes = cleaned.map(FURNISHING_TO_CODE)
        return codes.astype(float).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array([FURNISHING_COL])


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip each column to [Q1-1.5*IQR, Q3+1.5*IQR] (lower bound floored at 0),
    with the fences learned on the training data only."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.percentile(X, 25, axis=0)
        q3 = np.percentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = np.clip(q1 - 1.5 * iqr, 0, None)
        self.upper_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
