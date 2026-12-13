import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def read_listings(source):
    return pd.read_csv(source, parse_dates=["snapshot_date"])


def frequent_types(df):
    month = df["snapshot_date"].dt.to_period("M")
    counts = df.loc[month == "2026-03", "property_type"].value_counts()
    return counts[counts >= 50].index


def prepare_data(period, df, freq):
    month = df["snapshot_date"].dt.to_period("M")
    data = df.loc[month == period].drop(columns=["snapshot_date", "listing_id"])
    data = data.reset_index(drop=True)
    popular_types = data["property_type"]

    data.loc[popular_types.notna() & ~popular_types.isin(freq), "property_type"] = "Other"

    X, y = data.drop(columns=["price"]), data["price"]
    return X, y


def build_pipeline(X_train, params):
    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X_train.select_dtypes(include=["object", "str"]).columns.tolist()

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categories = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categories, cat_cols),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(**params)),
    ])


def save_pipeline(model, path):
    Path(path).write_bytes(pickle.dumps(model))
