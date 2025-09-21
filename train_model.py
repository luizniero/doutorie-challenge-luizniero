
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train a regression model to predict the target column (default: "Nº de falhas na memória").
Usage:
  python train_model.py --data path/to/file.csv --target "Nº de falhas na memória"

Outputs (saved next to the dataset by default, or to --outdir):
  - model_best.pkl              (fitted sklearn Pipeline with preprocessing + best model)
  - metrics.json                (RMSE, MAE, R2, MAPE on the held-out test set)
  - feature_importances.csv     (flattened feature importances / coefficients when available)
  - columns_report.txt          (summary of detected column types and preprocessing)
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import joblib
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------- Helpers ---------------------------------

def try_read_dataframe(path: Path, sep: Optional[str] = None) -> pd.DataFrame:
    """Read CSV or Excel with a couple of sensible fallbacks for encoding and separator."""
    if path.suffix.lower() in {".xls", ".xlsx"}:
        return pd.read_excel(path)
    # CSV
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
    seps = [sep] if sep else [",", ";", "\t", "|"]
    last_err = None
    for enc in encodings:
        for s in seps:
            try:
                return pd.read_csv(path, encoding=enc, sep=s)
            except Exception as e:
                last_err = e
                continue
    raise RuntimeError(f"Could not read file with common encodings/separators. Last error: {last_err}")


def maybe_parse_datetimes(df: pd.DataFrame, object_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    """Try parsing object columns that look like datetimes; return updated df and list of parsed datetime columns."""
    parsed = []
    for c in object_cols:
        sample = df[c].dropna().astype(str).head(100).tolist()
        text = " ".join(sample)
        looks_like_date = any(tok in text for tok in ["-", "/", ":", "T"]) and any(
            k in text for k in ["202", "201", "199", "Jan", "Fev", "Mar", "Apr", "Mai", "Jun", "Jul", "Aug", "Set", "Sep", "Oct", "Nov", "Dez"]
        )
        if looks_like_date:
            try:
                df[c] = pd.to_datetime(df[c], errors="raise", dayfirst=True, utc=False, infer_datetime_format=True)
                parsed.append(c)
            except Exception:
                # attempt with errors='coerce'
                coerced = pd.to_datetime(df[c], errors="coerce", dayfirst=True, utc=False)
                if coerced.notna().mean() > 0.7:
                    df[c] = coerced
                    parsed.append(c)
    return df, parsed


class DatetimeFeaturizer:
    """Lightweight transformer to expand datetime columns into numerical features."""
    def __init__(self, datetime_cols: List[str]):
        self.datetime_cols = datetime_cols
        self.feature_names_out_: Optional[List[str]] = None

    def fit(self, X, y=None):
        # feature names built during transform
        return self

    def transform(self, X):
        X = X.copy()
        new_cols = {}
        for c in self.datetime_cols:
            s = pd.to_datetime(X[c], errors="coerce")
            new_cols[f"{c}__year"] = s.dt.year
            new_cols[f"{c}__month"] = s.dt.month
            new_cols[f"{c}__day"] = s.dt.day
            new_cols[f"{c}__dayofweek"] = s.dt.dayofweek
            new_cols[f"{c}__hour"] = s.dt.hour
            new_cols[f"{c}__is_month_end"] = s.dt.is_month_end.astype(float)
        X = X.drop(columns=self.datetime_cols)
        X = pd.concat([X, pd.DataFrame(new_cols, index=X.index)], axis=1)
        # store for get_feature_names_out
        self.feature_names_out_ = list(X.columns)
        return X

    def get_feature_names_out(self, input_features=None):
        # After transform, feature names are those of the resulting DataFrame
        return np.array(self.feature_names_out_ if self.feature_names_out_ is not None else input_features)


# ---------------------------- Core training ---------------------------

def build_pipeline(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),  # safe for sparse matrices
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=True)),
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=False,
    )
    return pre


def evaluate(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.where(y_true==0, np.nan, y_true), 1e-9, None))) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE_percent": mape}


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == 'remainder' and trans == 'drop':
            continue
        if hasattr(trans, "get_feature_names_out"):
            try:
                feats = list(trans.get_feature_names_out(cols))
            except Exception:
                feats = list(cols)
        else:
            feats = list(cols)
        names.extend(feats)
    return names


def extract_importances(model, feature_names: List[str]) -> pd.DataFrame:
    importances = None
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = np.abs(coef).ravel() if hasattr(coef, "ravel") else np.abs(np.array(coef))
    if importances is None:
        return pd.DataFrame({"feature": feature_names, "importance": np.nan})
    imp = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp = imp.sort_values("importance", ascending=False)
    return imp


def main():
    parser = argparse.ArgumentParser(description="Train regression model for predicting memory failures.")
    parser.add_argument("--data", required=True, type=str, help="Path to CSV or Excel file.")
    parser.add_argument("--target", default="Nº de falhas na memória", type=str, help="Target column name.")
    parser.add_argument("--sep", default=None, type=str, help="CSV separator if needed (overrides detection).")
    parser.add_argument("--test-size", default=0.2, type=float, help="Test size fraction.")
    parser.add_argument("--random-state", default=42, type=int, help="Random state.")
    parser.add_argument("--outdir", default=None, type=str, help="Output directory. Default: dataset directory.")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"File not found: {data_path}", file=sys.stderr)
        sys.exit(2)

    outdir = Path(args.outdir) if args.outdir else data_path.parent
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from: {data_path}")
    df = try_read_dataframe(data_path, sep=args.sep)
    print(f"Data shape: {df.shape}")
    if args.target not in df.columns:
        # try relaxed match
        normalized = {c.lower().strip(): c for c in df.columns}
        key = args.target.lower().strip()
        if key in normalized:
            args.target = normalized[key]
        else:
            # suggest closest
            import difflib
            suggestion = difflib.get_close_matches(args.target, df.columns, n=1)
            msg = f"Target column '{args.target}' not found. Closest: {suggestion[0] if suggestion else 'None'}"
            raise KeyError(msg)

    # Drop rows with missing target
    df = df.dropna(subset=[args.target])

    # Identify types
    y = df[args.target].astype(float)
    X = df.drop(columns=[args.target])

    # Try to parse datetimes in object columns
    object_cols = X.select_dtypes(include=["object"]).columns.tolist()
    X, parsed_dt_cols = maybe_parse_datetimes(X, object_cols)

    # Datetime featurization
    if parsed_dt_cols:
        dtf = DatetimeFeaturizer(parsed_dt_cols)
        X = dtf.transform(X)
        # After transform, we proceed normally

    # Recompute dtypes after datetime expansion
    numeric_cols = X.select_dtypes(include=["number", "float", "int", "int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Build preprocessing
    pre = build_pipeline(numeric_cols, categorical_cols)

    # Candidate models + grids
    models_and_grids = [
        ("rf", RandomForestRegressor(random_state=args.random_state),
         {"model__n_estimators": [200, 500],
          "model__max_depth": [None, 10, 20],
          "model__min_samples_split": [2, 5]}),
        ("hgb", HistGradientBoostingRegressor(random_state=args.random_state),
         {"model__max_depth": [None, 8],
          "model__learning_rate": [0.05, 0.1],
          "model__max_leaf_nodes": [31, 63]}),
        ("ridge", Ridge(random_state=args.random_state) if "random_state" in Ridge().get_params() else Ridge(),
         {"model__alpha": [0.1, 1.0, 10.0]}),
    ]

    best_model = None
    best_score = np.inf
    best_name = None
    best_gs = None

    # KFold CV
    cv = KFold(n_splits=5, shuffle=True, random_state=args.random_state)

    for name, estimator, grid in models_and_grids:
        pipe = Pipeline([("pre", pre), ("model", estimator)])
        gs = GridSearchCV(
            pipe,
            param_grid=grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
        print(f"Training model: {name} ...")
        gs.fit(X, y)
        score = -gs.best_score_
        print(f"  -> Best CV RMSE: {score:.4f}  | Params: {gs.best_params_}")
        if score < best_score:
            best_score = score
            best_model = gs.best_estimator_
            best_name = name
            best_gs = gs

    # Train/test split for a clean evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    print(f"Refitting best model ({best_name}) on the train split and evaluating on the test split...")
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    metrics = evaluate(y_test, y_pred)
    print("Test metrics:", metrics)

    # Save artifacts
    model_path = outdir / "model_best.pkl"
    joblib.dump(best_model, model_path)

    metrics_path = outdir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # Feature importances
    # We need feature names after preprocessing; get from preprocessor on the training data
    pre_fitted = best_model.named_steps["pre"]
    feat_names = []
    try:
        feat_names = list(pre_fitted.get_feature_names_out())
    except Exception:
        feat_names = get_feature_names(pre_fitted)

    final_model = best_model.named_steps["model"]
    imp_df = extract_importances(final_model, feat_names)
    imp_path = outdir / "feature_importances.csv"
    imp_df.to_csv(imp_path, index=False, encoding="utf-8")

    # Columns report
    report = []
    report.append(f"Target column: {args.target}")
    report.append(f"Parsed datetime columns: {parsed_dt_cols}")
    report.append(f"Numeric columns: {numeric_cols}")
    report.append(f"Categorical columns: {categorical_cols}")
    report.append(f"Best model: {best_name} with params: {best_gs.best_params_ if best_gs else {}}")
    report_path = outdir / "columns_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("\nSaved artifacts:")
    print(f"  - {model_path}")
    print(f"  - {metrics_path}")
    print(f"  - {imp_path}")
    print(f"  - {report_path}")
    print("\nDone!")


if __name__ == "__main__":
    main()
