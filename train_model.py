"""
train_model.py
--------------
Cleans the Telco Customer Churn data, trains Random Forest and XGBoost
classifiers, picks the better one (5-fold CV ROC-AUC on the training set),
reports accuracy / recall on a held-out test set, and saves everything the
Streamlit app needs to `churn_model.pkl`.

Usage:
    python train_model.py
    python train_model.py --data path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

RANDOM_STATE = 42
DEFAULT_DATA = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_PATH = Path("churn_model.pkl")

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
THRESHOLD = 0.5


# --------------------------------------------------------------------------- #
# Data loading & cleaning
# --------------------------------------------------------------------------- #
def load_and_clean(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find '{path}'. Put the CSV next to this script or pass --data."
        )

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=["customerID"], errors="ignore")  # identifier, not a feature

    # Trim stray whitespace in every text column (TotalCharges has blank " " cells).
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip()

    # TotalCharges is stored as text; blanks become NaN.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    print("Missing values before cleaning:")
    missing = df.isna().sum()
    print(missing[missing > 0].to_string() if missing.any() else "  none")

    # Brand-new customers (tenure == 0) have no TotalCharges yet -> they've paid 0.
    new_customers = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[new_customers, "TotalCharges"] = 0.0
    # Anything still missing is handled by the imputers inside the pipeline.

    # SeniorCitizen is 0/1 in the raw file; treat it as a Yes/No category like the rest.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    df = df.dropna(subset=["Churn"])
    y = (df["Churn"] == "Yes").astype(int)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    return X, y


# --------------------------------------------------------------------------- #
# Modelling
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def candidate_models(y_train: pd.Series) -> dict:
    neg, pos = np.bincount(y_train)
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced_subsample",  # churners are only ~27% of rows
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
"XGBoost": GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=RANDOM_STATE,
    ),
    }


def evaluate(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print("\n=== Hold-out test results ===")
    print(f"Accuracy : {metrics['accuracy']:.3f}")
    print(f"Recall   : {metrics['recall']:.3f}   (share of real churners we catch)")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"F1       : {metrics['f1']:.3f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.3f}")
    print("\nConfusion matrix [rows=actual, cols=predicted]:")
    print(confusion_matrix(y_test, pred))
    print("\n" + classification_report(y_test, pred, target_names=["Stay", "Churn"]))
    return {k: float(v) for k, v in metrics.items()}


def print_top_features(pipe: Pipeline, n: int = 10) -> None:
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    importances = pipe.named_steps["model"].feature_importances_
    top = pd.Series(importances, index=names).sort_values(ascending=False).head(n)
    print(f"Top {n} features by model importance:")
    print(top.round(4).to_string())


def main(data_path: Path) -> None:
    X, y = load_and_clean(data_path)
    print(f"\nRows: {len(X):,} | churn rate: {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Model selection on the training set only (the test set stays untouched).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipelines, scores = {}, {}
    for name, model in candidate_models(y_train).items():
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", model)])
        scores[name] = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipelines[name] = pipe
        print(f"CV ROC-AUC  {name:<14}: {scores[name]:.4f}")

    best_name = max(scores, key=scores.get)
    best_pipe = pipelines[best_name].fit(X_train, y_train)
    print(f"\nSelected model: {best_name}")

    metrics = evaluate(best_pipe, X_test, y_test)
    print_top_features(best_pipe)

    # Everything the app needs, in one file. Only sklearn/xgboost/builtin objects are
    # stored, so the app can load it without importing this script.
    bundle = {
        "pipeline": best_pipe,
        "model_name": best_name,
        "threshold": THRESHOLD,
        "feature_columns": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "categories": {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
        "numeric_ranges": {c: (float(X[c].min()), float(X[c].max())) for c in NUMERIC_FEATURES},
        # "Typical customer" used by the app to explain which inputs push risk up/down.
        "baseline": {
            **{c: float(X_train[c].median()) for c in NUMERIC_FEATURES},
            **{c: X_train[c].mode().iloc[0] for c in CATEGORICAL_FEATURES},
        },
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved model + preprocessing pipeline -> {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Telco churn model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the CSV file")
    main(parser.parse_args().data)
