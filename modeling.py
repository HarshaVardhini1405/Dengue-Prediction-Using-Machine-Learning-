from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def load_dataset(path: str) -> pd.DataFrame:
    path_obj = Path(path)
    suffix = path_obj.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path_obj)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path_obj)
    raise ValueError("Dataset must be a CSV, XLSX or XLS file.")


def build_models():
    models = {
        "logistic_regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        ),
        "svm": SVC(probability=True, class_weight="balanced", random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42
        )
    except ImportError:
        warnings.warn("XGBoost is not installed; skipping the XGBoost model.")
    return models


def make_pipeline(model, X: pd.DataFrame) -> Pipeline:
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def calculate_metrics(y_true, y_pred, y_prob=None):
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        )),
        "recall_weighted": float(recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        )),
        "f1_weighted": float(f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        )),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            result["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        except (ValueError, IndexError):
            pass
    return result


def train_models(data_path, target, requested_model="all", test_size=0.2):
    df = load_dataset(data_path)
    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found. Available columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[target]).copy()
    if df.empty:
        raise ValueError("No rows remain after removing rows with missing target values.")

    y_raw = df.pop(target)
    # Store readable class labels while training on encoded labels.
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw.astype(str))
    X = df.copy()

    if X.shape[1] == 0:
        raise ValueError("No feature columns remain after separating the target.")
    if len(np.unique(y)) < 2:
        raise ValueError("The target must contain at least two classes.")

    class_counts = pd.Series(y).value_counts()
    stratify = y if class_counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    available = build_models()
    if requested_model == "all":
        selected = available
    elif requested_model in available:
        selected = {requested_model: available[requested_model]}
    else:
        raise ValueError(
            f"Unknown/unavailable model '{requested_model}'. "
            f"Available: {', '.join(available)}"
        )

    results = {}
    best_name, best_pipeline, best_f1 = None, None, -1

    for name, estimator in selected.items():
        pipeline = make_pipeline(estimator, X_train)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(X_test)

        metrics = calculate_metrics(y_test, predictions, probabilities)
        results[name] = metrics
        if metrics["f1_weighted"] > best_f1:
            best_name, best_pipeline, best_f1 = name, pipeline, metrics["f1_weighted"]

    artifact = {
        "pipeline": best_pipeline,
        "feature_columns": X.columns.tolist(),
        "feature_dtypes": {c: str(X[c].dtype) for c in X.columns},
        "target_name": target,
        "class_labels": label_encoder.classes_.tolist(),
        "model_name": best_name,
    }

    Path("models").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    joblib.dump(artifact, "models/dengue_model.joblib")

    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {"best_model": best_name, "test_size": test_size, "results": results},
            f, indent=2
        )

    return best_name, results, artifact
