"""Train and evaluate WineIQ, then save a locally generated, versioned bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import COLUMNS, FEATURES

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "winequality-red.csv"
ARTIFACT_DIR = ROOT / "backend" / "artifacts"
SEED = 44
THRESHOLD = 6


def load_data(path):
    source = pd.read_csv(path)
    if set(source.columns) != set(COLUMNS + ["quality"]):
        raise ValueError(f"Unexpected CSV columns: {list(source.columns)}")
    data = source[COLUMNS + ["quality"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Dataset has missing or non-finite values.")
    if not data["quality"].isin(range(11)).all():
        raise ValueError("Quality must be an integer rating from 0 to 10.")
    return data, data.drop_duplicates().reset_index(drop=True)


def build_models():
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=1000, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=180, min_samples_leaf=2,
                                                  random_state=SEED, n_jobs=2),
        "Gradient boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                         random_state=SEED),
    }


def probabilities(model, frame):
    classes = list(model.classes_)
    return model.predict_proba(frame)[:, classes.index(1)]


def train(dataset=DATASET, output=ARTIFACT_DIR):
    dataset, output = Path(dataset), Path(output)
    original, data = load_data(dataset)
    X = data[COLUMNS].copy()
    y = (data["quality"] >= THRESHOLD).astype(int)
    groups = pd.util.hash_pandas_object(X, index=False)
    split = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(split.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
    assert set(y_train.unique()) == set(y_test.unique()) == {0, 1}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for a, b in cv.split(X_train, y_train, groups_train):
        assert set(groups_train.iloc[a]).isdisjoint(groups_train.iloc[b])

    results = []
    models = build_models()
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv,
                                 groups=groups_train, scoring="balanced_accuracy", error_score="raise")
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        prob = probabilities(model, X_test)
        result = {
            "name": name,
            "cv_balanced_accuracy": round(float(scores.mean()), 6),
            "cv_std": round(float(scores.std()), 6),
            "accuracy": round(float(accuracy_score(y_test, predicted)), 6),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, predicted)), 6),
            "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 6),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 6),
            "brier_score": round(float(brier_score_loss(y_test, prob)), 6),
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        }
        results.append(result)
        print(name, result, flush=True)

    selected = max(results, key=lambda x: x["cv_balanced_accuracy"])
    final_model = models[selected["name"]].fit(X, y)
    schema = [
        {"key": key, "column": column, "label": label, "group": group,
         "min": float(X[column].min()), "max": float(X[column].max()),
         "median": float(X[column].median())}
        for key, column, label, group in FEATURES
    ]
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    info = {
        "version": f"wineiq-v1-{digest[:10]}",
        "dataset_sha256": digest,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "threshold": THRESHOLD,
        "source_rows": len(original),
        "rows": len(data),
        "duplicates_excluded": len(original) - len(data),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "features": schema,
        "quality_counts": [{"quality": int(k), "count": int(v)}
                           for k, v in original["quality"].value_counts().sort_index().items()],
        "class_counts": [{"label": "Lower rating", "count": int((y == 0).sum())},
                         {"label": "Good rating", "count": int((y == 1).sum())}],
        "correlations": [{"key": f["key"], "label": f["label"],
                          "correlation": round(float(data[f["column"]].corr(data["quality"])), 6)}
                         for f in schema],
        "selected_model": selected["name"], "metrics": results,
    }
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "bundle.tmp"
    joblib.dump({"model": final_model, "info": info}, temp, compress=3)
    temp.replace(output / "bundle.joblib")
    (output / "metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print("Selected model:", selected["name"], flush=True)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=ARTIFACT_DIR)
    args = parser.parse_args()
    train(args.dataset, args.output)
