from __future__ import annotations

import json
import time

import joblib
import sklearn
import xgboost
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from src import config
from src.data_prep import load_clean_data_with_holdout
from src.pipelines import build_lift_pipeline


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    log("Loading and cleaning data...")
    df_train, _ = load_clean_data_with_holdout(
        n_holdout=config.HOLDOUT_N, random_state=config.RANDOM_STATE
    )
    log(f"Trainable rows: {len(df_train)}")

    X = df_train[config.LIFT_FEATURES].copy()
    y = df_train[config.LIFT_TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    log(f"Train: {len(X_train)} | Test: {len(X_test)}")
    log(f"Class balance (train): 0={int((y_train == 0).sum())} 1={int((y_train == 1).sum())}")

    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

    pipe = build_lift_pipeline()
    log("Fitting Lift pipeline (with class-balanced sample weights)...")
    t0 = time.time()
    pipe.fit(X_train, y_train, clf__sample_weight=sample_weight)
    log(f"Fit time: {time.time() - t0:.1f}s")

    y_pred_train = pipe.predict(X_train)
    train_acc = float(accuracy_score(y_train, y_pred_train))

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    log(f"\nTrain accuracy: {train_acc:.4f}")
    log(f"Test accuracy:  {acc:.4f}")
    log("\nClassification report:")
    log(classification_report(y_test, y_pred, digits=4))
    log("Confusion matrix:")
    cm = confusion_matrix(y_test, y_pred)
    log(str(cm))
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = config.ARTIFACT_DIR / "lift_classifier.joblib"
    joblib.dump(pipe, artifact_path)
    log(f"\nSaved pipeline to {artifact_path}")

    numeric_ranges = {
        col: {
            "min": float(df_train[col].min()),
            "max": float(df_train[col].max()),
            "median": float(df_train[col].median()),
        }
        for col in config.LIFT_NUMERIC
    }
    metadata = {
        "task": "lift_classification",
        "feature_order": config.LIFT_FEATURES,
        "numeric_features": config.LIFT_NUMERIC,
        "categorical_features": config.LIFT_CATEGORICAL,
        "boolean_features": config.LIFT_BOOLEAN,
        "categorical_vocab": {
            col: sorted(df_train[col].dropna().unique().tolist())
            for col in (config.LIFT_CATEGORICAL + config.LIFT_HIGHCARD_CATEGORICAL)
        },
        "numeric_ranges": numeric_ranges,
        "train_accuracy": train_acc,
        "test_accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "trained_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
    }
    metadata_path = config.ARTIFACT_DIR / "lift_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    main()
