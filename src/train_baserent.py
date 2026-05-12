from __future__ import annotations

import json
import time

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src import config
from src.data_prep import load_clean_data_with_holdout
from src.pipelines import build_baserent_pipeline


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    log("Loading and cleaning data...")
    df_train, _ = load_clean_data_with_holdout(
        n_holdout=config.HOLDOUT_N, random_state=config.RANDOM_STATE
    )
    log(f"Trainable rows: {len(df_train)}")

    X = df_train[config.BASERENT_FEATURES].copy()
    y = df_train[config.BASERENT_TARGET].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    log(f"Train: {len(X_train)} | Test: {len(X_test)}")

    pipe = build_baserent_pipeline()
    log("Fitting BaseRent pipeline...")
    t0 = time.time()
    pipe.fit(X_train, y_train)
    log(f"Fit time: {time.time() - t0:.1f}s")

    y_pred_train = pipe.predict(X_train)
    mse_train = float(mean_squared_error(y_train, y_pred_train))
    mae_train = float(mean_absolute_error(y_train, y_pred_train))
    r2_train = float(r2_score(y_train, y_pred_train))

    y_pred_test = pipe.predict(X_test)
    mse_test = float(mean_squared_error(y_test, y_pred_test))
    mae_test = float(mean_absolute_error(y_test, y_pred_test))
    r2_test = float(r2_score(y_test, y_pred_test))
    log(f"\nTrain  MSE: {mse_train:.2f}  MAE: {mae_train:.2f}  R^2: {r2_train:.4f}")
    log(f"Test   MSE: {mse_test:.2f}  MAE: {mae_test:.2f}  R^2: {r2_test:.4f}")

    cv_sample_size = 20000
    log(f"\nRunning 5-fold CV on {cv_sample_size}-row subsample...")
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(X_train), size=min(cv_sample_size, len(X_train)), replace=False)
    X_cv = X_train.iloc[idx]
    y_cv = y_train.iloc[idx]
    cv_scores = cross_val_score(
        build_baserent_pipeline(),
        X_cv,
        y_cv,
        cv=KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
        scoring="r2",
        n_jobs=1,
    )
    cv_mean = float(cv_scores.mean())
    cv_std = float(cv_scores.std())
    log(f"5-fold CV R^2: {cv_mean:.4f} (+/- {cv_std:.4f})")

    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = config.ARTIFACT_DIR / "baserent_regressor.joblib"
    joblib.dump(pipe, artifact_path)
    log(f"\nSaved pipeline to {artifact_path}")

    numeric_ranges = {
        col: {
            "min": float(df_train[col].min()),
            "max": float(df_train[col].max()),
            "median": float(df_train[col].median()),
        }
        for col in config.BASERENT_NUMERIC
    }
    metadata = {
        "task": "baserent_regression",
        "feature_order": config.BASERENT_FEATURES,
        "numeric_features": config.BASERENT_NUMERIC,
        "categorical_features": config.BASERENT_CATEGORICAL,
        "highcard_categorical_features": config.BASERENT_HIGHCARD_CATEGORICAL,
        "boolean_features": config.BASERENT_BOOLEAN,
        "categorical_vocab": {
            col: sorted(df_train[col].dropna().unique().tolist())
            for col in (config.BASERENT_CATEGORICAL + config.BASERENT_HIGHCARD_CATEGORICAL)
        },
        "numeric_ranges": numeric_ranges,
        "train_mse": mse_train,
        "train_mae": mae_train,
        "train_r2": r2_train,
        "test_mse": mse_test,
        "test_mae": mae_test,
        "test_r2": r2_test,
        "cv_r2_mean": cv_mean,
        "cv_r2_std": cv_std,
        "cv_subsample_size": int(min(cv_sample_size, len(X_train))),
        "trained_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
    }
    metadata_path = config.ARTIFACT_DIR / "baserent_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    main()
