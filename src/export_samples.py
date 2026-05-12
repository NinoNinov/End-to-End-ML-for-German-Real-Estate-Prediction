from __future__ import annotations

import json

import joblib
import pandas as pd

from src import config
from src.data_prep import load_clean_data_with_holdout


def log(msg: str) -> None:
    print(msg, flush=True)


def _row_to_jsonable(row: pd.Series) -> dict:
    out = {}
    for k, v in row.items():
        if pd.isna(v):
            out[k] = None
        elif isinstance(v, (bool,)):
            out[k] = bool(v)
        elif hasattr(v, "item"):
            out[k] = v.item()
        else:
            out[k] = v
    return out


def main() -> None:
    lift_path = config.ARTIFACT_DIR / "lift_classifier.joblib"
    baserent_path = config.ARTIFACT_DIR / "baserent_regressor.joblib"
    if not lift_path.exists() or not baserent_path.exists():
        raise FileNotFoundError(
            f"Missing artifacts. Run train_lift.py and train_baserent.py first.\n"
            f"  lift:     {lift_path} exists={lift_path.exists()}\n"
            f"  baserent: {baserent_path} exists={baserent_path.exists()}"
        )

    log("Loading 100-record holdout...")
    _, holdout = load_clean_data_with_holdout(
        n_holdout=config.HOLDOUT_N, random_state=config.RANDOM_STATE
    )
    log(f"Holdout shape: {holdout.shape}")

    log("Loading pipelines...")
    lift_pipe = joblib.load(lift_path)
    baserent_pipe = joblib.load(baserent_path)

    log("Predicting on holdout...")
    lift_preds = lift_pipe.predict(holdout[config.LIFT_FEATURES]).tolist()
    baserent_preds = baserent_pipe.predict(holdout[config.BASERENT_FEATURES]).tolist()

    records = []
    for i, (_, row) in enumerate(holdout.iterrows()):
        lift_features = _row_to_jsonable(row[config.LIFT_FEATURES])
        baserent_features = _row_to_jsonable(row[config.BASERENT_FEATURES])
        records.append(
            {
                "id": i,
                "lift_features": lift_features,
                "lift_actual": int(row[config.LIFT_TARGET]),
                "lift_predicted": int(lift_preds[i]),
                "baserent_features": baserent_features,
                "baserent_actual": float(row[config.BASERENT_TARGET]),
                "baserent_predicted": round(float(baserent_preds[i]), 2),
            }
        )

    payload = {
        "generated_from": (
            f"{config.DATA_PATH.name} ({config.HOLDOUT_N}-record holdout, "
            f"seed={config.RANDOM_STATE})"
        ),
        "records": records,
    }
    out_path = config.STATIC_DIR / "sample_records.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Wrote {len(records)} records to {out_path}")

    lift_match = sum(1 for r in records if r["lift_actual"] == r["lift_predicted"])
    baserent_diffs = [
        abs(r["baserent_actual"] - r["baserent_predicted"]) for r in records
    ]
    log(f"\nHoldout sanity:")
    log(f"  Lift accuracy on holdout: {lift_match}/{len(records)} = {lift_match/len(records):.2%}")
    log(f"  BaseRent MAE on holdout:  {sum(baserent_diffs)/len(baserent_diffs):.2f} EUR")
    log(f"  BaseRent max diff:        {max(baserent_diffs):.2f} EUR")


if __name__ == "__main__":
    main()
