# End-to-End ML for German Real Estate Prediction

A scientific ML notebook turned into a deployable web service. Two scikit-learn pipelines predict (1) whether a German apartment has an elevator and (2) its monthly base rent in euros. Both are served by a FastAPI backend with a vanilla-HTML form, and a 100-row holdout dataset lets visitors see real predicted-vs-actual comparisons live in the page.

## Headline metrics (v2)

| Model | Metric | Value |
|---|---|---|
| **XGBoost — base rent (EUR/month)** | Test R² | **0.8860** |
| | Test MAE | **€88.73** |
| | 5-fold CV R² (20k subsample) | 0.8806 ± 0.0023 |
| | Holdout MAE (100 unseen records) | €79.06 |
| **Gradient Boosting — has elevator** | Test accuracy | 0.7641 |
| | Class-1 recall (has lift) | **0.6226** |
| | Macro F1 | 0.7026 |

Same 80 m² apartment with every other feature held constant, varying only the city — the regressor's geographic intuition is real:

```
München     (Bayern)         : €1286
Hamburg     (Hamburg)         : €943
Berlin      (Berlin)          : €821
Dresden     (Sachsen)         : €597
Magdeburg   (Sachsen-Anhalt)  : €521
```

## Project story

This started as a research notebook ([`Machine Learning for German Real Estate Price Prediction.ipynb`](Machine%20Learning%20for%20German%20Real%20Estate%20Price%20Prediction.ipynb)) comparing 10 ML models on the [German Apartment Rental Offers dataset](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany) with MLflow experiment tracking. The notebook identified Gradient Boosting (for elevator prediction) and XGBoost (for rent regression) as the best models.

The commercial version takes those conclusions and operationalizes them:

- **v1** — Faithful refactor: same hyperparameters as the notebook, but with three production fixes (target leakage removed, OneHotEncoder for inference safety, joblib persistence). Test R² 0.72, MAE €147.
- **v2** — Recommendation-driven improvements: added geographic features (`regio1` + `regio2` via TargetEncoder), wrapped the regressor in `TransformedTargetRegressor` with `log1p`/`expm1` for the right-skewed target, removed PCA (which turned out to be destroying signal in tree models), and applied class-balanced sample weighting to the elevator classifier. **Test R² jumped to 0.89, MAE halved.**

Full details:
- [`PROJECT_EVOLUTION.md`](PROJECT_EVOLUTION.md) — interview-ready walkthrough of every improvement, with anticipated Q&A.
- [`MODEL_IMPROVEMENTS.md`](MODEL_IMPROVEMENTS.md) — tiered recommendation backlog (what was implemented, what's queued for v3).
- [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) — phased build plan from notebook → service.

## Tech stack

- **Modeling:** scikit-learn 1.6 (Gradient Boosting, ColumnTransformer, TargetEncoder, TransformedTargetRegressor, PCA), XGBoost 3
- **API:** FastAPI + uvicorn, pydantic v2
- **Frontend:** vanilla HTML/CSS/JS (no framework)
- **Persistence:** joblib (sklearn pipelines), JSON (metadata + sample records)

## Quick start

```bash
pip install -r requirements.txt

# Download dataset from Kaggle (link above) and place at:
#   ./german_realestate_data.csv

python -m src.train_lift          # ~10 minutes (Gradient Boosting on 161k rows)
python -m src.train_baserent      # ~10 seconds (XGBoost)
python -m src.export_samples      # ~1 second  (produces sample_records.json)

uvicorn api.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000/ in a browser
```

The training scripts write four files into `artifacts/`:
- `lift_classifier.joblib` + `lift_metadata.json`
- `baserent_regressor.joblib` + `baserent_metadata.json`

…plus `api/static/sample_records.json` (100 records the models never saw during training, used by the demo page).

## API

| Method | Endpoint | Body | Returns |
|---|---|---|---|
| GET | `/` | — | HTML form |
| GET | `/metadata` | — | Vocabularies + training metrics for both models |
| GET | `/static/sample_records.json` | — | 100 holdout records with actuals and predictions |
| POST | `/predict_lift` | `LiftFeatures` JSON | `{prediction, probability_no_lift, probability_lift}` |
| POST | `/predict_baserent` | `BaseRentFeatures` JSON | `{predicted_base_rent_eur}` |

Empty fields can be sent as `null` — the pipeline's `SimpleImputer(strategy="median")` fills them.

## Repository layout

```
.
├── Machine Learning for German Real Estate Price Prediction.ipynb  # research notebook
├── Machine Learning for German Real Estate Price Prediction.py     # percent-format export
├── src/
│   ├── config.py              # paths, column lists, hyperparameters (single source of truth)
│   ├── data_prep.py           # CSV cleaning + 100-record holdout
│   ├── pipelines.py           # build_lift_pipeline() + build_baserent_pipeline()
│   ├── train_lift.py          # produces lift_classifier.joblib + metadata
│   ├── train_baserent.py      # produces baserent_regressor.joblib + metadata
│   └── export_samples.py      # produces sample_records.json
├── api/
│   ├── main.py                # FastAPI app + endpoints
│   ├── schemas.py             # pydantic feature schemas
│   └── static/
│       ├── index.html         # form + training reports + load-real-example dropdown
│       └── sample_records.json
├── artifacts/                 # serialized pipelines + metadata
├── requirements.txt
├── README.md
├── IMPLEMENTATION_PLAN.md     # phased build plan
├── MODEL_IMPROVEMENTS.md      # tiered improvement backlog
└── PROJECT_EVOLUTION.md       # interview-prep walkthrough of v1 → v2
```

## What v2 changed (one-liners)

1. **Added `regio1` + `regio2`.** Location is the strongest predictor of German rent. `regio2` (407 cities) uses `TargetEncoder` to avoid OneHot dimensionality blowup.
2. **Removed PCA from the regression pipeline.** Tree models don't benefit from PCA; it was actively destroying the geographic signal. Single biggest debugging-story moment.
3. **Log-transformed regression target.** `TransformedTargetRegressor` with `log1p`/`expm1` handles the right-skewed rental distribution.
4. **Added `numberOfFloors` + `interiorQual`.** Building height is mechanically the strongest lift predictor.
5. **Class-balanced sample weights for the classifier.** Lift class-1 recall 0.36 → 0.62; macro F1 0.68 → 0.70.
6. **Stratified split + removed `livingSpaceRange`.** Hygiene fixes.

## What's still imperfect (honest limitations)

PCA still in the Lift pipeline (should remove and benchmark), no `RandomizedSearchCV` retune over the v2 feature space, no SHAP / per-prediction explanations, no tests, no Dockerfile, no CI. All on the v3 roadmap in [`MODEL_IMPROVEMENTS.md`](MODEL_IMPROVEMENTS.md).

## License

MIT. The Kaggle dataset is subject to its own terms — see [Kaggle's dataset page](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany).
