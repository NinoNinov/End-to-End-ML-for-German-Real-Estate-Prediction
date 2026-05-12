# Refactor notebook → 2 production pipelines + FastAPI site

## How to use this plan

This document is structured so it can be executed across multiple sessions. If context runs out mid-execution, mark the phase status below before stopping — the next session can pick up at the first unchecked phase using only what is committed to disk.

Each phase has:
- **Goal** — what this phase produces.
- **Prerequisites** — what must already exist on disk.
- **Files** — what to create or modify in this phase.
- **Verify** — exact commands to confirm phase success before moving on.

## Phase status

```
[ ] Phase 0 — Foundation (project tree + requirements.txt + config.py)
[ ] Phase 1 — Data prep module (cleaning + 100-record holdout)
[ ] Phase 2 — Pipeline builders (sklearn Pipelines for both tasks)
[ ] Phase 3 — Train Lift classifier (Gradient Boosting → joblib)
[ ] Phase 4 — Train BaseRent regressor (XGBoost → joblib)
[ ] Phase 5 — Export 100 holdout sample records to JSON
[ ] Phase 6 — FastAPI backend (schemas + endpoints)
[ ] Phase 7 — HTML form with "Load real example" dropdown
[ ] Phase 8 — End-to-end verification
```

When resuming: edit this block to mark `[x]` for completed phases. Anyone resuming reads this block first, then jumps to the first `[ ]` phase.

---

## Context

The notebook `Machine Learning for German Real Estate Price Prediction.py` is a research artifact: it loads `german_realestate_data.csv` (the notebook hard-codes `Germany Real Estate2.csv` — see §Notes), cleans 268,850 rows down to ~202,180 × 30, and trains many models inline with MLflow tracking. Two of those models are the ones the user wants for a public-facing site:

- **Classification — "Lift Problem":** GradientBoostingClassifier predicting whether an apartment has an elevator (`lift`). Notebook reports test accuracy ≈ 0.851.
- **Regression — base rent:** XGBRegressor (with PolynomialFeatures degree=2) predicting `baseRent`. Notebook reports test R² ≈ 0.722 (on a normalized target).

Goal: turn these two models into independent, serializable `sklearn.pipeline.Pipeline` artifacts plus a FastAPI service + simple HTML form, so a user can fill in apartment features and receive predictions. The CV story is: "I took my first ML notebook and turned it into a deployable web service."

User decisions already locked in:
- **Hybrid preprocessing:** keep MinMaxScaler + KNNImputer + PCA from notebook, but swap LabelEncoder → OneHotEncoder(handle_unknown='ignore') for inference safety.
- **Deliverable:** two `.joblib` artifacts + FastAPI + static HTML form.
- **Class imbalance:** replicate notebook exactly (no SMOTE / class_weight).
- **Holdout:** 100 records carved off before train/test split, exported to `sample_records.json` so the site can demo predicted-vs-actual.

---

## Evaluation of the original notebook (for the CV narrative)

This is your first ML project — judging it by senior-engineer standards isn't the right yardstick. What matters for the CV is **what you can demonstrate you've learned about it retrospectively**. Here is an honest review.

### Strengths (worth highlighting on CV)

1. **Modeling breadth.** You compared 5 classifiers (LogReg, RandomForest, GradientBoosting, SVC, KNN) and 5 regressors (LinearReg, RandomForest, GradientBoosting+Poly, XGBoost+Poly, SVR) for the same task. Most first projects pick one model and stop — you actually did the comparison.
2. **MLflow tracking from day one.** Logging metrics, hyperparameters, and artifacts in a tracking server (rather than copy-pasting numbers into the notebook) is a habit a lot of senior engineers still don't have.
3. **Hyperparameter tuning was real.** Used `RandomizedSearchCV` with cross-validation to pick `KNNImputer.n_neighbors=7` rather than guessing. Used `KFold` for cross-validation.
4. **Reasonable feature engineering.** Created `description_word_count` and `facilities_word_count` from raw text — a smart trick when you don't want to do full NLP.
5. **Outlier filtering.** Z-score-based filtering on `livingSpace + baseRent` is a defensible choice (the German rental dataset has pricing outliers in the millions, and the model would chase them).
6. **Reproducibility intent.** `random_state=42` set consistently across `train_test_split`, model constructors, and `RandomizedSearchCV`.
7. **Multiple metrics per task.** Classification: accuracy + precision + recall + F1 per class + confusion matrix. Regression: MSE + R² (train and test). You weren't satisfied with just accuracy/R².
8. **Acknowledged class imbalance.** The markdown notes that 80.2% accuracy may not reflect minority-class performance. Recognizing the limitation is more important than fixing it on a first pass.

### Weaknesses (areas to mention only if asked, framed as "things I improved in v2")

These are concrete and fixable — you'll address them in this refactor, which is the *good* CV story.

1. **No artifact persistence to disk.** Models lived only in MLflow's tracking server. Killing the server = losing the models. No `joblib.dump`. **Fix in this plan: Phases 3, 4 produce `.joblib` files.**
2. **Per-column `LabelEncoder` is not deployable.** Each categorical was encoded with its own `LabelEncoder`, stored in a dict. There is no clean way to apply the same encoding to a single new row at inference time, and unseen categories would crash. **Fix: Phase 2 uses `OneHotEncoder(handle_unknown='ignore')` inside a `ColumnTransformer`.**
3. **The regression target was MinMax-scaled.** `baseRent` was scaled to [0,1] alongside the features, then the regressor predicted the scaled value. You can't return Euros to a user without storing the scaler's min/max for `baseRent` and inverting. **Fix: Phase 4 trains against raw Euros.**
4. **MLflow hyperparameter logging has bugs.** XGBoost was constructed with `n_estimators=200, max_depth=4` but `mlflow.log_param` recorded `n_estimators=100, max_depth=3`. This makes the experiment unreproducible from MLflow alone — the only reliable record is the source code. **Mention only if asked**; the plan doesn't reintroduce MLflow.
5. **No `stratify=y` in the classification split.** With ~20% imbalance, an unstratified split can shift class proportions enough to change reported accuracy by a percent or two. **Plan replicates notebook (no stratify) per your decision, but flag this as known.**
6. **Markdown header mismatched the code.** A markdown cell labelled "Predicting Balcony" sits above code that actually predicts `lift`. Easy to miss in a notebook, embarrassing in a portfolio piece. **Fix: this refactor uses `lift` consistently in code, schemas, endpoints, UI.**
7. **No feature importance / residual analysis.** With XGBoost and GradientBoosting, you have free `feature_importances_` and SHAP. You reported point metrics only. **Optional Phase 9 (not in current plan) could add this.**
8. **PCA applied without explained-variance justification.** `n_components=9` for Lift and `n=6` for BaseRent are stated as choices without a scree plot or explained-variance ratio. Plan keeps them per your decision; in a v3 you'd justify with `pca.explained_variance_ratio_.cumsum()`.
9. **KNNImputer fit on full dataset before train/test split.** This is mild data leakage (the imputer "saw" the test rows when computing neighbors). **Fix: Phase 2 puts KNNImputer inside the Pipeline, so it is fit only on the training fold.**
10. **No requirements.txt / no environment lock.** A reviewer cloning the repo can't run the code. **Fix: Phase 0.**

### How to talk about this in a CV / interview

Don't claim "production ML expertise" — claim what you actually did:
- "Built a research notebook comparing 10 ML models for German real-estate price and amenity prediction, tracked with MLflow."
- "Refactored the research notebook into two scikit-learn Pipelines (Gradient Boosting + XGBoost), serialized as `.joblib`, and deployed behind a FastAPI service with a browser form."
- "Identified and fixed five issues from the original notebook: target-scaling leakage, brittle LabelEncoder at inference, missing artifact persistence, missing dependency lock, mid-pipeline imputer leakage."

That's a much stronger story than "I built a perfect ML system on the first try" — and it's honest.

---

## Comments on your ideas

1. **PCA stays in the pipeline → feature interpretability is lost.** The model sees PC1..PC9 (or PC6) instead of human-readable features. Preserves your reported scores, but blocks future "this prediction was driven by `livingSpace`" UI affordances.
2. **Two independent pipelines, not one shared.** Feature subsets and PCA dims differ — a shared base would be premature abstraction.
3. **`OneHotEncoder` is the single biggest production-readiness win.** `handle_unknown='ignore'` keeps the API up against unseen categories.
4. **Quirk:** Lift classifier takes `baseRent`/`totalRent` as inputs; BaseRent regressor takes `lift` as a checkbox. The two forms stand alone — they don't trivially chain.
5. **KNNImputer is a free UX feature.** Optional form fields → blanks imputed at inference time.
6. **Regression target stays in raw Euros (deliberate notebook deviation).** R² is scale-invariant so 0.72 still holds; MAE will be ≈ 100–250 EUR (notebook's `0.00445` was on a normalized target — not comparable).
7. **MLflow drops out of the runtime path.** Stays in the notebook for experimentation; API only needs joblib.
8. **100-record holdout for site smoke testing.** Carved off before train/test split, exported with predictions + actuals so the HTML form can offer "Load real example" comparisons.

---

## Architecture (whole system at a glance)

```
<project root>/
├── Machine Learning for German Real Estate Price Prediction.py    (existing reference)
├── Machine Learning for German Real Estate Price Prediction.ipynb (existing reference)
├── german_realestate_data.csv                                     (existing data)
├── requirements.txt                                               Phase 0
├── src/
│   ├── __init__.py                                                Phase 0
│   ├── config.py                                                  Phase 0
│   ├── data_prep.py                                               Phase 1
│   ├── pipelines.py                                               Phase 2
│   ├── train_lift.py                                              Phase 3
│   ├── train_baserent.py                                          Phase 4
│   └── export_samples.py                                          Phase 5
├── api/
│   ├── __init__.py                                                Phase 6
│   ├── schemas.py                                                 Phase 6
│   ├── main.py                                                    Phase 6
│   └── static/
│       ├── index.html                                             Phase 7
│       └── sample_records.json                                    Phase 5 output
└── artifacts/
    ├── lift_classifier.joblib                                     Phase 3 output
    ├── lift_metadata.json                                         Phase 3 output
    ├── baserent_regressor.joblib                                  Phase 4 output
    └── baserent_metadata.json                                     Phase 4 output
```

Hyperparameters (used in Phases 2–4):
- **GradientBoostingClassifier (Lift):** `n_estimators=200, learning_rate=0.1, max_depth=3, min_samples_split=2, min_samples_leaf=2, random_state=42`
- **XGBRegressor (BaseRent):** `n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42`
- **KNNImputer:** `n_neighbors=7`
- **PCA:** `n_components=9` (Lift), `n_components=6` (BaseRent)
- **PolynomialFeatures:** `degree=2` (BaseRent only)
- **train_test_split:** `test_size=0.2, random_state=42, stratify=None`

Column-role groupings:
- **Lift numeric (MinMax):** `livingSpace, baseRent, totalRent, floor, yearConstructed, noParkSpaces, livingSpaceRange`
- **Lift categorical (OneHot):** `typeOfFlat, condition`
- **Lift boolean (cast→int):** `cellar, garden`
- **BaseRent numeric (MinMax):** `livingSpace, floor, yearConstructed, serviceCharge, pricetrend, picturecount, facilities_word_count, noRooms`
- **BaseRent boolean (cast→int):** `lift, garden`

---

## Phase 0 — Foundation

**Goal:** scaffold the directory tree, lock dependencies, and write the single source of truth (`config.py`).

**Prerequisites:** Python 3.10+, the existing CSV `german_realestate_data.csv` in the project root.

**Files:**

- `requirements.txt`:
  ```
  pandas==2.2.2
  numpy==1.26.4
  scikit-learn==1.5.1
  xgboost==2.1.1
  joblib==1.4.2
  fastapi==0.115.0
  uvicorn[standard]==0.30.6
  pydantic==2.9.2
  ```
- `src/__init__.py` — empty.
- `src/config.py` — constants only:
  - `DATA_PATH = Path(__file__).resolve().parents[1] / "german_realestate_data.csv"`
  - `ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts"`
  - `RANDOM_STATE = 42`, `TEST_SIZE = 0.2`, `KNN_N_NEIGHBORS = 7`
  - `Z_THRESHOLD = 5`, `MAX_NAN_PER_ROW = 5`, `HOLDOUT_N = 100`
  - `COLUMNS_TO_DROP = ['street', ...]` (21 names from notebook line 120)
  - `LIFT_FEATURES = [...]` (11 cols from notebook line 397), `LIFT_TARGET = 'lift'`, `LIFT_PCA_N = 9`
  - `BASERENT_FEATURES = [...]` (10 cols from notebook line 761), `BASERENT_TARGET = 'baseRent'`, `BASERENT_PCA_N = 6`
  - Column-role lists (numeric / categorical / boolean) per task — see Architecture section.
- Create empty dirs: `artifacts/`.

**Verify:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "from src import config; print(config.DATA_PATH.exists(), len(config.LIFT_FEATURES), len(config.BASERENT_FEATURES))"
# Expect: True 11 10
```

---

## Phase 1 — Data prep module

**Goal:** load the CSV and apply training-only row-mutating cleanup; carve off a 100-record holdout for the site demo.

**Prerequisites:** Phase 0 complete.

**Files:** `src/data_prep.py` with two public functions.

`load_clean_data() -> pd.DataFrame`:
1. `pd.read_csv(DATA_PATH, low_memory=False, na_values=['NA'])`
2. Derive `description_word_count` and `facilities_word_count` from raw text columns BEFORE dropping them.
3. `df.drop(columns=COLUMNS_TO_DROP)` (21-name list).
4. `df = df[df.isna().sum(axis=1) <= MAX_NAN_PER_ROW]`
5. Z-score outlier filter: drop rows where `|z(livingSpace) + z(baseRent)| > Z_THRESHOLD`.
6. `return df.reset_index(drop=True)`. Expected shape ≈ `(202180, 30)`.

`load_clean_data_with_holdout(n_holdout=100, random_state=42) -> tuple[pd.DataFrame, pd.DataFrame]`:
- Calls `load_clean_data()`, samples `n_holdout` rows with the seed, returns `(trainable, holdout)` both reset_index'd. Holdout still has raw, unencoded values.

**Verify:**
```powershell
python -c "from src.data_prep import load_clean_data, load_clean_data_with_holdout; df = load_clean_data(); print(df.shape); a,b = load_clean_data_with_holdout(); print(a.shape, b.shape)"
# Expect approximately:
#   (202180, 30)
#   (202080, 30) (100, 30)
```

---

## Phase 2 — Pipeline builders

**Goal:** define both sklearn `Pipeline` objects. No fitting yet.

**Prerequisites:** Phase 1 complete.

**Files:** `src/pipelines.py`.

Shared helper:
```python
bool_to_int = FunctionTransformer(
    lambda X: np.asarray(X).astype(float),
    feature_names_out='one-to-one',
    validate=False,
)
```

`build_lift_pipeline()`:
```
ColumnTransformer([
  ('num',  MinMaxScaler(),                         <7 numeric cols>),
  ('cat',  OneHotEncoder(handle_unknown='ignore', sparse_output=False),
                                                   ['typeOfFlat','condition']),
  ('bool', bool_to_int,                            ['cellar','garden']),
], remainder='drop')
→ KNNImputer(n_neighbors=7)
→ PCA(n_components=9)
→ GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3,
                             min_samples_split=2, min_samples_leaf=2, random_state=42)
```

`build_baserent_pipeline()`:
```
ColumnTransformer([
  ('num',  MinMaxScaler(),  <8 numeric cols>),
  ('bool', bool_to_int,     ['lift','garden']),
], remainder='drop')
→ KNNImputer(n_neighbors=7)
→ PCA(n_components=6)
→ PolynomialFeatures(degree=2)
→ XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1,
               subsample=0.8, colsample_bytree=0.8, random_state=42)
```

**Verify:** smoke-fit both on 500 rows.
```powershell
python -c "from src.data_prep import load_clean_data; from src.pipelines import build_lift_pipeline, build_baserent_pipeline; from src import config; df = load_clean_data().head(500); p1 = build_lift_pipeline(); p1.fit(df[config.LIFT_FEATURES], df[config.LIFT_TARGET].astype(int)); p2 = build_baserent_pipeline(); p2.fit(df[config.BASERENT_FEATURES], df[config.BASERENT_TARGET].astype(float)); print('OK')"
# Expect: OK
```

---

## Phase 3 — Train Lift classifier

**Goal:** fit the Lift pipeline on the trainable subset, evaluate, save artifact + metadata.

**Prerequisites:** Phases 0–2 complete.

**Files:** `src/train_lift.py`.

Steps:
1. `df_train, _ = load_clean_data_with_holdout(n_holdout=100, random_state=42)` — discard the holdout DataFrame here; Phase 5 re-derives it with the same seed.
2. `X = df_train[LIFT_FEATURES].copy(); y = df_train[LIFT_TARGET].astype(int)`.
3. `train_test_split(test_size=0.2, random_state=42)` (no stratify, matches notebook).
4. `pipe = build_lift_pipeline(); pipe.fit(X_train, y_train)`.
5. Print: `accuracy_score`, `classification_report`, `confusion_matrix`.
6. `joblib.dump(pipe, ARTIFACT_DIR / "lift_classifier.joblib")`.
7. Build `lift_metadata.json`:
   ```
   {
     "task": "lift_classification",
     "feature_order": LIFT_FEATURES,
     "numeric_features": [...],
     "categorical_features": ["typeOfFlat","condition"],
     "boolean_features": ["cellar","garden"],
     "categorical_vocab": {
        "typeOfFlat": sorted(df_train['typeOfFlat'].dropna().unique().tolist()),
        "condition":  sorted(df_train['condition'].dropna().unique().tolist())
     },
     "numeric_ranges": {col: {"min":..,"max":..,"median":..} for col in numeric_features},
     "test_accuracy": float(acc),
     "trained_rows": int(len(X_train)),
     "sklearn_version": ..., "xgboost_version": ...
   }
   ```

**Verify:**
```powershell
python -m src.train_lift
# Expect: test accuracy ≈ 0.85, confusion matrix printed.
ls artifacts/lift_classifier.joblib, artifacts/lift_metadata.json
```

---

## Phase 4 — Train BaseRent regressor

**Goal:** fit the BaseRent pipeline on the trainable subset (raw Euro target), evaluate, save artifact + metadata.

**Prerequisites:** Phases 0–2 complete (Phase 3 not strictly required, but normally run before).

**Files:** `src/train_baserent.py`.

Differences from `train_lift.py`:
- Loads via `load_clean_data_with_holdout(n_holdout=100, random_state=42)` (same seed → same 100 rows held out).
- `y = df_train[BASERENT_TARGET].astype(float)` — **raw Euros, not normalized**.
- Metrics: `mean_squared_error`, `mean_absolute_error`, `r2_score`.
- Add 5-fold CV: `cross_val_score(pipe, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring='r2')` — uses your `KFold` import; gives a CV R² alongside the holdout R².
- `categorical_vocab: {}` (no string cats).

**Verify:**
```powershell
python -m src.train_baserent
# Expect: R² test ≈ 0.71–0.73, MAE ≈ 100–250 EUR.
ls artifacts/baserent_regressor.joblib, artifacts/baserent_metadata.json
```

---

## Phase 5 — Export 100 holdout sample records

**Goal:** materialize the 100-record holdout into a JSON the HTML page can fetch, with both actuals and pipeline predictions.

**Prerequisites:** Phases 0, 1, 3, 4 complete (needs both joblib artifacts).

**Files:** `src/export_samples.py`, output `api/static/sample_records.json`.

Steps:
1. `_, holdout = load_clean_data_with_holdout(n_holdout=100, random_state=42)` — same seed, identical 100 rows that the trainers excluded.
2. Load both pipelines via `joblib.load`.
3. Run `lift_pipe.predict` on `holdout[LIFT_FEATURES]`; run `baserent_pipe.predict` on `holdout[BASERENT_FEATURES]`.
4. Convert NaN → None for JSON safety: `holdout.where(pd.notnull(holdout), None)`.
5. Build a list of 100 records, each shaped:
   ```
   {
     "id": <row index>,
     "lift_features": {<11 cols, raw values, None for NaN>},
     "lift_actual": int,
     "lift_predicted": int,
     "baserent_features": {<10 cols>},
     "baserent_actual": float,
     "baserent_predicted": float
   }
   ```
6. `json.dump({"generated_from": "...", "records": [...]}, ...)` to `api/static/sample_records.json`.

Failing fast if either joblib is missing is better than producing a partial JSON.

**Verify:**
```powershell
mkdir api\static -Force
python -m src.export_samples
python -c "import json; d = json.load(open('api/static/sample_records.json', encoding='utf-8')); print(len(d['records']), d['records'][0].keys())"
# Expect: 100  dict_keys(['id','lift_features','lift_actual','lift_predicted','baserent_features','baserent_actual','baserent_predicted'])
```

---

## Phase 6 — FastAPI backend

**Goal:** stand up the prediction API.

**Prerequisites:** Phases 3, 4, 5 complete (needs both joblibs and the sample JSON).

**Files:**

`api/__init__.py` — empty.

`api/schemas.py`:
```python
class LiftFeatures(BaseModel):
    livingSpace: Optional[float] = None
    baseRent: Optional[float] = None
    totalRent: Optional[float] = None
    floor: Optional[float] = None
    yearConstructed: Optional[float] = None
    noParkSpaces: Optional[float] = None
    typeOfFlat: Optional[str] = None
    condition: Optional[str] = None
    cellar: Optional[bool] = None
    garden: Optional[bool] = None
    livingSpaceRange: Optional[int] = None

class BaseRentFeatures(BaseModel):
    livingSpace: Optional[float] = None
    floor: Optional[float] = None
    yearConstructed: Optional[float] = None
    lift: Optional[bool] = None
    serviceCharge: Optional[float] = None
    pricetrend: Optional[float] = None
    picturecount: Optional[float] = None
    facilities_word_count: Optional[float] = None
    noRooms: Optional[float] = None
    garden: Optional[bool] = None
```

`api/main.py`:
- `@app.on_event("startup")` loads `lift_classifier.joblib`, `baserent_regressor.joblib`, both metadata JSONs into `app.state`.
- `GET /metadata` → returns both metadata dicts (powers HTML dropdowns).
- `POST /predict_lift` → wraps `LiftFeatures` payload as a 1-row `pd.DataFrame`, returns `{prediction, probability_no_lift, probability_lift}`.
- `POST /predict_baserent` → 1-row DataFrame, returns `{predicted_base_rent_eur: round(pred, 2)}`.
- `GET /` serves `static/index.html`; `/static` mounts the static dir (so `sample_records.json` is reachable at `/static/sample_records.json`).

**Verify:**
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
# In a separate shell:
curl http://127.0.0.1:8000/metadata
curl -X POST http://127.0.0.1:8000/predict_lift -H "Content-Type: application/json" `
  -d '{\"livingSpace\":86,\"baseRent\":595,\"totalRent\":840,\"floor\":1,\"yearConstructed\":1965,\"noParkSpaces\":1,\"typeOfFlat\":\"ground_floor\",\"condition\":\"well_kept\",\"cellar\":true,\"garden\":false,\"livingSpaceRange\":4}'
curl -X POST http://127.0.0.1:8000/predict_baserent -H "Content-Type: application/json" `
  -d '{\"livingSpace\":86,\"floor\":1,\"yearConstructed\":1965,\"lift\":false,\"serviceCharge\":245,\"pricetrend\":4.62,\"picturecount\":6,\"facilities_word_count\":40,\"noRooms\":4,\"garden\":false}'
# Expect: 200 responses with prediction JSON.
```

---

## Phase 7 — HTML form

**Goal:** browser-facing single page that drives both prediction endpoints and showcases predicted-vs-actual via the holdout examples.

**Prerequisites:** Phase 6 complete and uvicorn running.

**Files:** `api/static/index.html` — vanilla HTML + JS, no framework.

On page load, run two `fetch` calls in parallel:
1. `fetch('/metadata')` — populate `<select id="typeOfFlat">` and `<select id="condition">` with their vocabularies; set `placeholder` on each numeric `<input type="number">` to the median value.
2. `fetch('/static/sample_records.json')` — populate `<select id="example_picker">` with options like `Example #N (livingSpace=86m², baseRent=595€)`. Selecting an option:
   - Pre-fills both forms with `lift_features` and `baserent_features` values.
   - Renders the actuals next to each form (`Actual lift: yes / Actual baseRent: 595 €`).

Two side-by-side `<form>` elements. Submit handler builds JSON, sends empty inputs as `null` (NOT `""`), POSTs to the relevant endpoint, renders the JSON result into a `<pre>`.

Layout suggestion:
```
+-----------------------------+   +-----------------------------+
| LIFT CLASSIFIER             |   | BASE RENT REGRESSOR         |
| Load example: [select ▾]    |   | (auto-syncs with picker)    |
| Living space:    [    ]     |   | Living space:    [    ]     |
| Base rent:       [    ]     |   | Floor:           [    ]     |
| Total rent:      [    ]     |   | Year constructed:[    ]     |
| Floor:           [    ]     |   | Has lift:        [ ]        |
| Year constructed:[    ]     |   | Service charge:  [    ]     |
| Park spaces:     [    ]     |   | Price trend:     [    ]     |
| Type of flat:    [select ▾] |   | Picture count:   [    ]     |
| Condition:       [select ▾] |   | Facilities words:[    ]     |
| Has cellar:      [ ]        |   | No. rooms:       [    ]     |
| Has garden:      [ ]        |   | Has garden:      [ ]        |
| Living range:    [    ]     |   |                             |
| [Predict lift]              |   | [Predict base rent]         |
| Predicted: ?                |   | Predicted: ? €              |
| Actual:    ? (from example) |   | Actual:    ? € (example)    |
+-----------------------------+   +-----------------------------+
```

**Verify:**
```powershell
Start-Process http://127.0.0.1:8000/
# Manual: dropdowns populated, "Load real example" has 100 entries, both forms submit, predicted vs actual visible after loading an example.
```

---

## Phase 8 — End-to-end verification

**Goal:** prove the whole stack works together and gather numbers for the CV write-up.

**Prerequisites:** all previous phases complete.

Steps:
1. **Cold-restart:** stop uvicorn, delete the venv, recreate from `requirements.txt`, retrain both models, re-export samples, restart uvicorn. Confirms reproducibility from a clean state.
2. **API contract:** `curl /metadata`, `/predict_lift`, `/predict_baserent` and confirm response schemas match Phase 6 description.
3. **Browser smoke:** load `/`, pick example #0, click both predict buttons, confirm predicted values match the JSON's `lift_predicted` / `baserent_predicted` (within rounding).
4. **Mismatch check:** find one example where `lift_predicted != lift_actual` and one where `|baserent_predicted - baserent_actual| > 200`. Confirm the form shows them side by side.
5. **Capture metrics for CV:** record `test_accuracy` from `lift_metadata.json` and `r2_test` / `mae_test` from `baserent_metadata.json`. These are your headline numbers.

**Done criteria:**
- Both `.joblib` files exist and load on a fresh interpreter.
- Both POST endpoints return < 100ms.
- HTML form renders, dropdowns populated, example picker pre-fills both forms, predicted-vs-actual visible.
- Rebuilding from scratch (delete `artifacts/` + `api/static/sample_records.json`, re-run Phases 3–5) produces byte-identical-or-functionally-identical artifacts.

---

## Notes / loose ends

- The notebook reads `Germany Real Estate2.csv`; the file present on disk is `german_realestate_data.csv`. `config.DATA_PATH` points at the latter. If they're different files you'll get a clear `FileNotFoundError`.
- MLflow is intentionally not in `requirements.txt` — keep it as a notebook-only dependency.
- No class-balancing for the lift classifier (per your decision). To add SMOTE later: swap `Pipeline` → `imblearn.pipeline.Pipeline` and insert `SMOTE(random_state=42)` between `pca` and `clf`. Adds the `imbalanced-learn` dep.
- After completion, consider an optional Phase 9: feature-importance plot for the Lift classifier (using `permutation_importance`, since PCA breaks the direct `feature_importances_` link) — good for the CV story.
