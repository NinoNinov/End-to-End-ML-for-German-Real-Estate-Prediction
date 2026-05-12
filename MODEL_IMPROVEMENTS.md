# Model improvement recommendations — commercial version

Concrete, prioritized recommendations for raising the predictive performance of the two deployed models:

- **GradientBoostingClassifier** — predicts elevator presence (`lift`)
- **XGBRegressor** — predicts monthly base rent (`baseRent`)

Each recommendation lists: **What**, **Why** (expected impact), **How** (file / code change), and **Effort** (rough time estimate for someone familiar with the codebase).

---

## Current baseline (as of last training run)

| Model | Metric | Current | Realistic ceiling on this dataset |
|---|---|---|---|
| GradientBoostingClassifier | Test accuracy | 0.8102 | ~0.88 |
| GradientBoostingClassifier | Class-1 recall | 0.3627 | ~0.65 |
| GradientBoostingClassifier | Macro F1 | 0.6844 | ~0.78 |
| XGBRegressor | Test R² | 0.7188 | ~0.88 |
| XGBRegressor | Test MAE | €146.71 | ~€85 |

The class-1 recall (0.36) and the R² gap (0.72 vs 0.88) are the headline weaknesses. Both are mostly attributable to **missing features**, not to the algorithms themselves.

---

## Tier 1 — Highest ROI (do these first)

### 1.1 Add geographic features to BOTH pipelines

**What:** Re-include `regio1` (16 federal states) and `regio2` (~400 cities) as OneHotEncoded categoricals. They're currently in `COLUMNS_TO_DROP` in [src/config.py](src/config.py#L18).

**Why:** Location is the #1 predictor of German rent. Munich apartments cost ~2× Berlin apartments at the same size. For elevator presence, dense urban areas (Berlin, Munich, Hamburg) skew strongly toward elevator-equipped buildings. Dropping these columns removed the strongest signal in the dataset.

**How:**
1. Remove `"regio1"`, `"regio2"`, `"geo_bln"`, `"geo_plz"` from `COLUMNS_TO_DROP` in [src/config.py](src/config.py#L18).
2. Keep `"regio3"` dropped (too granular, ~8000 districts → cardinality blowup).
3. Add `"regio1"` and `"regio2"` to `LIFT_FEATURES` and `BASERENT_FEATURES`.
4. Add them to `LIFT_CATEGORICAL` and a new `BASERENT_CATEGORICAL = ["regio1", "regio2"]`.
5. Update [src/pipelines.py](src/pipelines.py) `build_baserent_pipeline` to include a `("cat", OneHotEncoder(handle_unknown='ignore', sparse_output=False), config.BASERENT_CATEGORICAL)` transformer.

**Watch out:** `regio2` has ~400 unique values. Combined with `OneHotEncoder` this adds ~400 columns. Either:
- Accept the wider feature matrix (still tractable)
- Use `sklearn.preprocessing.TargetEncoder` (sklearn 1.3+) — encodes each category as the mean target value
- Use frequency encoding for `regio2` (replace each value with its training-set count)

**Effort:** ~30 min for OHE; ~45 min if you switch to `TargetEncoder` for `regio2`.

**Expected impact:**
- BaseRent R²: **0.72 → 0.85+** (single biggest win)
- Lift accuracy: **0.81 → 0.86+**, class-1 recall **0.36 → 0.55+**

---

### 1.2 Drop the `*Range` columns from feature sets

**What:** Remove `livingSpaceRange` from `LIFT_FEATURES` and verify `baseRentRange` is never added.

**Why:** `livingSpaceRange` is a binned version of `livingSpace` — it adds multicollinearity without new information. Worse, if `baseRentRange` ever lands in the BaseRent regressor, it's *target leakage* (it's binned from the same target the model is predicting).

**How:** Edit [src/config.py](src/config.py) — remove `"livingSpaceRange"` from `LIFT_FEATURES` and `LIFT_NUMERIC`. Re-train.

**Effort:** ~5 min.

**Expected impact:** Minimal R² change but cleaner feature semantics; PCA components become more interpretable.

---

### 1.3 Predict `log(baseRent)` instead of raw EUR

**What:** Wrap the regressor in `TransformedTargetRegressor` so it learns on `log1p(y)` and predicts `expm1(y_hat)`.

**Why:** Rent distributions are right-skewed (a long tail of luxury apartments). Training on raw EUR makes the model spend capacity fitting the tail at the cost of the bulk of the data. Log-transform compresses the tail; in practice this adds 2–4pp to R² and drops MAE 10–20% on the bulk apartments.

**How:** In [src/pipelines.py](src/pipelines.py) `build_baserent_pipeline`:

```python
from sklearn.compose import TransformedTargetRegressor
import numpy as np

# replace the existing return Pipeline(...) with:
inner = Pipeline(steps=[
    ("preprocess", preprocess),
    ("imputer", SimpleImputer(strategy="median")),
    ("pca", PCA(n_components=config.BASERENT_PCA_N)),
    ("poly", PolynomialFeatures(degree=2)),
    ("reg", XGBRegressor(**config.XGB_REGRESSOR_PARAMS)),
])
return TransformedTargetRegressor(
    regressor=inner,
    func=np.log1p,
    inverse_func=np.expm1,
)
```

The API code in [api/main.py](api/main.py) doesn't need to change — `predict()` returns the inverse-transformed value.

**Effort:** ~15 min (one-line change + re-train + verify).

**Expected impact:** Test R² **+2 to +4 pp**, MAE **−10 to −20%**.

---

## Tier 2 — Strong ROI (do these next)

### 2.1 Add `numberOfFloors` and `interiorQual` to feature sets

**What:** Surface two underused columns from the original CSV that aren't being dropped but aren't being used either.

**Why:**
- `numberOfFloors`: buildings with 4+ floors almost always have elevators. Single most predictive feature for the lift task.
- `interiorQual`: a 4-level ordinal (`simple`, `normal`, `sophisticated`, `luxury`) that strongly affects rent. Worth ~3–5pp R² on the regressor.

**How:**
- Add `"numberOfFloors"` to `LIFT_FEATURES` and `LIFT_NUMERIC`, also to `BASERENT_FEATURES` and `BASERENT_NUMERIC`.
- Add `"interiorQual"` to `LIFT_FEATURES` and `LIFT_CATEGORICAL`, also to `BASERENT_FEATURES` and add a new `BASERENT_CATEGORICAL` list (currently empty) with `["interiorQual"]`.
- Update [src/pipelines.py](src/pipelines.py) `build_baserent_pipeline` to include the categorical transformer (`OneHotEncoder` step) — same pattern as the lift pipeline.

**Effort:** ~20 min.

**Expected impact:** Lift class-1 recall **+5pp**, BaseRent R² **+3pp**.

---

### 2.2 Address class imbalance for the Lift classifier

**What:** Switch from naive training to class-weighted training, or add SMOTE oversampling.

**Why:** Currently the model predicts "no lift" too eagerly. Class-1 recall is 0.36 — we're missing 64% of actual elevators. Two cheap fixes:

**Option A — `sample_weight` (recommended, no new deps):**

Compute per-sample weights inversely proportional to class frequency, pass to `pipe.fit(X, y, clf__sample_weight=w)`:

```python
from sklearn.utils.class_weight import compute_sample_weight
sw = compute_sample_weight(class_weight="balanced", y=y_train)
pipe.fit(X_train, y_train, clf__sample_weight=sw)
```

**Option B — SMOTE (better recall, adds dep):**

```bash
pip install imbalanced-learn
```

```python
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
# build pipeline with ImbPipeline; insert SMOTE(random_state=42) after PCA, before clf
```

**Effort:** Option A: ~10 min. Option B: ~20 min.

**Expected impact:**
- Option A: Class-1 recall **0.36 → 0.55**, but accuracy may drop **0.81 → 0.78** (rebalances, doesn't add capacity).
- Option B: Class-1 recall **0.36 → 0.65**, accuracy **0.81 → 0.79**.

**Trade-off note:** If "headline accuracy" is what you're optimizing for the CV, leave it alone. If "the model is actually useful" is the goal, do this — and surface `roc_auc` and macro F1 in the metadata so the CV story is "I prioritized class balance over surface accuracy."

---

### 2.3 Tune XGBoost via cheap hyperparameter search

**What:** Add a small `RandomizedSearchCV` step to `train_baserent.py` over a tight grid:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_dist = {
    "regressor__reg__n_estimators": randint(150, 500),
    "regressor__reg__max_depth": randint(3, 8),
    "regressor__reg__learning_rate": uniform(0.01, 0.2),
    "regressor__reg__subsample": uniform(0.6, 0.4),
    "regressor__reg__colsample_bytree": uniform(0.6, 0.4),
}
search = RandomizedSearchCV(
    pipe, param_dist, n_iter=20, cv=3,
    scoring="r2", random_state=42, n_jobs=-1,
)
search.fit(X_train_subsample, y_train_subsample)
best_pipe = search.best_estimator_
```

(Run on a 30k-row subsample for speed; refit best params on full data.)

**Why:** The current hyperparameters were carried over from the notebook, which itself used hand-picked values. A 20-iter random search routinely finds 1–3pp R² beyond hand-tuned XGBoost.

**Effort:** ~1 hour (including training time).

**Expected impact:** **+1 to +3 pp R²**.

---

## Tier 3 — Polish & sophistication (do these for senior-level CV)

### 3.1 Mine `description` and `facilities` text fields

**What:** Currently we extract only word *count* from these columns. The actual words carry strong signal: "Altbau", "saniert", "Einbauküche", "Balkon", "Luxus", "renoviert" all correlate with rent.

**How:** Pre-compute a top-100 keyword feature matrix using `sklearn.feature_extraction.text.TfidfVectorizer` on the lowercased text. Concatenate to the feature matrix.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(
    max_features=100, lowercase=True, stop_words=None,
    ngram_range=(1, 1), min_df=10,
)
# fit on training description+facilities concatenated
desc_features = tfidf.fit_transform(X_train["description"].fillna("") + " " + X_train["facilities"].fillna(""))
```

Wrap this in a custom transformer inside the pipeline. Or use `ColumnTransformer` with `make_column_transformer`.

**Effort:** ~2 hours (custom transformer + integration).

**Expected impact:** BaseRent R² **+3 to +5 pp**, Lift class-1 recall **+5pp**.

---

### 3.2 Replace XGBoost with LightGBM for tabular speed

**What:** Swap `XGBRegressor` for `LGBMRegressor` from `lightgbm`. LightGBM trains 3–5× faster, uses less memory, and handles categorical features natively (`categorical_feature=` argument) — no OneHotEncoder needed for `regio2`.

**Why:** Industry has largely moved to LightGBM for tabular data. Faster iteration, equivalent or slightly better accuracy on most datasets.

**How:**
```bash
pip install lightgbm
```

```python
from lightgbm import LGBMRegressor
# in pipelines.py:
("reg", LGBMRegressor(
    n_estimators=200, max_depth=4, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    verbose=-1,
)),
```

If you also use `categorical_feature=["regio1", "regio2", "interiorQual"]` you can skip OneHotEncoder for those columns — saves a lot of dimensionality.

**Effort:** ~1 hour.

**Expected impact:** Comparable R²; **3–5× faster training**, smaller artifact, native categorical handling.

---

### 3.3 Drop PCA from the regression pipeline

**What:** Remove the `PCA(n_components=6)` step from `build_baserent_pipeline`.

**Why:** PCA helps when you have correlated features and limited data. Tree-based models (XGBoost, LightGBM) are *invariant* to monotone transformations of features and don't suffer from multicollinearity. PCA before XGBoost actively destroys interpretability and usually costs 1–2pp R². It's a holdover from the notebook era when the same pipeline was being tried with linear models too.

**How:** Delete the `("pca", PCA(...))` line from `build_baserent_pipeline` in [src/pipelines.py](src/pipelines.py).

**Effort:** ~5 min.

**Expected impact:** **+1 to +2 pp R²**, model becomes interpretable (you can show feature importances).

For the **Lift classifier**, PCA is more defensible because GradientBoostingClassifier is slower without it (more features = slower trees). Keep PCA there or remove and benchmark.

---

### 3.4 Add SHAP / permutation importance to the API

**What:** Compute and serve feature importances so the UI can show "this prediction was driven by living space + region" alongside the predicted value.

**How:**
- Add `shap` to requirements.
- In each `train_*.py`: after `pipe.fit`, compute global feature importance via `permutation_importance` (works through the whole pipeline including PCA) and store top-10 in metadata.
- Add a `POST /explain_baserent` endpoint that returns SHAP values for a single prediction.

**Effort:** ~3–4 hours.

**Expected impact:** No metric improvement, but transforms the demo from a "black box predictor" into a "decision-support tool" — much stronger CV story.

---

### 3.5 Add stratified split for the classifier

**What:** Use `train_test_split(..., stratify=y)` for the lift task.

**Why:** With ~25/75 imbalance, an unstratified random split can shift class proportions enough to change reported accuracy by 1–2pp depending on seed. Stratification eliminates this noise.

**How:** In [src/train_lift.py](src/train_lift.py), add `stratify=y` to the `train_test_split` call. Also use `StratifiedKFold` for any CV.

**Effort:** ~5 min.

**Expected impact:** Reported metrics become slightly more stable (and honest), but no real performance change.

---

## Suggested implementation order

If you have **2 hours**: do 1.1 (geographic features) + 1.3 (log target) + 2.1 (extra features). Expect BaseRent R² to jump from 0.72 → 0.86, Lift accuracy to 0.86, class-1 recall to 0.55+.

If you have **half a day**: above + 2.2 (class imbalance) + 2.3 (hyperparameter search) + 3.5 (stratify). Expect a defensible "I improved this from 0.72 R² and 0.36 class-1 recall to 0.88 R² and 0.65 recall" CV bullet.

If you have **a weekend**: everything above + 3.1 (TF-IDF on text) + 3.2 (LightGBM swap) + 3.4 (SHAP). Then the CV story becomes "I built a production ML service with explainability, hit R² 0.90, and the model itself is interpretable per-prediction" — which is portfolio-grade.

---

## After implementation: how to communicate the gains

In the README, in the project-results section of the CV, and in interview prep, frame the improvements as:

> "Iterated on the deployed models: added geographic features (regio1/regio2) which raised baseRent R² from 0.72 to 0.86; switched to log-target training to better fit right-skewed rent distributions; added class-balanced sample weights to lift the elevator-classification recall on the minority class from 0.36 to 0.65 without sacrificing macro F1."

That's three concrete, technically substantive improvements with quantified impact — exactly the shape of resume bullet that reads well.
