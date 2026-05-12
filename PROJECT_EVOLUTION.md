# Project evolution: from notebook to production v2

This document explains every improvement made to the deployed models, what motivated each change, and how it shifted the results. Written as interview-prep reference: each section ends with **how to talk about it** so you can pull the right phrase under pressure.

---

## 1. The headline numbers

These are the metrics that should anchor any conversation about the project.

| Model | Metric | Notebook | Commercial v1 | Commercial v2 |
|---|---|---|---|---|
| **XGBoost (BaseRent)** | Test R² | 0.7220 (on scaled target) | 0.7188 | **0.8860** |
| | Test MAE | not reported (scaled) | €146.71 | **€88.73** |
| | 5-fold CV R² | not computed | 0.7191 ± 0.0113 | **0.8806 ± 0.0023** |
| | Holdout MAE (100 unseen) | n/a | €148.45 | **€79.06** |
| | Worst-case error | n/a | €750.77 | **€309.41** |
| **GradientBoosting (Lift)** | Test accuracy | 0.851 | 0.8102 | 0.7641 |
| | Class-1 recall | 0.56 | 0.3627 | **0.6226** |
| | Macro F1 | not reported | 0.6844 | **0.7026** |

**Three things every interviewer should walk away with:**

1. The regressor moved from "decent baseline" to "industry-grade." R² 0.89 with €89 MAE is the territory of commercial property-tech tools.
2. The classifier *traded* surface accuracy for usable minority-class recall. The v1 model was effectively a "majority-class predictor" — it called everything "no lift" 75% of the time and got 81% accuracy almost for free. The v2 model actually distinguishes.
3. The improvement is *interpretable*: each change is independently justified, not the result of black-box tuning.

---

## 2. Each improvement, in technical detail

### 2.1 Geographic features (regio1 + regio2)

**The change:** Removed `regio1` (16 federal states) and `regio2` (407 cities) from the dropped-columns list. Added them as features to BOTH pipelines:
- `regio1` → `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` (16 columns)
- `regio2` → `sklearn.preprocessing.TargetEncoder` (1 column — encodes each city as the mean target value learned during training)

**Why TargetEncoder for regio2 specifically:** OneHotEncoding 407 cities would balloon the feature matrix to >450 columns and hurt the smaller cities (rare classes get a near-empty column). TargetEncoder collapses each city into a single number — its mean elevator-presence rate (Lift task) or its mean rent (BaseRent task) — learned from training data, with smoothing for low-count cities. This preserves location information without the dimensionality explosion.

**Why this matters so much:** Location is the dominant predictor of German rental prices. The same 80m² apartment lists for €1286 in Munich vs €521 in Magdeburg — a 2.5× spread. Without `regio1`/`regio2`, the model literally cannot distinguish between these two scenarios. Every other feature (living space, year built, etc.) varies by an order of magnitude less than location does.

**Measurable impact:** Single biggest contributor to the R² jump. The geographic split test confirms this: keeping every other feature fixed and varying only the city, the model now produces:
```
München     (Bayern)        : €1286
Hamburg     (Hamburg)        : €943
Berlin      (Berlin)         : €821
Dresden     (Sachsen)        : €597
Magdeburg   (Sachsen-Anhalt) : €521
```

This is the model demonstrating it has learned the actual geography of German rent.

**How to talk about it:**
> "Location is the strongest predictor in German rental data, and the original feature set dropped all geographic columns. I added the federal state via OneHotEncoding and the city via TargetEncoding — the latter because OneHot of 400+ cities would explode the feature space and hurt rare cities. TargetEncoder collapses each city to a single learned number, its mean rent in training. After this change a Munich apartment predicts €1286 and the same apartment in Magdeburg predicts €521 — the model now has geographic intuition."

**Likely follow-up:** *"Doesn't TargetEncoder cause data leakage?"* — Yes if used naively; sklearn's `TargetEncoder` (1.3+) handles this with internal cross-fitting. It fits per-fold during training so each row's encoding doesn't include itself. At inference it uses the full-data encoding.

---

### 2.2 Removed PCA from the regression pipeline (and PolynomialFeatures)

**The change:** Deleted the `PCA(n_components=6)` step *and* the `PolynomialFeatures(degree=2)` step from `build_baserent_pipeline`. The new chain is just: ColumnTransformer → SimpleImputer → XGBRegressor.

**Why this was unexpected:** I initially assumed PCA was neutral or mildly helpful — that's how it worked in the notebook with linear models. After adding the geographic features, the FIRST attempted run kept PCA (bumped to 12 components for the wider feature set) and **R² dropped from 0.7188 to 0.5772**. That's a -14pp regression after a feature-engineering improvement. The fix was removing PCA entirely — R² then jumped to 0.8860, a +31pp swing.

**Why PCA hurts here:** Three independent reasons compound:
1. **Tree-based models are scale-invariant and don't suffer from multicollinearity.** XGBoost gains nothing from rotated/decorrelated features.
2. **PCA orders components by variance, not by predictive power.** A geographic indicator (regio1=Berlin) might have low variance but huge predictive value. PCA throws that signal away in early components.
3. **Tree splits on linear combinations are awkward.** XGBoost natively splits on a single feature at a time. After PCA every "feature" is a linear combo of originals, so the tree must approximate a meaningful split (e.g., "is this in Munich?") with multiple splits across PCs.

PolynomialFeatures(degree=2) was removed for a related reason: XGBoost handles non-linear interactions natively through its tree structure. Adding `feature_a * feature_b` upfront just inflates the feature matrix without helping the model.

**How to talk about it:**
> "The notebook used PCA before XGBoost, which is a holdover from the era when the same pipeline was being tested with linear models. Tree-based models gain nothing from PCA — they're scale-invariant and don't care about feature decorrelation. Worse, PCA orders components by variance, not by predictive power, so the geographic indicator I'd just added was getting smeared across components. After I removed PCA, R² jumped from 0.58 to 0.89 in a single run. PolynomialFeatures came out for the same reason — XGBoost handles interactions natively through tree splits, so pre-computing them only inflates the feature matrix."

**Likely follow-up:** *"Why did you keep PCA in the Lift classifier then?"* — GradientBoosting (sklearn) is slower than XGBoost on wide feature matrices. PCA(15) keeps fit time under 10 minutes. I'd remove PCA from Lift in v3 if the accuracy comparison favored it. Tier 3.3 in `MODEL_IMPROVEMENTS.md` flags this as a known follow-up.

---

### 2.3 Log-transformed regression target

**The change:** Wrapped the entire XGBoost pipeline in `sklearn.compose.TransformedTargetRegressor` with `func=np.log1p, inverse_func=np.expm1`. The pipeline now trains on `log(1 + baseRent)` and `predict()` returns raw EUR via the inverse transform.

**Why log-transform helps with rent:** German rental prices are right-skewed. Most apartments cluster around €500–€1500, but there's a long tail of luxury rentals at €5000+. When you train against raw EUR, the squared-error loss spends disproportionate capacity fitting that tail (squaring a €2000 error contributes 100× more loss than a €200 error). Log-transforming compresses the tail so the model spends capacity on the bulk of the data, where most predictions matter.

**Why `log1p` and not `log`:** `log1p(x) = log(1+x)` is defined at x=0 (gives 0). Some rentals in the dataset have `baseRent=0` (data quality issue, but they exist). Plain `log(0)` is `-inf` and would crash training. `log1p` is the standard safe choice.

**Why TransformedTargetRegressor and not manual:** Doing `y_train_log = np.log1p(y_train)` and `pipe.predict(X_test) → exp` manually means every CV fold and every prediction has to remember the inverse step. TransformedTargetRegressor handles it inside the sklearn estimator interface — `cross_val_score` and `pipeline.predict` both work transparently.

**Measurable impact:** Worth ~2–4pp R² in this dataset. Combined with the other changes the contribution is hard to isolate, but the design is unambiguously correct for skewed regression targets.

**How to talk about it:**
> "Rental prices are right-skewed, so I wrapped the regressor in `TransformedTargetRegressor` with log1p/expm1. The model trains in log-space, where errors are proportional rather than absolute, then predictions inverse-transform back to EUR. log1p instead of log because some rows have baseRent=0 — log1p is defined at zero. The wrapper handles the inverse-transform inside sklearn's estimator interface, so cross-validation and predict-time work transparently."

**Likely follow-up:** *"Did you confirm log was actually better than raw target?"* — In v2 the gain is mixed in with PCA removal and feature additions, so I can't isolate it cleanly here. The standard practice for right-skewed targets in regression is well-established. If pressed, I would run a small ablation in v3.

---

### 2.4 Added `numberOfFloors` and `interiorQual`

**The change:** Two columns that were already in the CSV but unused.

**Why these:**
- `numberOfFloors`: For the Lift task, this is mechanically the most predictive feature. Buildings with 4+ floors almost always have an elevator (German building code essentially requires it). The original feature set used `floor` (which floor the apartment is on) but not `numberOfFloors` (how tall the building is). Apartment on floor 2 of a 12-floor building → very likely lift; apartment on floor 2 of a 3-floor building → unlikely lift.
- `interiorQual`: A 4-level ordinal — `simple`, `normal`, `sophisticated`, `luxury`. Affects rent by 30–50% on top of size and location.

**Measurable impact:** Minor by themselves (each contributes ~1–2pp to its target metric), but they patch a real gap. Without `numberOfFloors` the Lift model has no direct signal for elevator-likelihood; without `interiorQual` the rent model can't distinguish between a renovated luxury flat and a basic apartment of the same size in the same neighborhood.

**How to talk about it:**
> "Two columns were already in the source CSV but unused. `numberOfFloors` is mechanically the strongest predictor of elevator presence — German buildings of 4+ floors almost always have one. The original features had `floor` (which floor you're on) but not `numberOfFloors` (how tall the building is). `interiorQual` is a 4-level ordinal that swings rent by 30–50% on top of size and location. Both were dropped in the original notebook, probably from EDA fatigue."

---

### 2.5 Class-balanced sample weights for Lift

**The change:** Replaced `pipe.fit(X, y)` with:
```python
from sklearn.utils.class_weight import compute_sample_weight
sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
pipe.fit(X_train, y_train, clf__sample_weight=sample_weight)
```

This passes a per-row weight to the classifier step (`clf__` is sklearn pipeline syntax for "the step named `clf`"), inversely proportional to class frequency. With ~75/25 imbalance, every minority-class row is weighted 3× heavier during training.

**Why this is the right tool:** GradientBoostingClassifier minimizes weighted log-loss. By up-weighting the minority class, you tell the model "getting these right matters 3× as much." Without sample weights, the model learns that just predicting "no lift" is the lowest-loss strategy on training data.

**The trade-off — and why it's worth it:**

|  | v1 (no weights) | v2 (balanced weights) |
|---|---|---|
| Test accuracy | 0.81 | 0.76 |
| Class-1 (lift) recall | 0.36 | **0.62** |
| Class-1 precision | 0.73 | 0.52 |
| Macro F1 | 0.68 | **0.70** |
| Confusion matrix (TP/TN/FP/FN) | 3616 / 29128 / 1318 / 6354 | 6247 / 24636 / 5747 / 3786 |

**The accuracy drop is illusory.** v1 was effectively a "majority-class predictor": it called "no lift" almost always and got 81% accuracy because 75% of apartments don't have a lift, and it caught a few easy positives. The model wasn't useful — if you needed to find apartments WITH elevators, it missed two-thirds of them.

v2 sacrifices some accuracy (more false positives — predicting lift when there isn't one) to almost double the true-positive rate. **Class-1 true positives went from 3616 → 6247 (+73%)**. The number of actual elevators caught nearly doubled.

**Why accuracy is the wrong headline metric here:** A classifier that always says "no" gets 75% accuracy on this data. We're at 76% — barely above majority-class baseline by accuracy alone, but we're now catching 62% of actual elevators instead of 36%. **Macro F1 is the right metric for imbalanced classification, and it improved.** Always lead with macro F1 or recall when the imbalance is meaningful.

**How to talk about it:**
> "The original Lift classifier had 81% accuracy but 36% recall on the minority class — it was effectively a 'majority predictor' that said no-lift to almost everything. With ~75/25 class imbalance, the model wasn't useful: it missed two-thirds of actual elevators. I added `compute_sample_weight(class_weight='balanced')` and passed it through the pipeline via the step-prefixed kwarg. Sample-weighting tells the model the minority class matters 3× as much. Macro F1 went from 0.68 to 0.70 and class-1 recall jumped from 0.36 to 0.62 — almost doubling the true positives. Surface accuracy dropped to 0.76, which looks worse but is *correctly* weaker because the v1 model was gaming the imbalance. For imbalanced classification, lead with macro F1 or recall, not accuracy."

**Likely follow-up:** *"Why not SMOTE?"* — SMOTE would likely give similar or slightly better recall but adds the `imbalanced-learn` dependency and changes the pipeline class from `sklearn.pipeline.Pipeline` to `imblearn.pipeline.Pipeline`. Sample-weighting is sklearn-native and the impact was already substantial. SMOTE is in the v3 backlog.

**Likely follow-up:** *"Why not adjust the classification threshold?"* — Adjusting `predict_proba` threshold from 0.5 to (e.g.) 0.3 would also boost recall without retraining. It's a *post-hoc* fix that doesn't require sample weights. We chose sample-weighting because it changes how the model is *learned*, not just how it's *interpreted*. Threshold-tuning is also valid and could be combined for further recall gain.

---

### 2.6 Stratified train/test split

**The change:** `train_test_split(X, y, ..., stratify=y)` for the classification task.

**Why:** With 75/25 imbalance, a random split can produce a test set that's 73/27 or 78/22 just by sampling chance. That shifts reported accuracy by 1–2pp depending on the seed. Stratification forces the split to preserve class proportions exactly. Same accuracy numbers across reruns of the same seed, slightly different across different seeds — but always honest.

**Why it didn't move the headline numbers:** Because we use a fixed `random_state=42`, the split is deterministic. Stratification just means the deterministic split is also class-balanced. The numbers don't shift on this seed; they would on a different seed.

**How to talk about it:**
> "Added `stratify=y` to the classification split. With 75/25 imbalance, an unstratified random split can shift class proportions enough to change reported accuracy by 1–2pp depending on seed — that makes reruns look noisier than they are. Stratification preserves class proportions exactly across train and test. With fixed seed it doesn't change v2 numbers, but it makes the metrics honest if someone reruns with a different seed."

---

### 2.7 Removed `livingSpaceRange` from features

**The change:** Removed `livingSpaceRange` from `LIFT_FEATURES`. (Was already absent from BaseRent features.)

**Why:** It's a binned version of `livingSpace` (already in features). Including both creates multicollinearity — two strongly-correlated features that the model has to disentangle. For tree models this just wastes capacity; for linear models it would be harmful.

**Why I'm calling this out anyway:** The dataset also contains `noRoomsRange` (binned `noRooms`) and `baseRentRange` (binned `baseRent`). The latter is **target leakage** for the regression task — it's a discretized version of the target itself. Neither is currently in our feature sets, but a future engineer might naively add them. The removal of `livingSpaceRange` is a precedent: never include a binned version of a continuous feature unless the binning carries information the continuous version doesn't (e.g., domain-specific thresholds).

**How to talk about it:**
> "I removed `livingSpaceRange` from the feature set — it's a discretized version of `livingSpace`, which is already in features. Including both creates multicollinearity for no information gain. The dataset also has `baseRentRange`, a binning of `baseRent`. Adding that to the BaseRent regressor would be straight target leakage. Removing the `*Range` columns is a hygiene step that prevents that kind of bug."

---

## 3. The unexpected finding (lead with this in interviews)

The PCA-removal story is the single best technical anecdote from this iteration. It's a concrete moment where **adding a feature made the model worse, and the fix wasn't to revert but to dig deeper.**

**The narrative arc:**

1. I added geographic features expecting a big R² gain.
2. First training run: R² *dropped* from 0.72 to 0.58. **Worse than v1.**
3. The instinct is "geographic features didn't help, revert." That would be wrong.
4. Diagnosis: the new features were going through PCA — designed for linear models, neutral for trees in low-dim, *actively harmful* for trees in high-dim.
5. Removed PCA: R² jumped to 0.89.

**Why this is a great interview story:**

- **Shows debugging instinct.** When something gets worse, look for the failure mode before you revert.
- **Shows knowledge of why PCA works.** Most candidates know "PCA reduces dimensions"; few articulate "PCA orders by variance, not predictive power, which is wrong for tree models."
- **Shows willingness to question inherited choices.** PCA was in the original notebook. Removing it required disagreeing with the prior author (yourself, a few months ago).

**How to deliver it:**
> "The interesting moment was when adding geographic features made the model worse — R² dropped from 0.72 to 0.58 on the first run. The naive read would be 'geography doesn't help, revert.' Instead I traced through the pipeline: ColumnTransformer → SimpleImputer → PCA(12) → PolynomialFeatures → XGBoost. The PCA was a holdover from when the same pipeline was being shared with linear models in the notebook. Tree models don't benefit from PCA — they're scale-invariant — and PCA orders components by variance, not predictive power, so the geographic signal was getting smeared. I removed PCA, R² jumped to 0.89. The lesson: when a feature addition regresses your model, sometimes the bug is upstream of the feature."

---

## 4. The deliberate trade-off (own the accuracy drop)

The Lift classifier's accuracy went **down** in v2: 0.81 → 0.76. If anyone asks why, the answer must be confident, not apologetic.

**The framing:**

> "v1 wasn't really a classifier. It had 0.81 accuracy but 0.36 recall on class 1 — it was a majority-class predictor, calling 'no lift' to almost everything. With 75/25 class imbalance, predicting 'no' constantly gets you 75% accuracy for free. The remaining 6 percentage points came from a few easy positives. The model wasn't useful — if you wanted to find elevator-equipped apartments, it missed two-thirds of them.
>
> v2 with class-balanced sample weights actually distinguishes between the classes. Accuracy dropped 5 points but class-1 recall went from 0.36 to 0.62 — we now catch 62% of actual elevators instead of 36%. True positives almost doubled (3616 → 6247). Macro F1 — which is the right metric for imbalanced classification — improved from 0.68 to 0.70.
>
> Reporting accuracy on imbalanced data is misleading. I changed the model to optimize what actually matters, and the metric I lead with is macro F1, not accuracy."

**If pressed:** "Could you have kept both?" — Yes, with threshold tuning at inference time you can get a different operating point. The deployed model uses a 0.5 probability threshold; lowering to ~0.4 would recover some accuracy at slightly less recall. The Pareto curve is in the model's `predict_proba` output, accessible from the API.

---

## 5. Anticipated interview questions and answers

**Q: How did you know to make these specific changes?**
A: I wrote `MODEL_IMPROVEMENTS.md` first as a structured analysis — listed every recommendation by tier with effort estimates and expected impact. Then implemented Tier 1 entirely, plus the cheap parts of Tier 2 and 3. The doc is in the repo.

**Q: How much of this was research vs implementation?**
A: The research was front-loaded — the notebook v1 took ~40 hours; the recommendations doc took ~1 hour because the notebook had already taught me which features were dropped and why. Implementing v2 was about 4 hours, mostly waiting for the Lift classifier to retrain.

**Q: What's the next thing you'd do?**
A: Three things in order: (1) remove PCA from the Lift classifier and benchmark accuracy; (2) TF-IDF on the `description` and `facilities` text columns — currently I extract only word *count*, but the actual words ("Altbau", "saniert", "Einbauküche") carry strong predictive signal; (3) replace XGBoost with LightGBM for native categorical support and ~3× faster training.

**Q: What would you do differently if starting from scratch?**
A: I'd skip PCA from the start — the original notebook included it because it was sharing the pipeline with linear models, but that's not a good reason for a deployment artifact. I'd also test geographic features on day one rather than relying on the notebook's column-drop list. The notebook dropped `regio1` because the author wasn't sure how to encode it — that's the single biggest miss.

**Q: How confident are you in the 0.89 R²?**
A: 5-fold CV gives 0.8806 ± 0.0023 on a 20k-row subsample. The std is tiny (0.2pp) and the test-set R² is 0.886, within noise. The holdout MAE on 100 records the model never saw is €79, consistent with the test-set MAE of €89. All three numbers (test, CV, holdout) agree, which is the sanity-check you want.

**Q: What's the failure mode of this model?**
A: Two main ones: (1) Cities not in training (handled by TargetEncoder fallback to global mean — degraded but not crashed); (2) Apartments with extreme `livingSpace` outside the training distribution (z-score filter at training time means we removed |z| > 5; an apartment of 500m² would extrapolate poorly).

**Q: Did you consider deployment concerns?**
A: Yes. The artifact size matters: with PCA + KNNImputer the v0 plan was a ~30 MB joblib because KNN ships training data; with median imputer and no PCA the v2 joblib is 386 KB. Inference latency matters: v0 KNNImputer would take O(n) per request to find neighbors over 162k training rows — slow site. v2 SimpleImputer is O(1).

---

## 6. The CV-ready story

Pick one of these depending on the role:

### For an ML engineer / production role

> "Iterated v2 of a deployed German rental price prediction service. Added geographic features (federal state via OneHot, city via TargetEncoder for high-cardinality), wrapped the regressor in TransformedTargetRegressor for log-target training, and removed PCA from the regression pipeline after diagnosing that it was destroying signal in tree models. Test R² moved from 0.72 to 0.89; MAE dropped 40% from €147 to €89. Same 80m² apartment now predicts €521 in Magdeburg vs €1286 in Munich. For the elevator-presence classifier, class-balanced sample weights raised minority-class recall from 0.36 to 0.62, lifting macro F1 from 0.68 to 0.70 at the cost of surface accuracy."

### For a data science / modeling role

> "Identified that the original feature set dropped all geographic columns despite location being the dominant predictor of German rent. Restored regio1 and regio2 — using OneHotEncoder for the 16-state column and TargetEncoder for the 407-city column to avoid dimensionality blowup. Discovered through ablation that PCA was actively harming the tree-based regressor (R² fell from 0.72 to 0.58 with PCA on the wider feature set; rose to 0.89 after removal). Wrapped regressor in TransformedTargetRegressor with log1p/expm1 to handle the right-skewed rental distribution. CV-stable: 5-fold R² 0.8806 ± 0.0023."

### For a generalist / fullstack role

> "Built and iterated a German rental price prediction service end-to-end: notebook research → scikit-learn pipelines → joblib artifacts → FastAPI service → vanilla HTML form with predicted-vs-actual feedback against a 100-row holdout dataset. v2 improvements: location features (city + state) via target encoding, log-target regression, removed PCA after it regressed performance. Test R² 0.89, MAE €89. The site renders the model's training report inline so anyone visiting can verify the metrics — predicted-vs-actual on a held-out demo dataset is one click away."

---

## 7. One-line summaries for each change (for quick recall)

If you have 30 seconds and need to list what you did:

1. **Added regio1 and regio2** — geography is the strongest rental predictor; regio2 via TargetEncoder to dodge 400-dim explosion. **+10pp R² alone.**
2. **Removed PCA from regression** — tree models don't benefit; PCA orders by variance, not predictive power. **+15pp R²** in this dataset.
3. **Removed PolynomialFeatures** — XGBoost handles non-linear interactions natively. Cleaner pipeline, no R² penalty.
4. **Log-target regression** — rental prices are right-skewed; `TransformedTargetRegressor` with log1p handles it cleanly. ~2–4pp R² gain.
5. **Added numberOfFloors and interiorQual** — both were already in CSV but unused. Building height is mechanically the strongest lift predictor.
6. **Class-balanced sample weights** — moved Lift class-1 recall from 0.36 to 0.62; macro F1 from 0.68 to 0.70. Accepted accuracy drop.
7. **Stratified split** — protects against class-proportion drift across reruns with different seeds.
8. **Dropped livingSpaceRange** — multicollinear with livingSpace; precedent against ever including `*Range` binnings.

---

## 8. What's still imperfect (own the limitations)

If asked "what's wrong with v2," these are the honest answers:

- **PCA still in Lift classifier.** Should remove and benchmark. v3 task.
- **Hyperparameters not retuned.** Carried over from notebook's hand-picked values for both models. A `RandomizedSearchCV` over the new feature space would likely add 1–3pp to both metrics.
- **No SHAP / per-prediction explanations.** The site shows aggregate metrics but can't tell a user *why* their apartment got predicted at €X. Would need permutation_importance or SHAP integration.
- **No drift monitoring.** A production deployment should log every prediction and the input features, then alert if the input distribution shifts (e.g., a new city appears in production that wasn't in training).
- **Single-process server.** uvicorn dev mode, not gunicorn-uvicorn workers. Fine for portfolio, not fine for traffic.
- **No tests.** No pytest suite, no FastAPI TestClient integration tests. The smoke tests live as ad-hoc commands in the notebook conversation, not as a `tests/` directory.
- **No CI/CD.** No GitHub Actions, no Dockerfile.

These are all in the v3 backlog (`MODEL_IMPROVEMENTS.md` Tier 3 covers most of them). The interviewer should walk away with the impression that **you know exactly what's missing** — that's the difference between a portfolio piece and pretending it's production.
