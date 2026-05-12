from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "german_realestate_data.csv"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
STATIC_DIR = PROJECT_ROOT / "api" / "static"

RANDOM_STATE = 42
TEST_SIZE = 0.2
KNN_N_NEIGHBORS = 7  # notebook value; production uses SimpleImputer(median) for speed and small artifact size
Z_THRESHOLD = 5
MAX_NAN_PER_ROW = 5
HOLDOUT_N = 100

# v2: regio1 (state) and regio2 (city) restored — they are the strongest predictors of German rent.
# regio3 (district) and geo_plz (zip) stay dropped due to high cardinality.
COLUMNS_TO_DROP = [
    "street", "telekomHybridUploadSpeed", "houseNumber", "thermalChar",
    "description", "lastRefurbish", "electricityBasePrice", "electricityKwhPrice",
    "scoutId", "facilities", "newlyConst", "date", "streetPlain", "geo_plz",
    "regio3", "telekomTvOffer", "geo_bln",
    "energyEfficiencyClass", "yearConstructedRange",
]

# Lift classification — v2 features
# Added: numberOfFloors, interiorQual, regio1, regio2
# Removed: livingSpaceRange (multicollinear with livingSpace)
LIFT_FEATURES = [
    "livingSpace", "baseRent", "totalRent", "floor", "yearConstructed",
    "noParkSpaces", "numberOfFloors",
    "typeOfFlat", "condition", "interiorQual", "regio1", "regio2",
    "cellar", "garden",
]
LIFT_TARGET = "lift"
LIFT_PCA_N = 15  # bumped from 9 since post-OHE feature count grew significantly
LIFT_NUMERIC = [
    "livingSpace", "baseRent", "totalRent", "floor", "yearConstructed",
    "noParkSpaces", "numberOfFloors",
]
LIFT_CATEGORICAL = ["typeOfFlat", "condition", "interiorQual", "regio1"]
LIFT_HIGHCARD_CATEGORICAL = ["regio2"]  # 407 cities → TargetEncoder
LIFT_BOOLEAN = ["cellar", "garden"]

# BaseRent regression — v2 features
# Added: numberOfFloors, interiorQual, regio1, regio2
BASERENT_FEATURES = [
    "livingSpace", "floor", "yearConstructed", "lift", "serviceCharge",
    "pricetrend", "picturecount", "facilities_word_count", "noRooms",
    "numberOfFloors",
    "interiorQual", "regio1", "regio2",
    "garden",
]
BASERENT_TARGET = "baseRent"
BASERENT_PCA_N = 12  # bumped from 6 since post-OHE feature count grew significantly
BASERENT_NUMERIC = [
    "livingSpace", "floor", "yearConstructed", "serviceCharge", "pricetrend",
    "picturecount", "facilities_word_count", "noRooms", "numberOfFloors",
]
BASERENT_CATEGORICAL = ["interiorQual", "regio1"]
BASERENT_HIGHCARD_CATEGORICAL = ["regio2"]
BASERENT_BOOLEAN = ["lift", "garden"]

GB_CLASSIFIER_PARAMS = dict(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
)

XGB_REGRESSOR_PARAMS = dict(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
)
