from __future__ import annotations

import pandas as pd

from src import config


def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(config.DATA_PATH, low_memory=False, na_values=["NA"])

    df["description_word_count"] = df["description"].apply(
        lambda x: len(str(x).split()) if pd.notnull(x) else 0
    )
    df["facilities_word_count"] = df["facilities"].apply(
        lambda x: len(str(x).split()) if pd.notnull(x) else 0
    )

    df = df.drop(columns=config.COLUMNS_TO_DROP)

    df = df[df.isna().sum(axis=1) <= config.MAX_NAN_PER_ROW]

    z_ls = (df["livingSpace"] - df["livingSpace"].mean()) / df["livingSpace"].std()
    z_br = (df["baseRent"] - df["baseRent"].mean()) / df["baseRent"].std()
    outliers = (z_ls + z_br).abs() > config.Z_THRESHOLD
    df = df[~outliers]

    cat_cols_to_fill = [
        "typeOfFlat", "condition", "interiorQual", "regio1", "regio2",
    ]
    for col in cat_cols_to_fill:
        if col in df.columns:
            df[col] = df[col].fillna("missing")

    return df.reset_index(drop=True)


def load_clean_data_with_holdout(
    n_holdout: int = config.HOLDOUT_N,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_clean_data()
    holdout = df.sample(n=n_holdout, random_state=random_state)
    trainable = df.drop(index=holdout.index).reset_index(drop=True)
    return trainable, holdout.reset_index(drop=True)
