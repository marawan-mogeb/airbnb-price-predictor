"""
data_prep.py
------------
Loading and cleaning logic for the Inside Airbnb listings.csv file.

Design principle: every missing-value / cleaning decision below has a
one-line rationale next to it, because "why did you drop/impute this
column" is exactly the kind of question that comes up in interviews.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

# Columns that describe outcomes which only exist *after* a listing has
# been live and booked (reviews, acceptance history, etc.). Using these to
# predict price would leak information a brand-new listing could never have
# -- so they are dropped immediately, before any other processing, rather
# than filtered out later where it's easy to forget.
POST_BOOKING_LEAKAGE_COLS = [
    "number_of_reviews",
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
    "reviews_per_month",
    "number_of_reviews_ltm",
    "number_of_reviews_l30d",
    "first_review",
    "last_review",
]


def load_raw(path: str) -> pd.DataFrame:
    """Load listings.csv. low_memory=False avoids dtype-guessing warnings
    on Inside Airbnb's wide, mixed-type files."""
    return pd.read_csv(path, low_memory=False)


def clean_price(series: pd.Series) -> pd.Series:
    """Inside Airbnb stores price as a string like '$1,200.00'. Strip the
    currency symbol and thousands separator, then coerce to float.
    Unparseable values become NaN (handled by the caller's drop/impute
    decision for the target column)."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[\$,]", "", regex=True)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_percentage(series: pd.Series) -> pd.Series:
    """host_response_rate / host_acceptance_rate are stored as '95%' strings."""
    return pd.to_numeric(series.astype(str).str.rstrip("%"), errors="coerce")


def remove_price_outliers(df: pd.DataFrame, price_col: str = "price",
                           low_q: float = 0.005, high_q: float = 0.995,
                           hard_floor: float = 10.0) -> pd.DataFrame:
    """Trim extreme price outliers.

    Rationale: Inside Airbnb data contains a small number of listings priced
    at $0, $1, or $99,999 -- almost certainly placeholder/test listings or
    data entry errors, not real market prices. Rather than picking an
    arbitrary cutoff, we trim the bottom/top 0.5% by quantile (data-driven)
    and additionally enforce a hard floor of $10 (nothing rents for less on
    a real platform). We do NOT cap outliers by clipping their value, since
    that would distort the price distribution the model learns from --
    we remove the rows entirely.
    """
    lo, hi = df[price_col].quantile([low_q, high_q])
    lo = max(lo, hard_floor)
    mask = (df[price_col] >= lo) & (df[price_col] <= hi)
    return df.loc[mask].copy()


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Column-by-column missing-value strategy. Each block states *why* that
    strategy was chosen for that specific column rather than a blanket
    dropna() or fillna(0).
    """
    df = df.copy()

    # bedrooms: missing mostly for studio/shared-room listings where the
    # concept of "bedrooms" is genuinely 0/undefined. Median imputation by
    # room_type preserves the fact that a studio and a 3BR have different
    # typical values, rather than using one global median.
    if "bedrooms" in df:
        df["bedrooms"] = df.groupby("room_type")["bedrooms"].transform(
            lambda s: s.fillna(s.median())
        )
        df["bedrooms"] = df["bedrooms"].fillna(df["bedrooms"].median())

    # beds: same logic as bedrooms -- impute within room_type, not globally.
    if "beds" in df:
        df["beds"] = df.groupby("room_type")["beds"].transform(
            lambda s: s.fillna(s.median())
        )
        df["beds"] = df["beds"].fillna(df["beds"].median())

    # bathrooms_text -> numeric bathrooms: parse "1.5 baths" / "Half-bath".
    # Missing values imputed with the room_type median since bathroom count
    # correlates strongly with unit type (private room often shares a bath).
    if "bathrooms_text" in df:
        def parse_baths(x):
            if pd.isna(x):
                return np.nan
            x = str(x).lower()
            if "half" in x:
                return 0.5
            m = re.search(r"[\d.]+", x)
            return float(m.group()) if m else np.nan

        df["bathrooms"] = df["bathrooms_text"].apply(parse_baths)
        df["bathrooms"] = df.groupby("room_type")["bathrooms"].transform(
            lambda s: s.fillna(s.median())
        )
        df["bathrooms"] = df["bathrooms"].fillna(df["bathrooms"].median())

    # host_response_time / host_response_rate: missing typically means the
    # host has never responded to an inquiry (informative absence, not
    # random). We keep an explicit "Unknown" category instead of imputing a
    # fake response time, since "no response history" is itself a signal a
    # model can use, and inventing a value would hide that.
    if "host_response_time" in df:
        df["host_response_time"] = df["host_response_time"].fillna("Unknown")
    if "host_response_rate" in df:
        df["host_response_rate"] = df["host_response_rate"].fillna(-1)  # sentinel, paired with Unknown flag above

    # host_is_superhost: small number of nulls, treat as False -- absence of
    # a clear "t" flag means the host does not currently hold superhost
    # status, which is the conservative/accurate reading.
    if "host_is_superhost" in df:
        df["host_is_superhost"] = df["host_is_superhost"].fillna("f").map({"t": 1, "f": 0}).fillna(0)

    # description: missing text just becomes an empty string so downstream
    # text-feature functions (length, keyword flags) return 0/False rather
    # than crashing on NaN. Absence of a description is itself informative
    # (very sparse listings tend to be cheaper/newer hosts).
    if "description" in df:
        df["description"] = df["description"].fillna("")

    # amenities: missing means no amenities were listed; treat as an empty
    # list string so the amenity-count feature correctly yields 0 rather
    # than NaN.
    if "amenities" in df:
        df["amenities"] = df["amenities"].fillna("[]")

    # neighbourhood_group_cleansed (borough): should not be missing for NYC
    # data, but if it is, drop those rows -- geography is central to this
    # model and there's no principled way to impute a borough.
    if "neighbourhood_group_cleansed" in df:
        df = df.dropna(subset=["neighbourhood_group_cleansed"])

    return df


def clean_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline: drop leakage cols, clean price, drop rows
    with missing/invalid target, remove price outliers, then handle
    remaining missing values."""
    df = df.copy()

    # Drop leakage columns FIRST so they can never accidentally be used
    # even in later exploratory steps.
    df = df.drop(columns=[c for c in POST_BOOKING_LEAKAGE_COLS if c in df.columns])

    df["price"] = clean_price(df["price"])
    for col in ["host_response_rate", "host_acceptance_rate"]:
        if col in df.columns:
            df[col] = clean_percentage(df[col])

    # Price is the target: a row with no price is unusable, and there is no
    # sensible imputation for a value we are trying to predict, so these
    # rows are dropped rather than filled.
    df = df.dropna(subset=["price"])
    df = remove_price_outliers(df)

    df = handle_missing_values(df)
    return df