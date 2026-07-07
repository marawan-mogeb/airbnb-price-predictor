"""
features.py
------------
Feature engineering: geography, text signals, amenities, and categorical
encoding. Kept separate from data_prep.py so the Streamlit app can import
just this module to transform a single user-entered listing at inference
time, without needing the raw-data cleaning logic.
"""
from __future__ import annotations

import ast
import re
import numpy as np
import pandas as pd

# NYC city center reference point (Manhattan, Midtown / Times Square area).
# Rationale: a single fixed reference point gives every listing a comparable
# "distance to the core of the city" feature, which is a simple, robust
# proxy for centrality/desirability that generalizes better than raw
# lat/long (which a tree model would otherwise have to rediscover as a
# nonlinear relationship).
CITY_CENTER = (40.7580, -73.9855)  # Times Square

KEYWORDS = ["luxury", "cozy", "downtown", "spacious", "quiet", "modern", "charming", "walk"]

KEY_AMENITIES = [
    "Wifi", "Kitchen", "Air conditioning", "Heating", "Washer", "Dryer",
    "Free parking on premises", "Elevator", "Doorman", "Gym", "Pool",
    "TV", "Dedicated workspace", "Private entrance", "Hot tub",
]


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km. Vectorized so it works on full columns."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def add_distance_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["distance_to_center_km"] = haversine_km(
        df["latitude"], df["longitude"], CITY_CENTER[0], CITY_CENTER[1]
    )
    return df


def add_text_features(df: pd.DataFrame, text_col: str = "description") -> pd.DataFrame:
    """Simple, explainable text features rather than a black-box embedding:
    description length (proxy for listing effort/completeness) and
    rule-based keyword flags. Chosen over a transformer sentiment model
    because (a) it's trivially explainable in an interview, (b) avoids a
    heavy extra dependency for a modest expected signal gain, and (c) SHAP
    on a keyword flag ("does 'luxury' appear?") is far more interpretable
    to a stakeholder than SHAP on an opaque sentiment score."""
    df = df.copy()
    text = df[text_col].fillna("").astype(str)
    df["description_length"] = text.str.len()
    df["description_word_count"] = text.str.split().apply(len)
    for kw in KEYWORDS:
        df[f"kw_{kw}"] = text.str.lower().str.contains(kw).astype(int)
    return df


def _parse_amenities(raw) -> list[str]:
    if pd.isna(raw):
        return []
    try:
        parsed = ast.literal_eval(raw) if isinstance(raw, str) else raw
        if isinstance(parsed, list):
            return parsed
    except (ValueError, SyntaxError):
        pass
    # Fallback: comma-split a loosely-formatted string.
    return [a.strip(' "[]') for a in str(raw).split(",") if a.strip(' "[]')]


def add_amenity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Amenities arrive as a stringified list, often with 50+ unique raw
    values per listing. One-hot encoding all of them would blow up
    dimensionality for little gain, so we (a) take a total amenity count as
    a general "how well-equipped is this place" signal, and (b) flag a
    curated shortlist of amenities known to matter for pricing (AC, doorman,
    gym, etc.) rather than every amenity in the dataset."""
    df = df.copy()
    parsed = df["amenities"].apply(_parse_amenities)
    df["amenity_count"] = parsed.apply(len)
    for amenity in KEY_AMENITIES:
        col = "has_" + re.sub(r"[^a-z0-9]+", "_", amenity.lower()).strip("_")
        df[col] = parsed.apply(lambda lst: int(amenity in lst))
    return df


# Columns used as model inputs. Centralized here so training and the
# Streamlit app can never drift out of sync with each other.
NUMERIC_FEATURES = [
    "accommodates", "bedrooms", "beds", "bathrooms",
    "minimum_nights", "maximum_nights",
    "distance_to_center_km",
    "description_length", "description_word_count",
    "amenity_count",
    "host_response_rate", "host_listings_count",
] + [f"kw_{kw}" for kw in KEYWORDS] + [
    "has_" + re.sub(r"[^a-z0-9]+", "_", a.lower()).strip("_") for a in KEY_AMENITIES
]

CATEGORICAL_FEATURES = [
    "neighbourhood_group_cleansed",
    "neighbourhood_cleansed",
    "room_type",
    "property_type",
    "host_response_time",
    "instant_bookable",
]

BINARY_FEATURES = ["host_is_superhost"]

TARGET = "price"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature-engineering pipeline in the correct order."""
    df = add_distance_feature(df)
    df = add_text_features(df)
    df = add_amenity_features(df)
    return df


def encode_categoricals(df: pd.DataFrame, categorical_cols: list[str],
                         category_maps: dict[str, list[str]] | None = None):
    """Encode categoricals as pandas 'category' dtype, which tree models
    (LightGBM/XGBoost/RandomForest via ordinal codes) can consume natively.
    Rationale for NOT one-hot encoding: neighbourhood_cleansed alone has
    200+ levels in NYC data -- one-hot would create a huge sparse matrix
    that hurts both linear regression's coefficient stability and tree
    training time. category_maps (fit on train) is passed in at inference
    time so the app encodes new categories consistently with training,
    mapping anything unseen to a shared 'Unknown' level instead of
    crashing or silently creating a new code."""
    df = df.copy()
    fitted_maps = {}
    for col in categorical_cols:
        df[col] = df[col].astype(str).fillna("Unknown")
        if category_maps and col in category_maps:
            categories = category_maps[col]
            df[col] = df[col].where(df[col].isin(categories), "Unknown")
            if "Unknown" not in categories:
                categories = categories + ["Unknown"]
        else:
            categories = sorted(df[col].unique().tolist())
            if "Unknown" not in categories:
                categories.append("Unknown")
        df[col] = pd.Categorical(df[col], categories=categories)
        fitted_maps[col] = categories
    return df, fitted_maps


def build_model_matrix(df: pd.DataFrame, category_maps: dict[str, list[str]] | None = None):
    """Assemble the final X (features) used by all models, plus the fitted
    category maps (only meaningful when called on the training split)."""
    df, fitted_maps = encode_categoricals(df, CATEGORICAL_FEATURES, category_maps)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0
    X = df[feature_cols].copy()
    for col in NUMERIC_FEATURES + BINARY_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0)
    return X, fitted_maps