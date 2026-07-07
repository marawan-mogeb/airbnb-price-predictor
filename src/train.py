"""
train.py
--------
Train/validate/test split, model training (Linear Regression, Random
Forest, LightGBM, XGBoost), evaluation, hyperparameter tuning, and
artifact saving for the Streamlit app.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OrdinalEncoder
import lightgbm as lgb
import xgboost as xgb

from src import data_prep, features

ARTIFACT_DIR = Path(__file__).parent.parent / "app" / "model_artifacts"


def prepare_dataset(raw_csv_path: str):
    """Full pipeline from raw CSV to a model-ready DataFrame + target."""
    raw = data_prep.load_raw(raw_csv_path)
    clean = data_prep.clean_listings(raw)
    engineered = features.engineer_features(clean)
    return engineered


def split_data(df: pd.DataFrame, target_col: str = "price", random_state: int = 42):
    """70/15/15 train/val/test split.

    We use a plain random split rather than a time-based one: this snapshot
    of Inside Airbnb data is a single point in time (no repeated
    observations of the same listing over time in this file), so there is
    no temporal leakage risk to guard against here. We do NOT split by
    neighbourhood/host, because the task is to predict price for listings
    within neighbourhoods the model has seen -- generalizing to entirely
    unseen neighbourhoods is a different, harder problem outside this
    project's scope (see README limitations).
    """
    train_val, test = train_test_split(df, test_size=0.15, random_state=random_state)
    train, val = train_test_split(train_val, test_size=0.15 / 0.85, random_state=random_state)
    return train, val, test


def evaluate(y_true, y_pred) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_linear_baseline(X_train, y_train, category_maps):
    """Linear Regression baseline. Categoricals must be numeric for
    sklearn's LinearRegression, so we ordinal-encode them here -- this is a
    reasonable simplification for a baseline (a linear model can't exploit
    true one-hot structure well anyway without heavy regularization), while
    tree models later use pandas 'category' dtype natively and don't need
    this encoding.
    Ridge (light L2) is used instead of vanilla OLS to avoid unstable
    coefficients from correlated features (e.g. bedrooms/beds/accommodates)."""
    X = X_train.copy()
    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cat_cols = list(category_maps.keys())
    X[cat_cols] = encoder.fit_transform(X[cat_cols])
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X, y_train)
    return model, encoder


def build_random_forest(X_train, y_train, cat_cols, params=None):
    """Random Forest: strong nonlinear baseline, robust to outliers/scale,
    minimal tuning required to get a decent result -- useful as a sanity
    check against the more heavily-tuned LightGBM model."""
    X = X_train.copy()
    X[cat_cols] = X[cat_cols].apply(lambda s: s.cat.codes)
    default_params = dict(n_estimators=300, max_depth=14, min_samples_leaf=3,
                           n_jobs=-1, random_state=42)
    model = RandomForestRegressor(**(params or default_params))
    model.fit(X, y_train)
    return model


def build_xgboost(X_train, y_train, cat_cols, params=None):
    """XGBoost: a strong gradient-boosting comparison model for tabular
    regression, using ordinal codes for categorical features so it can work
    with the same feature matrix used for the tree-based baselines."""
    X = X_train.copy()
    X[cat_cols] = X[cat_cols].apply(lambda s: s.cat.codes)
    default_params = dict(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )
    model = xgb.XGBRegressor(**(params or default_params))
    model.fit(X, y_train)
    return model


def build_lightgbm(X_train, y_train, X_val, y_val, cat_cols, params=None):
    """LightGBM: chosen as the primary candidate model over XGBoost because
    it natively supports pandas 'category' dtype (no manual ordinal
    encoding needed, so high-cardinality neighbourhood_cleansed is handled
    correctly), trains faster on this dataset size, and is a common
    industry standard for tabular price-prediction problems."""
    default_params = dict(
        n_estimators=1000, learning_rate=0.03, num_leaves=31,
        max_depth=-1, min_child_samples=20, subsample=0.8,
        colsample_bytree=0.8, random_state=42, n_jobs=-1,
    )
    model = lgb.LGBMRegressor(**(params or default_params))
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def tune_lightgbm(X_train, y_train, cat_cols, n_trials: int = 25):
    """Optuna hyperparameter search for LightGBM, the best-performing model
    family. 5-fold CV RMSE is the optimization objective -- CV rather than
    a single val split gives a more stable estimate to optimize against,
    which matters when the search itself could otherwise overfit to one
    particular validation split."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 300, 1500),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 127),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 60),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            random_state=42, n_jobs=-1, verbosity=-1,
        )
        model = lgb.LGBMRegressor(**params)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            model, X_train, y_train, cv=kf,
            scoring="neg_root_mean_squared_error", n_jobs=1,
        )
        return -scores.mean()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def save_artifacts(model, category_maps, feature_cols, cat_cols, metrics_table):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACT_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(ARTIFACT_DIR / "category_maps.json", "w") as f:
        json.dump(category_maps, f)
    with open(ARTIFACT_DIR / "feature_cols.json", "w") as f:
        json.dump({"feature_cols": feature_cols, "categorical_cols": cat_cols}, f)
    metrics_table.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)