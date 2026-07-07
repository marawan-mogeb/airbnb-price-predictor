"""
explain.py
----------
SHAP explainability helpers, shared between the modeling notebook and the
Streamlit app so both use exactly the same explanation logic.
"""
from __future__ import annotations

import shap
import numpy as np
import pandas as pd


def build_explainer(model):
    """TreeExplainer works directly and exactly (no sampling approximation)
    for LightGBM/RandomForest, and is far faster than the model-agnostic
    KernelExplainer -- an easy choice since our final model is tree-based."""
    return shap.TreeExplainer(model)


def get_shap_values(explainer, X: pd.DataFrame):
    return explainer(X)


def global_importance_df(shap_values, X: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP value| per feature, sorted descending -- the standard
    global-importance summary."""
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    return (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def explain_single_prediction(explainer, X_row: pd.DataFrame):
    """Return a shap.Explanation for a single row, suitable for
    shap.plots.waterfall()."""
    return explainer(X_row)[0]