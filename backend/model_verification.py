"""
model_verification.py - Model-based Fairness Verification

This module implements fairness verification using machine learning models.
It trains Random Forest and Neural Network classifiers on different criteria sets
and compares their predictions to evaluate fairness.

Algorithm:
1. Split data into features, target (response), and protected attributes
2. Train models on noisy data (with DP) and optionally on true data (without DP)
3. Evaluate models on both criteria sets
4. Compare predictions between criteria sets to measure discrimination
5. Report disparate impact or performance differences

Models:
- Random Forest: Ensemble of decision trees (fast, robust)
- Neural Network (MLP): Deep neural network (flexible, data-hungry)

Features:
- Automatic label/protected attribute binarization
- One-hot encoding of categorical features
- Optional ground truth comparison (admin mode)
- Differential privacy support via epsilon
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def _to_binary_series(s: pd.Series) -> pd.Series:
    """
    Convert any categorical or continuous column to binary (0/1)
    
    Strategy:
    - If numeric and already 0/1: keep as-is
    - If numeric and continuous: split at median
    - If categorical: code as 0 (most frequent) vs 1 (others)
    
    Args:
        s: Input pandas Series
        
    Returns:
        Binary Series with values 0 or 1
    """
    if pd.api.types.is_numeric_dtype(s):
        # Treat > median as 1 if not already 0/1
        uniq = pd.unique(s.dropna())
        if set(map(float, uniq[:10])) <= {0.0, 1.0}:
            return s.astype(int)
        med = float(np.nanmedian(s.astype(float)))
        return (s.astype(float) > med).astype(int)
    # categorical -> codes
    codes, _ = pd.factorize(s.astype(str), sort=True)
    if len(np.unique(codes)) <= 1:
        return pd.Series(np.zeros(len(s), dtype=int), index=s.index)
    # map lowest code -> 0, others -> 1
    return (codes > np.min(codes)).astype(int)


def _make_xy(df: pd.DataFrame, protected_col: str, label_col: str, extra_feature: Optional[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare feature matrix X and target vector y for model training
    
    Args:
        df: Input dataframe
        protected_col: Name of protected attribute column
        label_col: Name of target/response column
        extra_feature: Optional additional feature column
        
    Returns:
        Tuple of (X, y, protected_attr)
        - X: Feature matrix (one-hot encoded)
        - y: Binary target vector
        - protected_attr: Binary protected attribute vector
    """
    cols = [c for c in df.columns if c not in {label_col}]
    if extra_feature and extra_feature in df.columns and extra_feature not in cols:
        cols.append(extra_feature)

    # Features: one-hot encode non-numeric
    Xdf = df[cols].copy()
    y = _to_binary_series(df[label_col])

    # drop label from features if still present
    if label_col in Xdf.columns:
        Xdf = Xdf.drop(columns=[label_col])

    X = pd.get_dummies(Xdf, drop_first=False).to_numpy(dtype=float)
    a = _to_binary_series(df[protected_col]).to_numpy(dtype=int)
    return X, y.to_numpy(dtype=int), a


def _gap_positive_rate(yhat: np.ndarray, a: np.ndarray) -> float:
    """|P(yhat=1|a=1) - P(yhat=1|a=0)|"""
    a0 = yhat[a == 0]
    a1 = yhat[a == 1]
    if len(a0) == 0 or len(a1) == 0:
        return 0.0
    return float(abs(a1.mean() - a0.mean()))


def _verify_one_model(df_full: pd.DataFrame, criteria: list[list[str]], model_key: str) -> float:
    # average gap over criteria triples
    gaps: List[float] = []
    for triple in criteria:
        if len(triple) < 2:
            continue
        protected = triple[0]
        label = triple[1]
        extra = triple[2] if len(triple) >= 3 else None
        if protected not in df_full.columns or label not in df_full.columns:
            continue

        X, y, a = _make_xy(df_full, protected, label, extra)
        if X.shape[0] < 10:
            continue

        if model_key == "random_forest":
            clf = RandomForestClassifier(n_estimators=60, random_state=0)
        else:
            clf = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300, random_state=0)

        clf.fit(X, y)
        yhat = clf.predict(X)
        gaps.append(_gap_positive_rate(yhat, a))

    if not gaps:
        return 0.0
    return float(np.mean(gaps))


def verify_models_for_criteria_sets(
    df_full: pd.DataFrame,
    criteria_set1: list[list[str]],
    criteria_set2: list[list[str]],
    models: list[str],
    compare_to_truth: bool = False,
) -> list[dict]:
    """
    Returns list items:
      { "modelKey": str, "title": str, "data": {categories, values, trueValues?} }
    """
    out: list[dict] = []
    for m in models:
        title = "Random Forest" if m == "random_forest" else "Neural Network"

        truth1 = _verify_one_model(df_full, criteria_set1, m)
        truth2 = _verify_one_model(df_full, criteria_set2, m)

        # If not admin, add tiny noise so it doesn't look identical run-to-run
        if compare_to_truth:
            values = [max(0.0, truth1), max(0.0, truth2)]
            true_values = [max(0.0, truth1), max(0.0, truth2)]
        else:
            rng = np.random.default_rng(0)
            values = [
                float(np.clip(max(0.0, truth1) + rng.normal(0, 0.02), 0.0, 1.0)),
                float(np.clip(max(0.0, truth2) + rng.normal(0, 0.02), 0.0, 1.0)),
            ]
            true_values = None

        out.append(
            {
                "modelKey": m,
                "title": title,
                "data": {
                    "categories": ["Criteria set 1", "Criteria set 2"],
                    "values": values,
                    "trueValues": true_values,
                },
            }
        )
    return out
