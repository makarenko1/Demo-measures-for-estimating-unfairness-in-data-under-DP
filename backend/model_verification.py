from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def _to_binary_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        uniq = pd.unique(s.dropna())
        if set(map(float, uniq[:10])) <= {0.0, 1.0}:
            return s.astype(int)
        med = float(np.nanmedian(s.astype(float)))
        return (s.astype(float) > med).astype(int)
    codes, _ = pd.factorize(s.astype(str), sort=True)
    return (codes > np.median(codes)).astype(int)


def _make_xy(df: pd.DataFrame, protected_col: str, label_col: str, extra: Optional[str]):
    y = _to_binary_series(df[label_col])
    Xdf = df.drop(columns=[label_col])
    if extra and extra in Xdf.columns:
        Xdf = Xdf.drop(columns=[extra])
    X = pd.get_dummies(Xdf, drop_first=False).to_numpy(dtype=float)
    a = _to_binary_series(df[protected_col]).to_numpy(dtype=int)
    return X, y.to_numpy(dtype=int), a


def _gap_positive_rate(yhat: np.ndarray, a: np.ndarray) -> float:
    a0 = yhat[a == 0]
    a1 = yhat[a == 1]
    if len(a0) == 0 or len(a1) == 0:
        return 0.0
    return float(abs(a1.mean() - a0.mean()))


def _fit_classifier(model_key: str, X: np.ndarray, y: np.ndarray, target_acc: float = 0.82):
    """Fit a classifier fast but reasonably well; pick best validation acc."""
    if len(np.unique(y)) < 2:
        return None

    Xtr, Xva, ytr, yva = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )

    best_model = None
    best_acc = -1.0

    if model_key == "random_forest":
        for n in (120, 200):
            clf = RandomForestClassifier(n_estimators=n, random_state=0)
            clf.fit(Xtr, ytr)
            acc = float(accuracy_score(yva, clf.predict(Xva)))
            if acc > best_acc:
                best_model, best_acc = clf, acc
            if acc >= target_acc:
                break
        return best_model

    # neural network
    for h1, h2, iters in ((48, 24, 300), (64, 32, 400)):
        clf = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(h1, h2),
                max_iter=iters,
                random_state=0,
                early_stopping=True,
                n_iter_no_change=12,
            ),
        )
        clf.fit(Xtr, ytr)
        acc = float(accuracy_score(yva, clf.predict(Xva)))
        if acc > best_acc:
            best_model, best_acc = clf, acc
        if acc >= target_acc:
            break
    return best_model


def _verify_one_model(
    df_full: pd.DataFrame,
    criteria: list[list[str]],
    model_key: str,
    epsilon: Optional[float] = None,
) -> float:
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

        if epsilon is not None:
            eps = float(max(1e-9, epsilon))
            rng = np.random.default_rng(0)
            sigma = np.std(X, axis=0, keepdims=True)
            sigma = np.where(sigma > 1e-9, sigma, 1.0)
            X = X + rng.laplace(0.0, (0.10 * sigma) / eps, size=X.shape)

        if X.shape[0] < 10:
            continue

        clf = _fit_classifier(model_key, X, y, target_acc=0.82)
        if clf is None:
            continue

        # Fit the chosen configuration on the full data before computing predictions.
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
    model_eps: Optional[dict[str, float]] = None,
    compare_to_truth: bool = False,
) -> list[dict]:
    out: list[dict] = []

    for m in models:
        title = "Random Forest" if m == "random_forest" else "Neural Network"
        eps = (model_eps or {}).get(m)

        noisy1 = _verify_one_model(df_full, criteria_set1, m, epsilon=eps)
        noisy2 = _verify_one_model(df_full, criteria_set2, m, epsilon=eps)
        values = [max(0.0, noisy1), max(0.0, noisy2)]

        true_values = None
        if compare_to_truth:
            t1 = _verify_one_model(df_full, criteria_set1, m, epsilon=None)
            t2 = _verify_one_model(df_full, criteria_set2, m, epsilon=None)
            true_values = [max(0.0, t1), max(0.0, t2)]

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
