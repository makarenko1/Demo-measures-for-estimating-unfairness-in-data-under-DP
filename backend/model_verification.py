from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# DP RandomForest (diffprivlib)
from diffprivlib.models import RandomForestClassifier as DPRandomForestClassifier

# DP-SGD NN (Opacus)
import torch
from opacus import PrivacyEngine
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _to_binary_series(s: pd.Series) -> np.ndarray:
    """Best-effort conversion to a binary 0/1 numpy array."""
    if pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors="coerce")
        uniq = pd.unique(vals.dropna())
        # already binary-like
        if len(uniq) > 0 and set(map(float, uniq[:10])) <= {0.0, 1.0}:
            return vals.fillna(0).astype(int).to_numpy()
        med = float(np.nanmedian(vals.to_numpy(dtype=float)))
        return (vals.to_numpy(dtype=float) > med).astype(int)
    # categorical -> factorize -> threshold at median
    codes, _ = pd.factorize(s.astype(str), sort=True)
    return (codes > np.median(codes)).astype(int)


def _make_xy(
    df: pd.DataFrame,
    protected_col: str,
    label_col: str,
    admissible_col: Optional[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Build X, y, s, a similar to main.py:

    - feature_cols are all columns except label_col (protected and admissible stay in X, like main.py).
    - MinMax scaling happens later.
    - If non-numeric columns exist, we fallback to one-hot so the backend still works with user uploads.
    """
    if label_col not in df.columns or protected_col not in df.columns:
        return np.zeros((0, 0)), np.zeros((0,)), np.zeros((0,)), None

    feature_cols = [c for c in df.columns if c != label_col]
    Xdf = df[feature_cols].copy()

    # s and a are derived from original columns
    s = _to_binary_series(df[protected_col])
    a = None
    if admissible_col is not None and admissible_col in df.columns:
        # keep raw values for grouping (do NOT binarize), mirroring main.py behavior
        a = df[admissible_col].to_numpy()

    # X: prefer numeric matrix
    try:
        X = Xdf.to_numpy(dtype=float)
    except Exception:
        X = pd.get_dummies(Xdf, drop_first=False).to_numpy(dtype=float)

    # y: best-effort binary 0/1
    y = _to_binary_series(df[label_col])

    return X, y.astype(int), s.astype(int), a


def _gap_positive_rate(yhat: np.ndarray, s: np.ndarray) -> float:
    s0 = yhat[s == 0]
    s1 = yhat[s == 1]
    if len(s0) == 0 or len(s1) == 0:
        return 0.0
    return float(abs(s1.mean() - s0.mean()))


def _dp_gap(y_pred: np.ndarray, s: np.ndarray, a: Optional[np.ndarray]) -> float:
    """Match main.py:
    - If a is None: abs(max-min) of positive rates by s.
    - If a not None: weighted average over admissible groups.
    """
    positive_label = 1
    pos = (y_pred == positive_label).astype(float)

    if a is None:
        rates = pd.Series(pos).groupby(pd.Series(s)).mean()
        return float(abs(rates.max() - rates.min())) if len(rates) > 0 else 0.0

    df_eval = pd.DataFrame({"pos": pos, "s": s, "a": a})
    gaps = []
    weights = []
    for _aval, grp in df_eval.groupby("a"):
        rates = grp["pos"].groupby(grp["s"]).mean()
        dp_a = float(rates.max() - rates.min()) if len(rates) > 0 else 0.0
        gaps.append(dp_a)
        weights.append(len(grp))
    return float(np.average(gaps, weights=weights)) if gaps else 0.0


def _train_dp_rf(X: np.ndarray, y: np.ndarray, epsilon: float) -> DPRandomForestClassifier:
    """DP RandomForest with EXACT hyperparameters from user's main.py."""
    clf = DPRandomForestClassifier(
        n_estimators=15,
        max_depth=15,
        shuffle=True,
        classes=[0, 1],
        epsilon=float(epsilon),
    )
    clf.fit(X, y)
    return clf


def _train_dp_nn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epsilon: Optional[float],
) -> np.ndarray:
    """DP-SGD NN with Opacus parameters exactly as main.py.
    Returns y_pred for X_test.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    train_ds = TensorDataset(X_train_t, y_train_t)
    batch_size = min(100, len(train_ds))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    input_dim = X_train.shape[1]

    class SimpleNN(nn.Module):
        def __init__(self, d_in: int, d_hidden: int = 32, num_classes: int = 2):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, d_hidden),
                nn.ReLU(),
                nn.Linear(d_hidden, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    model = SimpleNN(input_dim, d_hidden=32, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    epochs = 80
    if epsilon is not None:
        max_grad_norm = 1.0
        target_epsilon = float(epsilon)
        target_delta = 1e-5
        privacy_engine = PrivacyEngine()
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            epochs=epochs,
            max_grad_norm=max_grad_norm,
        )

    model.train()
    for _epoch in range(epochs):
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits_test = model(X_test_t.to(device))
        y_pred = torch.argmax(logits_test, dim=1).cpu().numpy()
    return y_pred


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
        admissible = triple[2] if len(triple) >= 3 else None

        if protected not in df_full.columns or label not in df_full.columns:
            continue

        X, y, s, a = _make_xy(df_full, protected, label, admissible)
        if X.size == 0 or len(y) < 10:
            continue

        # MinMax scaling (as in main.py)
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        # train/test split parameters match main.py per-model
        unique_labels, counts = np.unique(y, return_counts=True)
        stratify_arg = None if (len(unique_labels) <= 1 or counts.min() < 2) else y

        # Important: train_test_split cannot accept None arrays. When the admissible
        # attribute isn't provided, we split only (X, y, s) and keep a_* = None.
        if a is None:
            X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
                X_scaled,
                y,
                s,
                test_size=0.3 if model_key == "random_forest" else 0.15,
                stratify=stratify_arg,
            )
            a_train, a_test = None, None
        else:
            X_train, X_test, y_train, y_test, s_train, s_test, a_train, a_test = train_test_split(
                X_scaled,
                y,
                s,
                a,
                test_size=0.3 if model_key == "random_forest" else 0.15,
                stratify=stratify_arg,
            )

        if model_key == "random_forest":
            # RF is trained on train split and evaluated on test split for y_pred
            if epsilon is None:
                # diffprivlib RF still works with a huge epsilon; but for "truth" we use sklearn-like behavior:
                # to keep things consistent across modes, we train with a very large epsilon.
                eps_use = 1e9
            else:
                eps_use = float(epsilon)
            clf = _train_dp_rf(X_train, y_train, eps_use)
            y_pred = clf.predict(X_test)

            gaps.append(_dp_gap(y_pred, s_test, a_test))

        else:
            # NN uses encoded labels in main.py; here we ensure y is 0/1 already.
            y_pred = _train_dp_nn(X_train, y_train, X_test, y_test, epsilon)
            gaps.append(_dp_gap(y_pred, s_test, a_test))

    return float(np.mean(gaps)) if gaps else 0.0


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
