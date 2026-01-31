from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from diffprivlib.models import RandomForestClassifier as DPRandomForestClassifier

import torch
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# Windows-illegal filename chars: < > : " / \ | ? * plus control chars.
# Also avoid trailing dots/spaces (Windows), and reserved device names.
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def _safe_stem(name: str, *, max_len: int = 120) -> str:
    """
    Make a filesystem-safe stem for filenames across OSes (esp. Windows).
    - strips path
    - removes extension
    - replaces spaces with underscores
    - replaces illegal characters with underscore
    - collapses repeats
    - trims trailing dots/spaces
    - avoids reserved device names
    - limits length
    """
    base = Path(name).name.strip().replace(" ", "_")
    if "." in base:
        base = base.rsplit(".", 1)[0]

    # Replace illegal chars and control chars
    base = re.sub(r'[<>:"/\\|?*\x00-\x1F]', "_", base)

    # Collapse multiple underscores
    base = re.sub(r"_+", "_", base).strip("._ ")

    if not base:
        base = "untitled"

    # Avoid Windows reserved names (case-insensitive)
    if base.upper() in _WINDOWS_RESERVED:
        base = f"_{base}"

    # Limit length (keep it simple; caller adds suffixes)
    if len(base) > max_len:
        base = base[:max_len].rstrip("._ ")

    # Final guard: Windows forbids trailing dot/space
    base = base.rstrip(" .")

    return base or "untitled"


def _to_binary_series(s: pd.Series) -> np.ndarray:
    """Best-effort conversion to binary 0/1 (matches backend behavior)."""
    if pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors="coerce")
        uniq = pd.unique(vals.dropna())
        if len(uniq) > 0 and set(map(float, uniq[:10])) <= {0.0, 1.0}:
            return vals.fillna(0).astype(int).to_numpy()
        med = float(np.nanmedian(vals.to_numpy(dtype=float)))
        return (vals.to_numpy(dtype=float) > med).astype(int)

    codes, _ = pd.factorize(s.astype(str), sort=True)
    return (codes > np.median(codes)).astype(int)


def _make_X_y_for_label(df: pd.DataFrame, label_col: str) -> tuple[np.ndarray, np.ndarray]:
    if label_col not in df.columns:
        raise ValueError(f"Label col not found: {label_col}")

    feature_cols = [c for c in df.columns if c != label_col]
    Xdf = df[feature_cols].copy()

    try:
        X = Xdf.to_numpy(dtype=float)
    except Exception:
        X = pd.get_dummies(Xdf, drop_first=False).to_numpy(dtype=float)

    y = _to_binary_series(df[label_col]).astype(int)
    return X, y


def _train_dp_rf_full(X_scaled: np.ndarray, y: np.ndarray, epsilon: float) -> DPRandomForestClassifier:
    # X_scaled is MinMaxScaled => bounds are known, prevent PrivacyLeakWarning.
    clf = DPRandomForestClassifier(
        n_estimators=15,
        max_depth=15,
        shuffle=True,
        classes=[0, 1],
        epsilon=float(epsilon),
        bounds=(0.0, 1.0),
    )
    clf.fit(X_scaled, y)
    return clf


def _make_nn_model(input_dim: int, d_hidden: int = 32, num_classes: int = 2) -> nn.Module:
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

    return SimpleNN(input_dim, d_hidden=d_hidden, num_classes=num_classes)


def _sigma_for_target_epsilon_rdp(
    *,
    target_epsilon: float,
    delta: float,
    sample_rate: float,
    steps: int,
    tol: float = 0.05,
    sigma_low: float = 0.05,
    sigma_high: float = 50.0,
    max_iters: int = 60,
) -> float:
    """
    Calibrate noise_multiplier (sigma) to achieve target_epsilon using the RDP accountant.

    This avoids PRV/FFT-heavy calibration used by make_private_with_epsilon(), which can
    trigger MemoryError on some setups when run many times.
    """

    def eps_for_sigma(sigma: float) -> float:
        acc = RDPAccountant()
        for _ in range(steps):
            acc.step(noise_multiplier=float(sigma), sample_rate=float(sample_rate))
        return float(acc.get_epsilon(delta=float(delta)))

    # Bracket the solution: larger sigma => smaller epsilon.
    eps_at_high = eps_for_sigma(sigma_high)
    if eps_at_high > target_epsilon:
        raise RuntimeError(
            f"Cannot reach ε={target_epsilon} even with sigma={sigma_high}. "
            f"Got ε={eps_at_high:.2f}. Try increasing sigma_high or reducing steps."
        )

    eps_at_low = eps_for_sigma(sigma_low)
    if eps_at_low < target_epsilon:
        # Already more private than needed at sigma_low; return sigma_low.
        return float(sigma_low)

    lo, hi = float(sigma_low), float(sigma_high)
    for _ in range(max_iters):
        mid = (lo + hi) / 2.0
        eps_mid = eps_for_sigma(mid)

        if abs(eps_mid - target_epsilon) <= tol:
            return mid

        if eps_mid > target_epsilon:
            # Too much privacy loss => need more noise
            lo = mid
        else:
            # Too private => need less noise
            hi = mid

    return (lo + hi) / 2.0


def _train_dp_nn_full(
    X_scaled: np.ndarray,
    y: np.ndarray,
    *,
    epsilon: float,
    delta: float = 1e-5,
    epochs: int = 80,
    max_grad_norm: float = 1.0,
    secure_mode: bool = False,
) -> tuple[nn.Module, float, float]:
    """
    Train DP-SGD NN targeting epsilon by:
      1) Calibrating noise_multiplier with RDP accountant (cheap)
      2) Training using make_private() with that noise_multiplier

    Returns: (model_cpu, achieved_epsilon, noise_multiplier)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    ds = TensorDataset(X_t, y_t)

    batch_size = min(100, len(ds))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    sample_rate = batch_size / max(1, len(ds))
    steps_per_epoch = math.ceil(len(ds) / batch_size)
    steps = int(epochs * steps_per_epoch)

    sigma = _sigma_for_target_epsilon_rdp(
        target_epsilon=float(epsilon),
        delta=float(delta),
        sample_rate=float(sample_rate),
        steps=int(steps),
    )

    model = _make_nn_model(X_scaled.shape[1], d_hidden=32, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    privacy_engine = PrivacyEngine(secure_mode=secure_mode)
    model, optimizer, loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        noise_multiplier=float(sigma),
        max_grad_norm=float(max_grad_norm),
    )

    model.train()
    for _epoch in range(int(epochs)):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    achieved_eps = float(privacy_engine.get_epsilon(delta=float(delta)))
    return model.cpu(), achieved_eps, float(sigma)


def pretrain_models_all_labels(
    data_dir: str = "data",
    *,
    epsilon: float = 10.0,
    out_dir: str = "backend/model_cache",
    max_labels: Optional[int] = None,
) -> None:
    """
    For every CSV in data_dir:
      for every column as label_col:
        train RF + NN with epsilon (DP-SGD calibrated via RDP)
        save:
          <dataset_stem>_random_forest__label=<label_stem>.joblib  (dict: scaler, model)
          <dataset_stem>_neural_network__label=<label_stem>.pt     (dict: scaler, state_dict, input_dim, meta...)
    """
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    csv_files = sorted([p for p in data_path.glob("*.csv") if p.is_file()])
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found in: {data_path.resolve()}")

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        cols = list(df.columns)

        if max_labels is not None:
            cols = cols[: int(max_labels)]

        dataset_stem = _safe_stem(csv_file.name)

        for label_col in cols:
            # basic sanity: need enough rows to train something
            if len(df) < 20:
                continue

            try:
                X, y = _make_X_y_for_label(df, label_col)
                if X.size == 0 or len(np.unique(y)) < 2:
                    continue
            except Exception:
                continue

            scaler = MinMaxScaler()
            X_scaled = scaler.fit_transform(X)

            label_stem = _safe_stem(label_col)

            # RF
            rf = _train_dp_rf_full(X_scaled, y, epsilon=float(epsilon))
            rf_path = out_path / f"{dataset_stem}_random_forest__label={label_stem}.joblib"
            joblib.dump({"scaler": scaler, "model": rf}, rf_path)

            # NN (DP-SGD; epsilon-calibrated via RDP, avoids PRV memory blowups)
            nn_model, achieved_eps, sigma = _train_dp_nn_full(
                X_scaled,
                y,
                epsilon=float(epsilon),
                delta=1e-5,
                epochs=80,
                max_grad_norm=1.0,
                secure_mode=False,
            )
            nn_path = out_path / f"{dataset_stem}_neural_network__label={label_stem}.pt"
            torch.save(
                {
                    "scaler": scaler,
                    "state_dict": nn_model.state_dict(),
                    "input_dim": int(X_scaled.shape[1]),
                    # metadata (useful for debugging/repro)
                    "target_epsilon": float(epsilon),
                    "achieved_epsilon": float(achieved_eps),
                    "delta": 1e-5,
                    "noise_multiplier": float(sigma),
                    "epochs": 80,
                    "max_grad_norm": 1.0,
                },
                nn_path,
            )

            print(
                f"[OK] {csv_file.name} label={label_col} -> {rf_path.name}, {nn_path.name} "
                f"(NN ε≈{achieved_eps:.2f}, σ={sigma:.3f})"
            )


if __name__ == "__main__":
    pretrain_models_all_labels()
