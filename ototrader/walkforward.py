"""Walk-forward training: the model is retrained every `test_bars` bars using
only the past `train_bars` bars, then predicts the next block it has never seen.
This is how it would actually have run live.

A `purge` gap of `horizon` bars sits between train and test, because the
labels of the last training rows look `horizon` bars into the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = {"logreg": "ML-LogReg", "gbm": "ML-GBM"}


def make_model(name: str, seed: int = 42):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    if name == "gbm":
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
            min_samples_leaf=200, l2_regularization=1.0, random_state=seed)
    raise ValueError(f"Bilinmeyen model: {name} (seçenekler: {', '.join(MODEL_NAMES)})")


def walk_forward(X: pd.DataFrame, y: pd.Series, model_name: str, train_bars: int,
                 test_bars: int, purge: int, start_at: int = 0, seed: int = 42,
                 on_fold=None) -> pd.Series:
    """Return out-of-sample P(y=1) for every bar that got a prediction (NaN elsewhere)."""
    proba = np.full(len(X), np.nan)
    feat_ok = X.notna().all(axis=1).to_numpy()
    lab_ok = y.notna().to_numpy()
    Xv, yv = X.to_numpy(), y.to_numpy()
    n = len(X)
    if not feat_ok.any():
        return pd.Series(proba, index=X.index)

    first = int(np.argmax(feat_ok))
    test_start = max(first + train_bars + purge, start_at)
    while test_start < n:
        test_end = min(test_start + test_bars, n)
        train_end = test_start - purge
        train_start = max(first, train_end - train_bars)
        tr = np.arange(train_start, train_end)
        tr = tr[feat_ok[tr] & lab_ok[tr]]
        te = np.arange(test_start, test_end)
        te = te[feat_ok[te]]
        if len(tr) > 100 and len(np.unique(yv[tr])) == 2 and len(te):
            model = make_model(model_name, seed)
            model.fit(Xv[tr], yv[tr].astype(int))
            proba[te] = model.predict_proba(Xv[te])[:, 1]
            if on_fold:
                on_fold(tr, te)
        test_start = test_end
    return pd.Series(proba, index=X.index)
