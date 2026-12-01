"""Guards against the classic backtest bugs. Run with:  python -m pytest -q"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ototrader.backtest import compute_metrics, extract_trades, run_backtest  # noqa: E402
from ototrader.data import make_synthetic  # noqa: E402
from ototrader.features import build_features, make_labels  # noqa: E402
from ototrader.strategies import proba_to_position, sma_cross  # noqa: E402
from ototrader.walkforward import walk_forward  # noqa: E402


def test_features_do_not_peek_into_the_future():
    df = make_synthetic(3000, seed=1)
    full = build_features(df, 60)
    cut = build_features(df.iloc[:2000], 60)
    pd.testing.assert_frame_equal(full.iloc[:2000], cut)


def test_sma_cross_does_not_peek():
    df = make_synthetic(1500, seed=2)
    pd.testing.assert_series_equal(sma_cross(df["close"]).iloc[:1000], sma_cross(df["close"].iloc[:1000]))


def test_position_is_applied_on_the_next_bar():
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    close = pd.Series([100.0, 110.0, 121.0, 121.0], index=idx)
    # signal at bar 0's close -> earns bar 1's +10%, not bar 0's
    bt = run_backtest(close, pd.Series([1.0, 0, 0, 0], index=idx), cost_per_side=0.0)
    assert np.isclose(bt["equity"].iloc[-1], 1.10)
    bt = run_backtest(close, pd.Series([0, 1.0, 0, 0], index=idx), cost_per_side=0.0)
    assert np.isclose(bt["equity"].iloc[-1], 1.10)


def test_costs_are_charged_on_entry_and_exit():
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    close = pd.Series(100.0, index=idx)
    bt = run_backtest(close, pd.Series([1.0, 0, 0, 0], index=idx), cost_per_side=0.001)
    assert np.isclose(bt["cost"].sum(), 0.002)
    trades = extract_trades(bt)
    assert len(trades) == 1 and trades[0] < 0


def test_walk_forward_never_trains_on_overlapping_labels():
    df = make_synthetic(6000, seed=3)
    X = build_features(df, 60)
    horizon = 4
    y, _ = make_labels(df["close"], horizon, 0.003)
    folds = []
    walk_forward(X, y, "logreg", train_bars=2000, test_bars=500, purge=horizon,
                 on_fold=lambda tr, te: folds.append((tr.max(), te.min())))
    assert folds
    for last_train, first_test in folds:
        # the last training label must be fully known before the test block starts
        assert last_train + horizon < first_test


def test_no_edge_on_pure_random_data():
    df = make_synthetic(12000, seed=4)
    X = build_features(df, 60)
    y, _ = make_labels(df["close"], 4, 0.003)
    p = walk_forward(X, y, "logreg", train_bars=4000, test_bars=1000, purge=4)
    mask = p.notna() & y.notna()
    auc = roc_auc_score(y[mask], p[mask])
    assert 0.45 < auc < 0.55, f"AUC {auc:.3f} on random data means something is leaking"


def test_hysteresis_rule():
    p = pd.Series([0.4, 0.52, 0.47, 0.44, 0.51, np.nan])
    assert proba_to_position(p, 0.50, 0.45).tolist() == [0, 1, 1, 0, 1, 0]


def test_metrics_smoke():
    df = make_synthetic(2000, seed=5)
    bt = run_backtest(df["close"], sma_cross(df["close"]), 0.0015)
    m = compute_metrics(bt, 24 * 365)
    assert set(m) >= {"total_return", "sharpe", "max_drawdown", "n_trades"}
