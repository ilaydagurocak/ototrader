"""The final model, simulator, statistics and paper bot."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ototrader.data import make_synthetic  # noqa: E402
from ototrader.livefeed import FrameFeed  # noqa: E402
from ototrader.model import DEFAULT, config_from_dict, target_exposure, trend_signal  # noqa: E402
from ototrader.paper import (PaperError, compare_with_backtest, flatten_all, init_state,  # noqa: E402
                             load_state, run_step)
from ototrader.portfolio import Sleeve, buy_and_hold, rebalance, simulate  # noqa: E402
from ototrader.validation import (deflated_sharpe, sharpe_diff_test,  # noqa: E402
                                  stationary_bootstrap_indices)

CLOSE = make_synthetic(1500, timeframe="1d", seed=11)["close"]


# ------------------------------------------------------------------ model
def test_model_does_not_peek():
    full = target_exposure(CLOSE)
    part = target_exposure(CLOSE.iloc[:1000])
    pd.testing.assert_series_equal(full.iloc[:1000], part)


def test_model_bounds_and_vote_levels():
    e = target_exposure(CLOSE)
    assert e.min() >= 0 and e.max() <= 1
    sig = trend_signal(CLOSE)
    assert set(np.round(sig.unique() * 7, 6)) <= set(range(8))
    assert (sig.iloc[:160] == 0).all()  # silent until every vote has history


def test_config_roundtrip():
    assert config_from_dict(DEFAULT.as_dict()) == DEFAULT


# -------------------------------------------------------------- portfolio
def test_rebalance_buy_band_and_exit():
    s = Sleeve("X", cash=1000.0)
    tr = rebalance(s, 100.0, 0.5, cost=0.001, band=0.1)
    assert tr["side"] == "AL" and abs(s.exposure(100.0) - 0.5) < 0.01
    assert abs(s.value(100.0) - (1000 - tr["fee"])) < 1e-9          # value only drops by the fee
    assert rebalance(s, 100.0, 0.55, cost=0.001, band=0.1) is None  # inside the band
    tr = rebalance(s, 100.0, 0.0, cost=0.001, band=0.1)
    assert tr["side"] == "SAT" and s.qty == 0 and s.cash > 0


def test_never_spends_more_than_cash():
    s = Sleeve("X", cash=1000.0)
    rebalance(s, 50.0, 1.0, cost=0.01, band=0.0)
    assert s.cash >= -1e-9


def test_buy_and_hold_matches_price_change():
    closes = {"X": CLOSE}
    bh = buy_and_hold(closes, cost=0.001, capital=1000.0)
    expected = 1000.0 / (1.001) * CLOSE.iloc[-1] / CLOSE.iloc[0]
    assert abs(bh.equity["total"].iloc[-1] - expected) / expected < 1e-9


# ------------------------------------------------------------- statistics
def test_bootstrap_indices_in_range():
    ix = stationary_bootstrap_indices(5, 300, 20, np.random.default_rng(0))
    assert ix.shape == (5, 300) and ix.min() >= 0 and ix.max() < 300


def test_identical_series_have_no_edge():
    r = CLOSE.pct_change().fillna(0)
    res = sharpe_diff_test(r, r, n_boot=200)
    assert res["diff"] == 0 and res["p_value"] == 1.0


def test_more_trials_means_less_confidence():
    r = CLOSE.pct_change().fillna(0) + 0.002
    assert deflated_sharpe(r, 10, 0.5)["probability"] > deflated_sharpe(r, 1000, 0.5)["probability"]


# ------------------------------------------------------------------ paper
def _closes():
    a = make_synthetic(900, timeframe="1d", seed=21)["close"]
    b = make_synthetic(900, timeframe="1d", seed=22)["close"]
    return {"AAA/USDT": a, "BBB/USDT": b}


def test_paper_bot_matches_backtest_exactly(tmp_path):
    closes = _closes()
    folder = str(tmp_path / "paper")
    init_state(folder, list(closes), 10_000, "test", cost=0.0015)
    days = closes["AAA/USDT"].index[500:700]
    for d in days:
        res = run_step(folder, FrameFeed(closes, d + pd.Timedelta(days=1)))
        assert res["status"] == "ok"
    cmp = compare_with_backtest(folder, closes)
    assert len(cmp) == len(days)
    assert cmp["fark_%"].abs().max() < 1e-6, cmp["fark_%"].abs().max()


def test_paper_bot_is_idempotent_and_has_kill_switch(tmp_path):
    closes = _closes()
    folder = str(tmp_path / "paper")
    init_state(folder, list(closes), 10_000, "test", cost=0.0015)
    feed = FrameFeed(closes, closes["AAA/USDT"].index[600] + pd.Timedelta(days=1))
    assert run_step(folder, feed)["status"] == "ok"
    assert run_step(folder, feed)["status"] == "already_done"
    flatten_all(folder, feed)
    assert all(s["qty"] == 0 for s in load_state(folder)["sleeves"].values())
    assert run_step(folder, feed, force=True)["status"] == "stopped"


def test_paper_bot_refuses_stale_or_broken_data(tmp_path):
    closes = _closes()
    folder = str(tmp_path / "paper")
    init_state(folder, list(closes), 10_000, "test", cost=0.0015)
    today = closes["AAA/USDT"].index[600]
    with pytest.raises(PaperError):  # data stops 10 days before "today"
        run_step(folder, FrameFeed({k: v.loc[:today - pd.Timedelta(days=10)] for k, v in closes.items()}, today))
    broken = {k: v.copy() for k, v in closes.items()}
    broken["AAA/USDT"].iloc[600] *= 3  # fake 200% candle
    with pytest.raises(PaperError):
        run_step(folder, FrameFeed(broken, today + pd.Timedelta(days=1)))
