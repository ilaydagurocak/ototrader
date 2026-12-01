"""No-lookahead and behaviour checks for the phase-2 trend code."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ototrader.data import make_synthetic  # noqa: E402
from ototrader.trend import (apply_band, build_slow_features, donchian,  # noqa: E402
                             tsmom_ensemble, vol_target)

DF = make_synthetic(1500, timeframe="1d", seed=7)
CUT = 1000


def _same_prefix(full: pd.Series | pd.DataFrame, part: pd.Series | pd.DataFrame) -> None:
    if isinstance(full, pd.DataFrame):
        pd.testing.assert_frame_equal(full.iloc[:CUT], part)
    else:
        pd.testing.assert_series_equal(full.iloc[:CUT], part)


def test_momentum_does_not_peek():
    _same_prefix(tsmom_ensemble(DF["close"], 1), tsmom_ensemble(DF["close"].iloc[:CUT], 1))


def test_donchian_does_not_peek():
    full = donchian(DF["close"], DF["high"], DF["low"], 1)
    part = donchian(DF["close"].iloc[:CUT], DF["high"].iloc[:CUT], DF["low"].iloc[:CUT], 1)
    _same_prefix(full, part)


def test_vol_target_does_not_peek_and_never_levers():
    pos = pd.Series(1.0, index=DF.index)
    full = vol_target(pos, DF["close"], 1)
    _same_prefix(full, vol_target(pos.iloc[:CUT], DF["close"].iloc[:CUT], 1))
    assert full.max() <= 1.0 and full.min() >= 0.0


def test_slow_features_do_not_peek():
    _same_prefix(build_slow_features(DF, 1), build_slow_features(DF.iloc[:CUT], 1))


def test_momentum_levels():
    assert set(np.round(tsmom_ensemble(DF["close"], 1).unique(), 3)) <= {0.0, 0.333, 0.667, 1.0}


def test_band_skips_small_moves_but_always_exits():
    t = pd.Series([0.5, 0.55, 0.58, 0.7, 0.05, 0.0])
    assert apply_band(t, 0.10).tolist() == [0.5, 0.5, 0.5, 0.7, 0.05, 0.0]
