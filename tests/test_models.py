import numpy as np
import pandas as pd
import pytest

from talentia.models.common import mape, ndcg_at_k, precision_at_k, set_prf, temporal_split, wape
from talentia.models.forecasting import FEATS, _training_set


def test_ranking_metrics():
    assert ndcg_at_k(np.array([2, 1, 0, 0]), 3) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([0, 0, 2]), 3) < 0.6
    assert precision_at_k(np.array([1, 0, 1, 0]), 2) == 0.5


def test_regression_metrics():
    y, p = np.array([10.0, 0.0, 20.0]), np.array([12.0, 1.0, 18.0])
    assert wape(y, p) == pytest.approx(5 / 30)
    assert mape(y, p) == pytest.approx((0.2 + 0.1) / 2)  # le zéro est exclu


def test_set_prf():
    r = set_prf([{"a", "b"}], [{"a", "c"}])
    assert r == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_temporal_split_has_no_leakage():
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=100, freq="D")})
    train, test, cutoff = temporal_split(df, "d", test_weeks=2)
    assert train["d"].max() <= cutoff < test["d"].min()


def test_forecast_training_set_never_sees_future():
    Y = np.ones((200, 3))
    Y[150:] = 1e6  # valeurs « futures » extrêmes
    X, y = _training_set(Y, np.arange(200) % 52 + 1, h=4, last_target=140)
    assert y.max() <= np.log1p(1.0) + 1e-9
    value_cols = [i for i, f in enumerate(FEATS) if f not in ("woy", "h")]  # variables construites à partir de y
    assert X[:, value_cols].max() <= np.log1p(1.0) + 1e-9
