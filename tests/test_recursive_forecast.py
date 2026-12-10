import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
from models.train_lgbm import FEATURE_COLS, recursive_forecast


class LagOne:
    """Mo hinh gia: du bao = lag_7 + 1."""
    def predict(self, x, num_iteration=None):
        return x["lag_7"].to_numpy() + 1


def test_uses_own_predictions_and_ignores_precomputed_lags():
    history = np.arange(28, dtype=float)[None, :]
    leaked = pd.DataFrame([[999.0] * len(FEATURE_COLS)], columns=FEATURE_COLS)
    pred = recursive_forecast(LagOne(), [leaked] * 15, history, 1)[0]
    assert pred[:7].tolist() == list(range(22, 29))
    assert pred[7:14].tolist() == list(range(23, 30))
    assert pred[14] == 24
