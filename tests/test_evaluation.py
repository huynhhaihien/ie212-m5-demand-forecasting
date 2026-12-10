"""Independent scalar reference + analytic fixtures, not production-code mirrors."""

import math

import numpy as np
import pandas as pd
import pytest

from evaluation.metrics import M5Evaluator, point_metrics, training_scales
from evaluation.data import dollar_weights, folds
from models.baselines import seasonal_naive, ets_forecast


@pytest.fixture
def sample():
    metadata = pd.DataFrame({
        "series_id": ["a", "b", "c", "d"],
        "item_id": ["i1", "i2", "i1", "i2"],
        "store_id": ["s1", "s1", "s2", "s2"],
        "state_id": ["x", "x", "y", "y"],
        "cat_id": ["c1", "c2", "c1", "c2"],
        "dept_id": ["d1", "d2", "d1", "d2"],
    })
    history = np.tile(np.arange(35, dtype=float), (4, 1))
    train = pd.date_range("2020-01-01", periods=35)
    forecast = pd.date_range(train[-1] + pd.Timedelta(days=1), periods=28)
    dollars = np.array([1., 2., 3., 4.])
    return metadata, history, train, forecast, dollars


def test_perfect_and_all_zero_forecast_by_hand(sample):
    evaluator = M5Evaluator(*sample)
    actual = np.ones((4, 28))
    perfect, _, levels = evaluator.evaluate(actual, actual)
    assert perfect == {"rmse": 0., "mae": 0., "rmsse": 0., "wrmsse": 0.}
    assert len(levels) == 12
    # Every history increments by one: group error=n, group scale=n^2.
    zero, _, _ = evaluator.evaluate(actual, np.zeros_like(actual))
    assert zero == pytest.approx(dict.fromkeys(["rmse", "mae", "rmsse", "wrmsse"], 1.))


def test_weighted_hierarchy_against_independent_scalar_reference(sample):
    metadata, history, train, future, dollars = sample
    errors = [1., 2., 3., 4.]
    evaluator = M5Evaluator(*sample)
    actual = np.tile(np.array(errors)[:, None], (1, 28))
    result, _, _ = evaluator.evaluate(actual, np.zeros_like(actual))
    # Reference built from raw records and Python scalars, with independent
    # hierarchy definition. Constant errors and linear history permit exact RMSSE.
    dimensions = [[], ["state_id"], ["store_id"], ["cat_id"], ["dept_id"],
                  ["state_id", "cat_id"], ["state_id", "dept_id"],
                  ["store_id", "cat_id"], ["store_id", "dept_id"],
                  ["item_id"], ["item_id", "state_id"], ["item_id", "store_id"]]
    expected = 0.
    records = metadata.to_dict("records")
    for dimension in dimensions:
        groups = {}
        for i, row in enumerate(records):
            groups.setdefault(tuple(row[k] for k in dimension), []).append(i)
        for indices in groups.values():
            group_error = sum(errors[i] for i in indices)
            group_scale_root = len(indices)
            group_weight = sum(float(dollars[i]) for i in indices) / sum(dollars)
            expected += group_weight * group_error / group_scale_root / 12
    assert result["wrmsse"] == pytest.approx(expected)
    assert result["rmse"] == pytest.approx(math.sqrt(7.5))
    assert result["mae"] == 2.5


def test_scale_discards_leading_zeros_uses_one_step_not_seven():
    assert training_scales([[0, 0, 2, 4, 8]]) == pytest.approx([10.])
    for history in ([[0, 0, 0]], [[0, 0, 2]], [[2, 2, 2]]):
        with pytest.raises(ValueError, match="scale"):
            training_scales(history)


def test_frames_order_and_strict_keys(sample):
    evaluator = M5Evaluator(*sample)
    keys = pd.MultiIndex.from_product([sample[0].series_id, sample[3]],
                                     names=["series_id", "date"]).to_frame(index=False)
    actual = keys.assign(y_true=1.)
    predicted = keys.assign(y_pred=0.)
    assert evaluator.evaluate_frames(actual, predicted)[0] == evaluator.evaluate_frames(
        actual.sample(frac=1, random_state=4), predicted.sample(frac=1, random_state=7))[0]
    for invalid in (predicted.iloc[:-1], pd.concat([predicted, predicted.iloc[:1]]),
                    predicted.assign(series_id="unknown"), predicted.assign(y_pred=np.nan),
                    predicted.assign(y_pred=np.inf)):
        with pytest.raises(ValueError):
            evaluator.evaluate_frames(actual, invalid)


def test_history_forecast_overlap_rejected(sample):
    metadata, history, train, forecast, dollars = sample
    with pytest.raises(ValueError, match="leakage"):
        M5Evaluator(metadata, history, train, forecast - pd.Timedelta(days=1), dollars)


def test_dollar_weights_ignore_future_and_handle_missing(sample):
    metadata, history, train, forecast, _ = sample
    days = [f"d_{i}" for i in range(1, 64)]
    calendar = pd.DataFrame({"d": days, "wm_yr_wk": [1] * 35 + [2] * 28})
    prices = metadata[["store_id", "item_id"]].assign(wm_yr_wk=1, sell_price=2.)
    future_prices = metadata[["store_id", "item_id"]].assign(wm_yr_wk=2, sell_price=1e9)
    expected = 2 * history[:, -28:].sum(axis=1)
    weights = dollar_weights(metadata, history, days[:35], calendar,
                             pd.concat([prices, future_prices]))
    assert weights == pytest.approx(expected)
    changed = future_prices.assign(sell_price=np.nan)
    assert dollar_weights(metadata, history, days[:35], calendar,
                          pd.concat([prices, changed])) == pytest.approx(weights)
    with pytest.raises(ValueError, match="Missing price"):
        dollar_weights(metadata, history, days[:35], calendar, prices.iloc[:-1])
    no_sales = history.copy()
    no_sales[-1] = 0
    assert dollar_weights(metadata, no_sales, days[:35], calendar, prices.iloc[:-1])[-1] == 0


def test_weights_change_by_fold_and_no_test_revenue(sample):
    metadata = sample[0]
    history = np.ones((4, 63))
    history[:, 35:] = 1000
    calendar = pd.DataFrame({"d": [f"d_{i}" for i in range(1, 64)],
                             "wm_yr_wk": [1] * 35 + [2] * 28})
    prices = metadata[["store_id", "item_id"]].assign(wm_yr_wk=1, sell_price=2.)
    assert dollar_weights(metadata, history[:, :35], calendar.d[:35].tolist(),
                          calendar, prices) == pytest.approx(np.full(4, 56.))


def test_weekly_forecast_is_recursive_without_test_labels():
    history = np.array([list(range(1, 15))])
    forecast = seasonal_naive(history)
    assert forecast.shape == (1, 28)
    assert forecast.tolist() == [list(range(8, 15)) * 4]
    # Forecast is a copy and cannot mutate training data.
    forecast[0, 0] = -1
    assert history[0, -7] == 8


def test_global_rmse_is_not_average_series_rmse():
    result = point_metrics([[0, 0], [0, 0]], [[0, 0], [2, 2]])
    assert result == pytest.approx({"rmse": math.sqrt(2), "mae": 1})


def test_fold_boundaries():
    days = [f"d_{i}" for i in range(1, 1942)]
    dates = pd.date_range("2011-01-29", periods=1941)
    split = folds(days, dates)
    assert split["validation"][0] == 1885
    assert split["test"][0] == 1913
    assert str(split["validation"][1][0].date()) == "2016-03-28"
    assert str(split["test"][1][-1].date()) == "2016-05-22"


def test_ets_smoke_has_no_substitution():
    pytest.importorskip("statsmodels")
    weekly = np.tile([1., 2., 3., 4., 5., 6., 7.], 12)[None, :]
    forecast, diagnostics = ets_forecast(weekly)
    assert diagnostics[0]["status"] == "ok"
    assert forecast.shape == (1, 28)
    assert forecast[0] == pytest.approx(np.tile(weekly[0, -7:], 4), abs=0.02)


def test_ets_parallel_matches_serial():
    pytest.importorskip("statsmodels")
    weekly = np.tile([1., 2., 3., 4., 5., 6., 7.], 8)
    history = np.stack([weekly, weekly * 2])
    serial, _ = ets_forecast(history, workers=1)
    parallel, diagnostic = ets_forecast(history, workers=2)
    assert all(record["status"] == "ok" for record in diagnostic)
    np.testing.assert_allclose(serial, parallel, atol=1e-10)


def test_ets_invalid_fit_is_reported_without_substitution():
    pytest.importorskip("statsmodels")
    forecast, diagnostic = ets_forecast(np.array([[np.nan] * 4]))
    assert diagnostic[0]["status"] == "failed"
    assert np.isnan(forecast).all()


def test_context_invariant_and_weights_normalized(sample):
    evaluator = M5Evaluator(*sample)
    assert sum(float(weights.sum()) for _, _, weights in evaluator.context) == pytest.approx(1.)
    assert [float(weights.sum()) for _, _, weights in evaluator.context] == pytest.approx([1/12] * 12)
    original = [scale.copy() for _, scale, _ in evaluator.context]
    evaluator.evaluate(np.ones((4, 28)), np.zeros((4, 28)))
    evaluator.evaluate(np.full((4, 28), 1000.), np.zeros((4, 28)))
    for (_, scale, _), expected in zip(evaluator.context, original):
        np.testing.assert_array_equal(scale, expected)


def test_invalid_metadata_and_price_keys(sample):
    metadata, history, train, forecast, dollars = sample
    with pytest.raises(ValueError, match="unique"):
        M5Evaluator(metadata.assign(series_id="same"), history, train, forecast, dollars)
    with pytest.raises(ValueError, match="weights"):
        M5Evaluator(metadata, history, train, forecast, -dollars)
    calendar = pd.DataFrame({"d": [f"d_{i}" for i in range(35)], "wm_yr_wk": 1})
    prices = metadata[["store_id", "item_id"]].assign(wm_yr_wk=1, sell_price=1.)
    with pytest.raises(ValueError, match="Duplicate"):
        dollar_weights(metadata, history, calendar.d.tolist(), calendar,
                       pd.concat([prices, prices.iloc[:1]]))
