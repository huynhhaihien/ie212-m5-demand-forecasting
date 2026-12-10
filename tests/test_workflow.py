"""Synthetic integration fixtures only; never used as reported M5 statistics."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from evaluation.data import fingerprints, load_sales
from evaluation.eda import analyze
from scripts.run_baselines import run


@pytest.fixture
def raw_csvs(tmp_path):
    data = tmp_path / "raw"
    data.mkdir()
    metadata = pd.DataFrame({"id": ["a", "b"], "item_id": ["i1", "i2"],
        "dept_id": ["d", "d"], "cat_id": ["c", "c"],
        "store_id": ["s", "s"], "state_id": ["x", "x"]})
    history = np.tile(np.arange(84), (2, 1))
    sales = pd.concat([metadata, pd.DataFrame(history, columns=[f"d_{i}" for i in range(1, 85)])], axis=1)
    sales.to_csv(data / "sales_train_evaluation.csv", index=False)
    dates = pd.date_range("2020-01-01", periods=84)
    calendar = pd.DataFrame({"date": dates, "d": [f"d_{i}" for i in range(1, 85)],
        "wm_yr_wk": np.arange(84) // 7, "event_name_1": np.nan, "event_name_2": np.nan})
    calendar.to_csv(data / "calendar.csv", index=False)
    prices = pd.MultiIndex.from_product([["s"], ["i1", "i2"], range(12)],
        names=["store_id", "item_id", "wm_yr_wk"]).to_frame(index=False).assign(sell_price=1.)
    prices.to_csv(data / "sell_prices.csv", index=False)
    return data


def test_eda_outputs_match_fixture_and_preserve_inputs(raw_csvs, tmp_path):
    import matplotlib.pyplot as plt
    before = fingerprints(raw_csvs)
    output = tmp_path / "eda"
    summary, description, _, _, observations, figures = analyze(raw_csvs, output, limit=2)
    assert summary["scope"] == "smoke"
    assert summary["historical_cells"] == 168
    assert summary["zero_rate"] == pytest.approx(1 / 84)
    assert summary["total_units"] == 2 * sum(range(84))
    assert len(figures) == 8 and len(list(output.glob("*.png"))) == 8
    assert 5 <= len(observations) <= 10
    assert len(description[description.file == "sales_train_evaluation.csv"]) == 90
    assert fingerprints(raw_csvs) == before
    plt.close("all")


def test_runner_smoke_then_full_and_gate(raw_csvs, tmp_path):
    args = SimpleNamespace(data_dir=raw_csvs, output_dir=tmp_path / "smoke", scope="smoke",
        smoke_series=2, smoke_evidence=None, models=["seasonal_naive"], workers=1)
    run(args)
    manifest = args.output_dir / "manifest.json"
    assert json.loads(manifest.read_text())["status"] == "PASS"
    scores = pd.read_csv(args.output_dir / "baseline_results.csv")
    assert set(scores.window) == {"validation", "test"}
    assert {"model", "rmse", "mae", "wrmsse"}.issubset(scores.columns)
    args.scope, args.output_dir = "full", tmp_path / "full-no-evidence"
    with pytest.raises(ValueError, match="requires"):
        run(args)
    args.smoke_evidence = manifest
    args.output_dir = tmp_path / "full"
    run(args)
    assert json.loads((args.output_dir / "manifest.json").read_text())["status"] == "PASS"
    args.output_dir = tmp_path / "wrong-model"
    args.models = ["ets"]
    with pytest.raises(ValueError, match="identical"):
        run(args)


def test_missing_daily_column_is_rejected(raw_csvs):
    path = raw_csvs / "sales_train_evaluation.csv"
    pd.read_csv(path).drop(columns="d_7").to_csv(path, index=False)
    with pytest.raises(ValueError, match="schema"):
        load_sales(raw_csvs)
