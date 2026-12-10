"""Frozen weekly baselines; never consume labels inside the forecast horizon."""

import warnings
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np


def seasonal_naive(history, horizon=28):
    history = np.asarray(history)
    if history.ndim != 2 or history.shape[1] < 7 or not np.isfinite(history).all():
        raise ValueError("Seasonal Naive requires finite 2D history with >=7 days")
    return history[:, -7:][:, np.arange(horizon) % 7].astype(float)


def _fit_ets(task):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    i, row, horizon = task
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = ExponentialSmoothing(np.asarray(row, dtype=float), trend=None,
                                       seasonal="add", seasonal_periods=7,
                                       initialization_method="estimated").fit(optimized=True)
            forecast = np.asarray(fit.forecast(horizon))
        if not bool(fit.mle_retvals.get("success", True)) or not np.isfinite(forecast).all():
            raise ValueError("ETS optimizer did not converge or forecast is nonfinite")
        return i, forecast, {"row": i, "status": "ok",
                             "detail": " | ".join(str(w.message) for w in caught)}
    except Exception as exc:
        return i, None, {"row": i, "status": "failed", "detail": str(exc)}


def ets_forecast(history, horizon=28, workers=1, progress_path=None):
    """ETS(A,N,A), period 7. Failures/warnings are returned per series.

    No clipping, model substitution, downsampling, or silent failed fit.
    """
    predictions = np.full((len(history), horizon), np.nan)
    diagnostics = []
    tasks = ((i, row, horizon) for i, row in enumerate(history))
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        results = executor.map(_fit_ets, tasks, chunksize=8) if executor else map(_fit_ets, tasks)
        for i, forecast, diagnostic in results:
            if forecast is not None:
                predictions[i] = forecast
            diagnostics.append(diagnostic)
            if progress_path and (len(diagnostics) % 100 == 0 or len(diagnostics) == len(history)):
                Path(progress_path).write_text(json.dumps({"completed": len(diagnostics),
                    "total": len(history), "failed": sum(d["status"] != "ok" for d in diagnostics)}),
                    encoding="utf-8")
    finally:
        if executor:
            executor.shutdown()
    return predictions, diagnostics
