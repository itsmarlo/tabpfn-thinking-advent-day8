"""TabPFN-4 Thinking on next-year hourly bike demand (OpenML 42712)."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_absolute_error, mean_squared_error

from benchmark import usage_snapshot


def load_data():
    cache = Path("results/bike_raw.parquet")
    if cache.exists():
        frame = pd.read_parquet(cache)
    else:
        frame = fetch_openml(data_id=42712, as_frame=True, parser="auto").frame
        cache.parent.mkdir(exist_ok=True)
        frame.to_parquet(cache)
    assert len(frame) == 17_379 and set(frame["year"].astype(int)) == {0, 1}
    train_mask = frame["year"].astype(int).to_numpy() == 0
    x = frame.drop(columns=["count", "year"]).copy()
    for column in ("season", "weather"):
        x[column] = x[column].astype(str)
    for column in ("holiday", "workingday"):
        x[column] = x[column].astype(str).map({"False": 0, "True": 1}).astype(int)
    x["time_index"] = np.arange(len(frame), dtype=np.int64)
    y = pd.to_numeric(frame["count"]).to_numpy(dtype=np.float32)
    return x.iloc[train_mask], x.iloc[~train_mask], y[train_mask], y[~train_mask]


def evaluate(name, x_train, x_test, y_train, y_test):
    from tabpfn_client import TabPFNRegressor

    if name == "standard":
        model = TabPFNRegressor.create_default_for_version("v4")
    elif name == "thinking":
        model = TabPFNRegressor(model_path="v4_default", thinking_mode=True,
                                thinking_effort="micro", thinking_metric="rmse")
    else:
        model = TabPFNRegressor(model_path="v4_default", thinking_mode=True,
                                thinking_effort="micro", thinking_metric="rmse",
                                time_col="time_index")
    before = usage_snapshot()
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    prediction = np.asarray(model.predict(x_test), dtype=float)
    predict_seconds = time.perf_counter() - t0
    after = usage_snapshot()
    result = {
        "model": name, "n_train": len(y_train), "n_test": len(y_test), "n_features": x_train.shape[1],
        "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
        "mae": float(mean_absolute_error(y_test, prediction)),
        "wape": float(np.abs(y_test - prediction).sum() / y_test.sum()),
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "api_credits": (after["credits_used"] - before["credits_used"]
                        if before.get("credits_used") is not None and after.get("credits_used") is not None else None),
    }
    return result, {"before": before, "after": after}


def main():
    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit("Set TABPFN_TOKEN; do not save it in this repository.")
    x_train, x_test, y_train, y_test = load_data()
    output = Path("results/bike")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Bike demand: {len(y_train)} train hours, {len(y_test)} test hours, "
          f"mean count {y_train.mean():.1f} -> {y_test.mean():.1f}", flush=True)
    for name in ("standard", "thinking", "thinking_time"):
        path = output / f"{name}.json"
        if path.exists():
            print(f"Reusing {path}", flush=True)
            continue
        result, usage = evaluate(name, x_train, x_test, y_train, y_test)
        path.write_text(json.dumps(result, indent=2))
        (output / f"{name}_usage.json").write_text(json.dumps(usage, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
