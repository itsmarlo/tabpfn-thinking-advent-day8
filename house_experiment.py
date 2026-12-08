"""TabPFN-4 Thinking for King County sale prices (OpenML 42731)."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from benchmark import usage_snapshot


def load_data(split):
    cache = Path("results/house_raw.parquet")
    if cache.exists():
        frame = pd.read_parquet(cache)
    else:
        frame = fetch_openml(data_id=42731, as_frame=True, parser="auto").frame
        cache.parent.mkdir(exist_ok=True)
        frame.to_parquet(cache)
    x = frame.drop(columns="price").copy()
    x["zipcode"] = x["zipcode"].astype(str)
    y = pd.to_numeric(frame["price"]).to_numpy(dtype=np.float32)
    if split == "random":
        train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42)
    else:
        dates = pd.to_datetime(x[["date_year", "date_month", "date_day"]].rename(
            columns={"date_year": "year", "date_month": "month", "date_day": "day"}))
        order = np.argsort(dates.to_numpy(), kind="stable")
        cut = round(0.75 * len(y))
        train, test = order[:cut], order[cut:]
        assert dates.iloc[train].max() <= dates.iloc[test].min()
    return x.iloc[train], x.iloc[test], y[train], y[test], train, test


def evaluate(thinking, x_train, x_test, y_train, y_test):
    from tabpfn_client import TabPFNRegressor

    model = (TabPFNRegressor(model_path="v4_default", thinking_mode=True,
                             thinking_effort="micro", thinking_metric="rmse")
             if thinking else TabPFNRegressor.create_default_for_version("v4"))
    before = usage_snapshot()
    start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    pred = np.asarray(model.predict(x_test), dtype=float)
    predict_seconds = time.perf_counter() - start
    after = usage_snapshot()
    result = {
        "thinking": thinking, "effort": "micro" if thinking else "off",
        "n_train": len(y_train), "n_test": len(y_test), "n_features": x_train.shape[1],
        "rmse_usd": float(np.sqrt(mean_squared_error(y_test, pred))),
        "mae_usd": float(mean_absolute_error(y_test, pred)),
        "r2": float(r2_score(y_test, pred)),
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "api_credits": (after["credits_used"] - before["credits_used"]
                        if before.get("credits_used") is not None and after.get("credits_used") is not None else None),
    }
    return result, {"before": before, "after": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["random", "future"], default="future")
    args = parser.parse_args()
    if not os.environ.get("TABPFN_TOKEN"):
        parser.error("Set TABPFN_TOKEN; do not save it in this repository.")
    x_train, x_test, y_train, y_test, train, test = load_data(args.split)
    directory = Path(f"results/house_{args.split}")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "split.json").write_text(json.dumps({"split": args.split, "train": train.tolist(), "test": test.tolist()}))
    print(f"House sales {args.split}: {len(train)} train, {len(test)} test", flush=True)
    for thinking in (False, True):
        suffix = "thinking" if thinking else "standard"
        path = directory / f"{suffix}.json"
        if path.exists():
            print(f"Reusing {path}", flush=True)
            continue
        result, usage = evaluate(thinking, x_train, x_test, y_train, y_test)
        path.write_text(json.dumps(result, indent=2))
        (directory / f"{suffix}_usage.json").write_text(json.dumps(usage, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
