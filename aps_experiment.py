"""TabPFN-4 Thinking for rare truck air-system failures (OpenML 41138)."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from benchmark import usage_snapshot


def load_data(seed, cache_path, split):
    if cache_path.exists():
        frame = pd.read_parquet(cache_path)
    else:
        frame = fetch_openml(data_id=41138, as_frame=True, parser="auto").frame
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cache_path)
    y = (frame["class"].astype(str) == "pos").to_numpy(dtype=np.int8)
    x = frame.drop(columns="class").apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    if split == "official":
        # OpenML 41138 preserves UCI's 60,000 training rows followed by 16,000 test rows.
        train, test = np.arange(60_000), np.arange(60_000, len(y))
        assert len(y) == 76_000 and y[train].sum() == 1_000 and y[test].sum() == 375
    else:
        train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed, stratify=y)
    return x[train], x[test], y[train], y[test], train, test


def capture_at_budget(y, p, fraction):
    count = max(1, round(len(y) * fraction))
    chosen = np.argsort(-p, kind="stable")[:count]
    caught = int(y[chosen].sum())
    return {"inspections": count, "failures_caught": caught,
            "precision": caught / count, "recall": caught / int(y.sum())}


def evaluate(thinking, effort, x_train, x_test, y_train, y_test):
    from tabpfn_client import TabPFNClassifier

    model = (TabPFNClassifier(model_path="v4_default", thinking_mode=True,
                              thinking_effort=effort, thinking_metric="log_loss")
             if thinking else TabPFNClassifier.create_default_for_version("v4"))
    before = usage_snapshot()
    t0 = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    probabilities = np.asarray(model.predict_proba(x_test), dtype=float)
    predict_seconds = time.perf_counter() - t0
    after = usage_snapshot()
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    p = probabilities[:, 1]
    # UCI challenge costs: 10 for an unnecessary inspection, 500 for a missed APS failure.
    inspection = p >= 10 / (10 + 500)
    false_positives = int((inspection & (y_test == 0)).sum())
    false_negatives = int((~inspection & (y_test == 1)).sum())
    result = {
        "thinking": thinking, "effort": effort if thinking else "off",
        "n_train": len(y_train), "n_test": len(y_test), "positives_train": int(y_train.sum()),
        "positives_test": int(y_test.sum()), "n_features": x_train.shape[1],
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
        "average_precision": float(average_precision_score(y_test, p)),
        "roc_auc": float(roc_auc_score(y_test, p)),
        "fixed_cost_threshold": 10 / 510,
        "false_positives": false_positives, "false_negatives": false_negatives,
        "uci_cost_units": 10 * false_positives + 500 * false_negatives,
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "api_credits": (after["credits_used"] - before["credits_used"]
                        if before.get("credits_used") is not None and after.get("credits_used") is not None else None),
        "inspection_budgets": {str(f): capture_at_budget(y_test, p, f) for f in (0.01, 0.05, 0.10)},
    }
    return result, {"before": before, "after": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["official", "random"], default="official")
    parser.add_argument("--effort", choices=["micro", "mini", "low", "medium", "high"], default="micro")
    parser.add_argument("--estimate", action="store_true", help="Quote standard prediction credits without fitting")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("results/aps_official" if args.split == "official" else f"results/aps_random_{args.seed}")
    x_train, x_test, y_train, y_test, train, test = load_data(args.seed, Path("results/aps_raw.parquet"), args.split)
    print(f"APS: {len(train)} train, {len(test)} test, {x_train.shape[1]} features, "
          f"{y_train.sum()} train failures, {y_test.sum()} test failures", flush=True)
    if args.estimate:
        from tabpfn_client import estimate_cost
        quote = estimate_cost(x_train, x_test, model_version="v4", n_estimators=4)
        print("Standard prediction estimate:", quote.estimated_cost, flush=True)
        return
    if not os.environ.get("TABPFN_TOKEN"):
        parser.error("Set TABPFN_TOKEN; do not save it in this repository.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "split.json").write_text(json.dumps({"split": args.split, "seed": args.seed,
                                                         "train": train.tolist(), "test": test.tolist()}))
    for thinking in (False, True):
        suffix = "thinking" if thinking else "standard"
        result_path = args.output / f"{suffix}.json"
        if result_path.exists():
            print(f"Reusing {result_path}", flush=True)
            continue
        result, usage = evaluate(thinking, args.effort, x_train, x_test, y_train, y_test)
        result_path.write_text(json.dumps(result, indent=2))
        (args.output / f"{suffix}_usage.json").write_text(json.dumps(usage, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
