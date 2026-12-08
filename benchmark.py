"""Paired TabPFN-4 Thinking experiment for Advent Day 8."""

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split


DATASETS = {
    "breast_cancer": (load_breast_cancer, "classification", "roc_auc"),
    "digits": (load_digits, "classification", "accuracy"),
    "diabetes": (load_diabetes, "regression", "rmse"),
}


def load_split(name, seed):
    loader, task, metric = DATASETS[name]
    data = loader()
    x = np.asarray(data.data, dtype=np.float32)
    y = np.asarray(data.target)
    indices = np.arange(len(y))
    train, test = train_test_split(
        indices, test_size=0.25, random_state=seed,
        stratify=y if task == "classification" else None,
    )
    return x[train], x[test], y[train], y[test], train, test, task, metric


def score(task, metric, y, labels, probabilities):
    if task == "regression":
        return {"rmse": float(np.sqrt(mean_squared_error(y, labels)))}
    result = {
        "accuracy": float(accuracy_score(y, labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y, labels)),
    }
    if metric == "roc_auc":
        result["roc_auc"] = float(roc_auc_score(y, probabilities[:, 1]))
    return result


def usage_snapshot():
    """Read cumulative credits from the client usage summary."""
    from tabpfn_client import get_api_usage

    try:
        response = get_api_usage()
        match = re.search(r"used ([\d,.]+) of the allowed limit", response)
        return {"credits_used": float(match.group(1).replace(",", "")) if match else None,
                "response": response}
    except Exception as exc:
        return {"error": str(exc)}


def run_one(name, seed, thinking, effort):
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor

    x_train, x_test, y_train, y_test, train, test, task, metric = load_split(name, seed)
    model_class = TabPFNClassifier if task == "classification" else TabPFNRegressor
    if thinking:
        model = model_class(model_path="v4_default", thinking_mode=True,
                            thinking_effort=effort, thinking_metric=metric)
    else:
        model = model_class.create_default_for_version("v4")
    usage_before = usage_snapshot()
    start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    labels = np.asarray(model.predict(x_test))
    probabilities = np.asarray(model.predict_proba(x_test)) if task == "classification" and metric == "roc_auc" else None
    predict_seconds = time.perf_counter() - start
    usage_after = usage_snapshot()
    result = {
        "dataset": name, "seed": seed, "thinking": thinking, "effort": effort if thinking else "off",
        "metric": metric, "n_train": len(train), "n_test": len(test), "n_features": x_train.shape[1],
        "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        "api_credits": (usage_after["credits_used"] - usage_before["credits_used"]
                        if usage_before.get("credits_used") is not None and usage_after.get("credits_used") is not None
                        else None),
        **score(task, metric, y_test, labels, probabilities),
    }
    return result, {"before": usage_before, "after": usage_after}, {"train": train.tolist(), "test": test.tolist()}


def write_plot(rows, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(DATASETS), figsize=(12, 3.8))
    for ax, name in zip(axes, DATASETS):
        sample = [r for r in rows if r["dataset"] == name]
        pairs = {}
        for r in sample:
            pairs.setdefault(r["seed"], {})[r["thinking"]] = r
        for seed, pair in sorted(pairs.items()):
            if False in pair and True in pair:
                off, on = pair[False], pair[True]
                ax.plot([off["fit_seconds"] + off["predict_seconds"],
                         on["fit_seconds"] + on["predict_seconds"]],
                        [off[off["metric"]], on[on["metric"]]], color="#c9ced6", linewidth=1)
            for mode in (False, True):
                if mode not in pair:
                    continue
                r = pair[mode]
                ax.scatter(r["fit_seconds"] + r["predict_seconds"], r[r["metric"]],
                           marker="o" if mode else "s", s=62,
                           color="#e66a21" if mode else "#245f9f",
                           label=("Thinking" if mode else "Standard") if seed == min(pairs) else None,
                           zorder=3)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("Fit + predict wall time (s)")
        ax.set_ylabel(sample[0]["metric"].upper() if sample else "Score")
        if sample:
            ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--effort", choices=["micro", "mini", "low", "medium", "high", "xhigh", "max"], default="micro")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not os.environ.get("TABPFN_TOKEN"):
        parser.error("Set TABPFN_TOKEN in your environment; never put it in this repository.")
    args.output.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output / "metrics.csv"
    rows = []
    if metrics_path.exists():
        with metrics_path.open(newline="") as handle:
            for old in csv.DictReader(handle):
                old["seed"] = int(old["seed"])
                old["thinking"] = old["thinking"] == "True"
                for field in ("fit_seconds", "predict_seconds", "accuracy", "balanced_accuracy", "roc_auc", "rmse", "api_credits"):
                    if old.get(field) not in (None, ""):
                        old[field] = float(old[field])
                rows.append(old)
    completed = {(r["dataset"], r["seed"], r["thinking"], r["effort"]) for r in rows}
    for seed in args.seeds:
        for name in args.datasets:
            for thinking in (False, True):
                if (name, seed, thinking, args.effort if thinking else "off") in completed:
                    continue
                result, usage, split = run_one(name, seed, thinking, args.effort)
                rows.append(result)
                suffix = "thinking" if thinking else "standard"
                (args.output / f"{name}_{seed}_{suffix}_usage.json").write_text(json.dumps(usage, indent=2, default=str))
                (args.output / f"{name}_{seed}_split.json").write_text(json.dumps(split))
                with metrics_path.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
                    writer.writeheader()
                    writer.writerows(rows)
                print(json.dumps(result), flush=True)
    write_plot(rows, args.output / "pareto.png")


if __name__ == "__main__":
    main()
