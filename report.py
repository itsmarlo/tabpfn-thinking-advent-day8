"""Turn completed benchmark results into a concise, source-backed report."""

import csv
import shutil
import statistics
from pathlib import Path


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}" if value not in (None, "") else "—"


def main():
    directory = Path("results")
    with (directory / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    pairs = {}
    for row in rows:
        pairs.setdefault((row["dataset"], row["seed"]), {})[row["thinking"]] = row
    lines = [
        "# TabPFN-4 Thinking: measured trade-off", "",
        "Three paired 75/25 splits (seeds 42–44) of each dataset. Values below are means. "
        "Wall time includes API upload, queueing, fit, and prediction. "
        "The binary task calls both `predict` and `predict_proba` in each mode.", "",
        "| Dataset | Primary metric | Standard | Thinking | Mean improvement | Time off / on (s) | API credits off / on | Thinking wins |",
        "| --- | --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    gains = []
    for name in sorted({key[0] for key in pairs}):
        matched = [pair for (dataset, _), pair in pairs.items() if dataset == name and "False" in pair and "True" in pair]
        if not matched:
            continue
        metric = matched[0]["False"]["metric"]
        off_score = statistics.mean(float(pair["False"][metric]) for pair in matched)
        on_score = statistics.mean(float(pair["True"][metric]) for pair in matched)
        improvement = (off_score - on_score) / off_score * 100 if metric == "rmse" else (on_score - off_score) / abs(off_score) * 100
        wins = sum(float(pair["True"][metric]) < float(pair["False"][metric]) if metric == "rmse"
                   else float(pair["True"][metric]) > float(pair["False"][metric]) for pair in matched)
        gains.append((name, improvement, wins, len(matched)))
        times = " / ".join(fmt(statistics.mean(float(pair[mode]["fit_seconds"]) + float(pair[mode]["predict_seconds"]) for pair in matched), 1)
                             for mode in ("False", "True"))
        credits = " / ".join(fmt(statistics.mean(float(pair[mode]["api_credits"]) for pair in matched), 0)
                               for mode in ("False", "True"))
        lines.append(f"| {name} | {metric} | {fmt(off_score, 5)} | {fmt(on_score, 5)} | {improvement:+.3f}% | {times} | {credits} | {wins}/{len(matched)} |")
    lines.extend(["", "![Quality versus compute across paired splits](pareto.png)", "",
                  "## Individual splits", "",
        "| Dataset | Seed | Primary metric | Standard | Thinking | Improvement | Time off / on (s) | API credits off / on |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- | --- |",
    ])
    for (name, seed), pair in sorted(pairs.items()):
        if "False" not in pair or "True" not in pair:
            continue
        off, on = pair["False"], pair["True"]
        metric = off["metric"]
        a, b = float(off[metric]), float(on[metric])
        improvement = (a - b) / a * 100 if metric == "rmse" else (b - a) / abs(a) * 100
        times = " / ".join(fmt(float(r["fit_seconds"]) + float(r["predict_seconds"]), 1) for r in (off, on))
        credits = " / ".join(fmt(r["api_credits"], 0) for r in (off, on))
        lines.append(f"| {name} | {seed} | {metric} | {fmt(a)} | {fmt(b)} | {improvement:+.2f}% | {times} | {credits} |")
    lines.extend(["", "## Practical takeaway", ""])
    if gains:
        lines.append("Thinking produced small mean gains on these small datasets, but the per-split results include ties and losses. "
                     "The standard model is already near the accuracy ceiling for digits and breast cancer. "
                     "A practical rule is to pay for Thinking only after a representative validation set shows a gain large enough to justify the extra fit time and credits. "
                     "These three datasets and three splits do not establish a universal threshold; larger, grouped, or temporal tasks need separate tests.")
        lines.extend(["", "The breast cancer dataset is a research benchmark. These scores do not establish clinical usefulness or safety."])
    else:
        lines.append("No complete standard/Thinking pair is available yet.")
    Path("RESULTS.md").write_text("\n".join(lines) + "\n")
    shutil.copyfile(directory / "metrics.csv", "metrics.csv")
    shutil.copyfile(directory / "pareto.png", "pareto.png")
    print("RESULTS.md")


if __name__ == "__main__":
    main()
