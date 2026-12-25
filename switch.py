"""Replay the published decision comparisons offline with Python 3."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).parent


def summarize():
    data = json.loads((ROOT / "observations.json").read_text())
    truck = data["aps_official"]
    pair = [truck[key] for key in ("standard", "thinking")]
    with (ROOT / "metrics.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["dataset"] == "digits" and r["effort"] in ("off", "micro")]
    digits = {}
    for row in rows:
        errors = round((1 - float(row["accuracy"])) * int(row["n_test"]))
        digits.setdefault(row["seed"], {})[row["effort"]] = errors
    assert len(rows) == 2 * len(digits) and all(len(v) == 2 for v in digits.values())

    def difference(field):
        return sum(float(row[field]) * (1 if row["effort"] == "micro" else -1) for row in rows)

    return dict(caught={str(round(float(k) * 100)): [m["inspection_budgets"][k]["failures_caught"]
                                                    for m in pair]
                        for k in pair[0]["inspection_budgets"]},
                failures=pair[0]["positives_test"], trucks=pair[0]["n_test"],
                credits=[int(m["api_credits"]) for m in pair],
                seconds=[round(m["fit_seconds"] + m["predict_seconds"], 1) for m in pair],
                digits=digits, digitCredits=int(difference("api_credits")),
                digitSeconds=round(difference("fit_seconds") + difference("predict_seconds"), 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Refresh the static calculator data")
    args = parser.parse_args()
    d = summarize()
    if args.export:
        (ROOT / "docs/data.js").write_text("const study = " + json.dumps(d, indent=2) + ";\n")
    print("Inspection capacity    Standard    Thinking")
    for budget, (off, on) in d["caught"].items():
        print(f"{budget:>3}% of fleet          {off:>8}    {on:>8}")
    print("Digit errors by split     Standard    Thinking")
    for seed, row in d["digits"].items():
        print(f"Seed {seed}                    {row['off']:>6}      {row['micro']:>6}")
    saved = sum(r['off'] - r['micro'] for r in d['digits'].values())
    print(f"Net errors avoided: {saved} / extra credits: {d['digitCredits']:,} / extra seconds: {d['digitSeconds']}")
