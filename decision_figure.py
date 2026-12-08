"""Build the two operational quality-vs-compute panels from saved measurements."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def load(path):
    return json.loads(Path(path).read_text())


def main():
    aps_off = load("results/aps_official/standard.json")
    aps_on = load("results/aps_official/thinking.json")
    bike = [load(f"results/bike/{name}.json") for name in ("standard", "thinking", "thinking_time")]
    house = {split: {name: load(f"results/house_{split}/{name}.json") for name in ("standard", "thinking")}
             for split in ("random", "future")}
    observations = {"aps_official": {"standard": aps_off, "thinking": aps_on},
                    "aps_random_42": {name: load(f"results/aps/{name}.json") for name in ("standard", "thinking")},
                    "bike_2011_2012": {row["model"]: row for row in bike},
                    "house_sales": house}
    Path("observations.json").write_text(json.dumps(observations, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    colors = {"standard": "#245f9f", "thinking": "#e66a21", "thinking_time": "#8a4db3"}
    def bars(ax, names, values, title, xlabel, lower=0, fmt="{:.1f}"):
        colored = [colors[name] for name in names]
        rectangles = ax.barh([name.replace("_", " ").title() for name in names], values,
                             color=colored, height=0.55)
        ax.invert_yaxis()
        ax.set_xlim(lower, max(values) + (max(values) - lower) * 0.2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.bar_label(rectangles, labels=[fmt.format(value) for value in values], padding=4)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

    bars(axes[0, 0], ["standard", "thinking"],
         [aps_off["uci_cost_units"], aps_on["uci_cost_units"]],
         "Truck APS: published cost", "Cost units ↓ · zoomed axis", lower=6200, fmt="{:,.0f}")
    bars(axes[0, 1], ["standard", "thinking"],
         [r["fit_seconds"] + r["predict_seconds"] for r in (aps_off, aps_on)],
         "Truck APS: compute", "Wall time (s) ↓ · 33k vs 314k API credits")
    bars(axes[1, 0], [r["model"] for r in bike], [r["rmse"] for r in bike],
         "Bike demand: future-year error", "Hourly count RMSE ↓ · zoomed axis", lower=150)
    bars(axes[1, 1], [r["model"] for r in bike],
         [r["fit_seconds"] + r["predict_seconds"] for r in bike],
         "Bike demand: compute", "Wall time (s) ↓ · 12k vs ~98k API credits")
    fig.suptitle("The Thinking switch: quality gain versus compute", fontsize=15)
    fig.savefig("decision_tradeoff.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, split in zip(axes, ("random", "future")):
        off, on = house[split]["standard"], house[split]["thinking"]
        bars(ax, ["standard", "thinking"], [off["rmse_usd"], on["rmse_usd"]],
             f"House sales: {split} holdout", "Sale-price RMSE ($) ↓ · zoomed axis",
             lower=100_000, fmt="${:,.0f}")
        ax.text(0.02, 0.04, f"Time: {off['fit_seconds'] + off['predict_seconds']:.1f}s → "
                f"{on['fit_seconds'] + on['predict_seconds']:.1f}s · Credits: "
                f"{off['api_credits']:,.0f} → {on['api_credits']:,.0f}",
                transform=ax.transAxes, fontsize=8)
    fig.suptitle("The split can reverse the Thinking decision", fontsize=14)
    fig.savefig("house_split.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
