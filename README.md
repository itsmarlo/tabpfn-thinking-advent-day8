# The Thinking Switch: when does TabPFN-4 earn its extra compute?

[Try the calculator](https://itsmarlo.github.io/tabpfn-thinking-advent-day8/) · [Watch the two-minute silent walkthrough](https://itsmarlo.github.io/tabpfn-thinking-advent-day8/#film) · [Read the evidence](DECISION.md) · [Day 8 challenge](https://platform.priorlabs.ai/advent/day/8)

Marzipan has 800 inspection slots for 16,000 trucks. Should she spend 280,591 extra API credits on Thinking? **Both models catch 372 of 375 failures.** Thinking improves log-loss by 1.5%, yet catches no more failures at any of the three measured capacities.

For handwritten digits, Thinking makes **two fewer errors across three runs**. The calculator shows what each avoided error would have to be worth. Try changing the budget from 30,000 to 50,000 credits. These are illustrative budgets. The measured gain is small and needs independent validation.

## Replay without an API token

Open `docs/index.html` locally or run `python3 switch.py` from the repository. Both use recorded results. Run `python3 switch.py --export` to refresh the calculator from [observations.json](observations.json) and [metrics.csv](metrics.csv). The silent film presents the original measurements.

![Operational quality versus compute](decision_tradeoff.png)

The result is deliberately conditional. On the truck test, Thinking improves log-loss slightly but catches **no additional failures** when inspection capacity is fixed at 5%. On bike demand, standard TabPFN-4 is both faster and more accurate. On house sales, an apparent random-split gain disappears on later sales. The practical rule is to flip Thinking on only after a deployment-like validation set shows a decision gain worth its compute cost. [Full measurements and caveats →](DECISION.md)

## Small-data screen

Does TabPFN-4 Thinking improve held-out predictions enough to justify its extra fit time and API tokens? This experiment compares the **same TabPFN-4 family**, data split, features, and scoring metric with Thinking off and on. It uses three public datasets bundled with scikit-learn:

| Dataset | Rows | Features | Task | Primary metric |
| --- | ---: | ---: | --- | --- |
| Breast cancer Wisconsin | 569 | 30 | Binary classification | ROC AUC |
| Handwritten digits | 1,797 | 64 | Multiclass classification | Accuracy |
| Diabetes progression | 442 | 10 | Regression | RMSE |

These are deliberately small datasets with different tasks and feature counts. The breast cancer example is **research data**, not a clinical decision system. Any gain on this benchmark cannot establish clinical utility. Thinking may perform better on large, grouped, or temporal data; see the [official guidance](https://docs.priorlabs.ai/capabilities/thinking-mode).

Each pair uses a 75/25 split (`random_state=42` by default), stratified for classification. `micro` Thinking limits fitting to at most five minutes; the actual elapsed time can be longer due to upload and queueing. Accuracy, balanced accuracy, or RMSE and full fit/prediction wall times are saved. The binary case also measures ROC AUC from predicted probabilities. The script records the change in API credits reported before and after each run; this can include other account activity during a run, so check it against the [Prior Labs usage meter](https://docs.priorlabs.ai/api/metering). Standard predictions and Thinking fits draw from the same token budget. The snapshots remain in ignored `results/` and should be reviewed before publishing.

## Rerun the experiments with API credits

Use Python 3.11–3.13 and a Prior Labs API token. Never commit the token. The operational experiments use public [OpenML 41138](https://www.openml.org/d/41138), [OpenML 42712](https://www.openml.org/d/42712) and [OpenML 42731](https://www.openml.org/d/42731), cached under ignored `results/`.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export TABPFN_TOKEN='your-token'
python benchmark.py --seeds 42 43 44
python report.py
python aps_experiment.py --split official --effort micro
python aps_experiment.py --split random --seed 42 --output results/aps
python bike_experiment.py
python house_experiment.py --split random
python house_experiment.py --split future
python decision_figure.py
python switch.py --export
```

Use a fresh results directory when changing effort levels to avoid mixing cached runs.

Results are written to `results/metrics.csv`, `results/pareto.png`, split indices, and per-operation usage snapshots. `report.py` turns completed pairs into a short table and takeaway in `RESULTS.md` and copies the sanitized `metrics.csv` and `pareto.png` to the project root for publication. The CSV is updated after each successful run, so an interrupted experiment retains completed measurements. If the client changes its usage-summary wording, `api_credits` is blank and the snapshots can be used to calculate the delta manually. The results directory is excluded from Git because usage responses can contain account details.

## How to interpret

For each dataset, compare the primary metric with the paired standard run. Higher ROC AUC and accuracy are better; lower RMSE is better. Compare total wall time (`fit_seconds + predict_seconds`) and token usage for the same pair. A practical decision rule is: use Thinking only if the measured quality gain on a representative validation set exceeds the compute budget justified by the application. If a pair shows no improvement, leave it off for that case. These three datasets are a starting map, not a general rule for every task.

See [small-data results](RESULTS.md) and the [operational decision study](DECISION.md). The [model selection documentation](https://docs.priorlabs.ai/models/selecting-model-version) specifies `create_default_for_version("v4")` for standard TabPFN-4 and `model_path="v4_default", thinking_mode=True` for Thinking.
