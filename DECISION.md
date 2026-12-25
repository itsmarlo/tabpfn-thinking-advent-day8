# The Thinking Switch: pay for better decisions, not just better scores

**Result:** On the original held-out Scania truck test set, `micro` Thinking improved TabPFN-4 log-loss by 1.5%, but did **not** catch any more APS failures when the fleet could inspect 5% of trucks. It took 19 times as long and used 9.4 times the API credits. On next-year bike demand, both Thinking variants were slower and less accurate. A random-split gain on house prices disappeared on later sales. The switch should remain **off** for these tested decisions at this effort level.

![Operational quality versus compute](decision_tradeoff.png)

[Try both decisions in the calculator](https://itsmarlo.github.io/tabpfn-thinking-advent-day8/) · [Watch the silent walkthrough](https://itsmarlo.github.io/tabpfn-thinking-advent-day8/#film)

## 1. Safety decision: which trucks should be inspected?

The [Scania APS dataset](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) contains 170 anonymized sensor features and a rare label for failures related to the air-pressure system. We use its original **60,000 training / 16,000 test** boundary, preserved by [OpenML 41138](https://www.openml.org/d/41138), with 375 APS failures in the untouched test set. Both models receive the same rows and features. Thinking optimizes `log_loss` with `micro` effort. We report the dataset's published cost of **10 units per false alarm and 500 per missed APS failure**, plus a fixed inspection-capacity decision. The probability threshold `10/(10+500)` is set from that cost ratio before viewing test labels; it is not tuned on the test set.

| Held-out outcome | Standard | Thinking | What changes? |
| --- | ---: | ---: | --- |
| Log-loss ↓ | 0.01420 | 0.01399 | 1.5% lower |
| Average precision ↑ | 0.95795 | 0.95759 | Slightly worse |
| Failures caught when inspecting top 5% (800 trucks) ↑ | 372 / 375 | 372 / 375 | No gain |
| False alarms / missed failures at fixed cost threshold ↓ | 277 / 7 | 275 / 7 | Two fewer false alarms |
| Published cost units ↓ | 6,270 | 6,250 | 20 units saved |
| Fit + predict wall time ↓ | 20.6 s | 393.2 s | 19.1× longer |
| API credits ↓ | 33,391 | 313,982 | 9.4× more |

At a 5% inspection budget, the extra compute catches **zero** additional failures. Under the source's cost matrix, it avoids only two false alarms. API credits and the source's cost units are different units, so these numbers alone cannot establish a monetary payoff. A break-even decision would require the fleet's actual value per cost unit and the actual price of API credits.

### Does the result depend on capacity?

| Inspection slots | Standard catches | Thinking catches | Net change |
| --- | ---: | ---: | ---: |
| 160 (1%) | 160 | 160 | 0 |
| 800 (5%) | 372 | 372 | 0 |
| 1,600 (10%) | 374 | 373 | −1 |

At 1% both models fill every slot with a true failure. At 10% standard finds one more. Equal counts can hide different individual misses. These three cuts come from the same test set and do not resolve unmeasured capacities. [Recorded counts](observations.json)

The 19.1× figure covers one fit and one prediction batch. Fitting took 8.1 versus 339.5 seconds and prediction took 12.5 versus 53.8 seconds. Reusing the fit would change the comparison.

A separate stratified random split looked more favorable: Thinking caught 339 rather than 337 of 344 failures at a 5% inspection budget, while log-loss fell from 0.01191 to 0.01177. The disagreement is why the original held-out test is the headline result. The random split should not be used to claim a reliable two-failure gain.

## 2. Temporal decision: how many bikes will be needed next year?

The [UCI Bike Sharing data](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) records hourly rental demand. We use its [OpenML 42712 variant](https://www.openml.org/d/42712): **8,645 hours from 2011** for training and **8,734 hours from 2012** for testing. The target is total hourly rentals. The feature table excludes the target and the year indicator; both models receive the same weather, calendar, and hour features plus a numeric time index. The third configuration tells Thinking to treat that index as `time_col`. This is a future-year test, not a random row split; mean demand rises from 143.8 to 234.7 bikes per hour. Actual observed weather is supplied, so this is closer to an hourly nowcast than a long-range forecast.

| Model | RMSE ↓ | MAE ↓ | Wall time ↓ | API credits ↓ |
| --- | ---: | ---: | ---: | ---: |
| Standard TabPFN-4 | 163.57 | 114.78 | 1.9 s | 12,000 |
| Thinking `micro` | 166.70 | 116.93 | 139.8 s | 98,611 |
| Thinking `micro` + `time_col` | 166.06 | 116.37 | 140.0 s | 97,630 |

Time awareness narrows the loss, but standard TabPFN-4 still dominates on this held-out year. Neither extra fit is justified by these measured errors.

## 3. House prices: a split can reverse the verdict

The [King County house sales dataset](https://www.openml.org/d/42731) has 21,613 sales. We compare a seeded random 75/25 split with a chronological split: the earliest 75% of sales for training and the latest 25% for testing. Both variants use the same available sale features and `micro` Thinking optimizes RMSE. The chronological test is a closer proxy for later sales, though it is still one county and one period.

![Random versus later-sales results](house_split.png)

| Holdout | Standard RMSE ↓ | Thinking RMSE ↓ | Standard time | Thinking time | API credits, standard → Thinking |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random rows | $105,640 | $103,931 | 3.0 s | 240.2 s | 12,000 → 174,897 |
| Later sales | $104,752 | $104,843 | 3.0 s | 242.1 s | 12,000 → 179,108 |

The 1.6% random-split RMSE gain does not carry over to later sales. The later-sales loss is small, so this is not evidence that Thinking is generally worse on homes; it is evidence that the measured random-split gain does not justify this extra compute for the tested deployment setting.

## 4. When a pilot could pay off

Imagine reading handwritten digits on parcel labels overnight. On the [digits benchmark](metrics.csv), each split tests 450 digits. Standard made 2, 0 and 1 mistakes on seeds 42–44. Thinking made 1, 0 and 0. Across the three runs, that is **two fewer errors for 87,375 extra credits and 186.1 extra seconds**.

If the extra time fits the overnight window, the observed break-even budget is **43,687.5 credits per net error avoided**. At 30,000 credits per error, keep standard. At 50,000, a pilot clears the illustrative budget. The splits overlap and the result depends on just two net errors. This is a benchmark, and parcel labels are a proposed application. Before switching, test fresh batches grouped by writer and measure actual misrouted parcels and review costs.

## Decision rule

1. Define the **decision** first: inspection capacity, missed-failure cost, or demand-planning error. Choose the matching Thinking metric.
2. Hold out data the way deployment will: the official future or external test set, a later year, or whole unseen groups. Keep the final test untouched while choosing settings.
3. Run a small validation comparison with identical features and report fit time, prediction time, and API credits. Turn Thinking on only when the operational gain is repeatable and worth the extra compute under the application's own costs.
4. If the standard model is already at the decision ceiling, or Thinking is Pareto-dominated as in the bike test, leave it off. A better probability score without more useful decisions is a reason to investigate, not an automatic reason to pay.

The [small-data screen](RESULTS.md) covers three more public datasets and three paired splits each. It shows tiny average gains and split-level ties or losses. These six datasets map several conditions; they do not prove a universal rule or clinical/safety readiness. `micro` is one effort level. More effort might change results and costs, and would need its own held-out evaluation.

## Reproduce

Install [requirements.txt](requirements.txt), set `TABPFN_TOKEN` in your environment, then run `python aps_experiment.py --split official --effort micro`, `python bike_experiment.py`, and `python house_experiment.py --split future`. To reproduce the alternate splits, run `python aps_experiment.py --split random --output results/aps` and `python house_experiment.py --split random`. The scripts download public datasets by stable OpenML ID and save measurements and private usage snapshots under ignored `results/`. Run `python decision_figure.py` to regenerate the plots and [machine-readable observations](observations.json). The token and raw account usage responses are never committed. Scania CV AB (2016) and Fanaee-T (2013) provide the first two source datasets under CC BY 4.0.
