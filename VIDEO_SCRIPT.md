# Three-minute explainer: The Thinking Switch

This script accompanies [DECISION.md](DECISION.md). Numbers are from the committed [observations](observations.json). Read at a normal pace; the scenes total about three minutes.

## 0:00–0:25 — The question

“Marzipan has a compute budget. TabPFN-4 Thinking can spend more time fitting, but should she turn it on for every prediction? We tested the decision, not just the leaderboard score. Our rule is simple: spend the extra compute only when a held-out test shows a useful gain for the action you will actually take.”

**Show:** title and the standard/Thinking switch.

## 0:25–1:15 — Trucks

“First, Scania trucks. Their air-pressure system matters to operations, and only a small fraction of failures are related to it. We trained on the original sixty thousand trucks and held out the original sixteen thousand. At a fixed five-percent inspection budget, both standard TabPFN-4 and Thinking catch three hundred seventy-two of the three hundred seventy-five APS failures. Thinking does improve log-loss by about one and a half percent. But it catches no extra failures under that inspection limit. The dataset also publishes a cost matrix: ten units for a false alarm and five hundred for a missed failure. Thinking saves only twenty cost units by avoiding two false alarms. It takes about nineteen times as long and uses about nine times the API credits. For this inspection decision, leave the switch off.”

**Show:** APS rows in the decision figure, then the 372/375 tie.

## 1:15–1:55 — Demand over time

“Next, hourly bike demand. We train on twenty eleven and test on twenty twelve, when average demand rises sharply. Standard TabPFN-4 has an RMSE of one hundred sixty-three point six bikes. Ordinary Thinking rises to one hundred sixty-six point seven. Giving Thinking the time order helps a little, but RMSE is still one hundred sixty-six point one. Both Thinking fits take about a hundred forty seconds, compared with two seconds for standard. Here the standard model wins on quality, time, and credits. Leave the switch off.”

**Show:** bike rows in the decision figure.

## 1:55–2:40 — Why the split matters

“A random split of the truck data made Thinking look better: it caught two more failures under the same inspection budget. The original held-out set did not confirm that gain. House prices tell the same story. A random split shows a one-point-six-percent RMSE gain, but later sales show a small loss. If you choose Thinking from an easy split, you can pay for an improvement that vanishes in deployment. In a separate screen of three small public datasets, Thinking gives tiny mean gains, with ties and losses on individual splits. More compute is not a guarantee.”

**Show:** random versus official truck split, the house split chart, then the small-data chart.

## 2:40–3:00 — The rule

“So when should Marzipan flip the switch? Name the decision and its cost first. Hold out future time periods or unseen groups when deployment will face them. Compare the same TabPFN-4 family with Thinking on and off, including accuracy, wall time, and API credits. Turn it on only when the operational gain is repeatable and worth the extra compute. Otherwise, save the budget.”

**Show:** four-step rule from the report and repository URL.
