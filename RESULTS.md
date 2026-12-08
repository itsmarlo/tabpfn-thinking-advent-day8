# TabPFN-4 Thinking: measured trade-off

Three paired 75/25 splits (seeds 42–44) of each dataset. Values below are means. Wall time includes API upload, queueing, fit, and prediction. The binary task calls both `predict` and `predict_proba` in each mode.

| Dataset | Primary metric | Standard | Thinking | Mean improvement | Time off / on (s) | API credits off / on | Thinking wins |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| breast_cancer | roc_auc | 0.99413 | 0.99455 | +0.042% | 2.2 / 22.6 | 24000 / 31766 | 3/3 |
| diabetes | rmse | 52.12278 | 52.09423 | +0.055% | 1.4 / 18.7 | 12000 / 20849 | 1/3 |
| digits | accuracy | 0.99778 | 0.99926 | +0.148% | 1.5 / 63.6 | 12000 / 41125 | 2/3 |

![Quality versus compute across paired splits](pareto.png)

## Individual splits

| Dataset | Seed | Primary metric | Standard | Thinking | Improvement | Time off / on (s) | API credits off / on |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| breast_cancer | 42 | roc_auc | 0.998 | 0.999 | +0.02% | 2.8 / 26.7 | 24000 / 31766 |
| breast_cancer | 43 | roc_auc | 0.986 | 0.986 | +0.02% | 2.0 / 26.1 | 24000 / 31766 |
| breast_cancer | 44 | roc_auc | 0.998 | 0.999 | +0.08% | 1.8 / 15.1 | 24000 / 31766 |
| diabetes | 42 | rmse | 51.018 | 51.167 | -0.29% | 1.5 / 21.2 | 12000 / 20849 |
| diabetes | 43 | rmse | 53.386 | 53.071 | +0.59% | 1.5 / 13.4 | 12000 / 20849 |
| diabetes | 44 | rmse | 51.965 | 52.044 | -0.15% | 1.1 / 21.6 | 12000 / 20849 |
| digits | 42 | accuracy | 0.996 | 0.998 | +0.22% | 1.4 / 43.7 | 12000 / 40326 |
| digits | 43 | accuracy | 1.000 | 1.000 | +0.00% | 1.5 / 73.9 | 12000 / 42946 |
| digits | 44 | accuracy | 0.998 | 1.000 | +0.22% | 1.7 / 73.1 | 12000 / 40103 |

## Practical takeaway

Thinking produced small mean gains on these small datasets, but the per-split results include ties and losses. The standard model is already near the accuracy ceiling for digits and breast cancer. A practical rule is to pay for Thinking only after a representative validation set shows a gain large enough to justify the extra fit time and credits. These three datasets and three splits do not establish a universal threshold; larger, grouped, or temporal tasks need separate tests.

The breast cancer dataset is a research benchmark. These scores do not establish clinical usefulness or safety.
