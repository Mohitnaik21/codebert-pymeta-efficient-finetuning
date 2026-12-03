# Results

All values below come from the finalized, checksum-verified analysis. The public CSVs in `results/` hold individual runs and class counts; `scripts/verify_public_results.py` checks their basic scientific contract.

## Tuning: validation only, one seed

| Mode | 1e-5 | 2e-5 | 5e-5 | 1e-4 | 2e-4 | 4e-4 | Selected rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0.198561 | **0.268445** | 0.081200 | 0.097381 | 0.041413 | 0.041413 | 2e-5 |
| Last4 | 0.126872 | 0.189847 | **0.240343** | 0.213886 | 0.186585 | 0.057075 | 5e-5 |
| Last2 | 0.097486 | 0.168646 | 0.219570 | 0.218063 | **0.222774** | 0.159712 | 2e-4 |

These are best validation macro F1 scores from one tuning seed, not held-out test results. Five runs ended with finite training losses and single-class final validation predictions: four Full rates and Last4 at 4e-4. This is prediction collapse, not nonfinite divergence; the evidence does not isolate its cause.

![Tuning sensitivity](../figures/learning_rate_sensitivity.svg)

## Confirmation and protected held-out evaluation

| Mode | Seed 20261124 | Seed 20261125 | Seed 20261126 | Mean ± sample SD | Mean accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 0.336592 | 0.311222 | 0.320896 | **0.322903 ± 0.012804** | 0.588159 |
| Last4 | 0.287186 | 0.307213 | 0.285163 | 0.293187 ± 0.012189 | 0.488358 |
| Last2 | 0.267060 | 0.222701 | 0.256517 | 0.248759 ± 0.023174 | 0.466447 |

The training-majority baseline predicts No Error for every test example: macro F1 **0.040209**, accuracy **0.391716**. The mean same-seed macro F1 difference was Full minus Last4 **0.029716** and Full minus Last2 **0.074144**. These are descriptive differences from three paired seeds, not an equivalence or population significance result.

![Confirmation learning curves](../figures/validation_learning_curves.svg)

## Training cost at the fixed update budget

| Mode | Trainable parameters | Mean compute/update | Mean committed history | Peak allocated / reserved memory |
| --- | ---: | ---: | ---: | ---: |
| Full | 124,656,398 | 0.648 s | 94.5 min | 4.43 / 5.35 GiB |
| Last4 | 28,952,846 | 0.353 s | 64.4 min | 1.70 / 2.04 GiB |
| Last2 | 14,777,102 | 0.282 s | 56.9 min | 1.13 / 1.33 GiB |

The percentages in the finalized report are means of within-seed reductions versus Full: Last4 used 61.64% less peak allocated memory and 45.44% less synchronized compute per update. These are training measurements on A40 hardware. Checkpoint and validation durations are already included in committed-history elapsed time and must not be added again.

![Fixed-budget duration](../figures/fixed_budget_duration.svg)

## Matched validation targets

| Target | Full | Last4 | Last2 |
| --- | --- | --- | --- |
| 0.20 | 3/3 reached; median 30.66 min | 3/3; median 29.74 min | 2/3; median among reaching seeds 46.48 min |
| 0.30 | 3/3; median 64.10 min | 0/3 | 0/3 |
| 0.40 | 0/3 | 0/3 | 0/3 |
| 0.50 | 0/3 | 0/3 | 0/3 |

Last4 required about 50% more updates on average than Full to reach 0.20. Its time was lower in two paired seeds and higher in the third. Medians among reaching seeds do not describe unconditional expected attainment time. The individual times and unreached outcomes are in `results/confirmation/targets.csv`.

![Time to target](../figures/time_to_target.svg)

## Class-level interpretation

The held-out set is imbalanced and several error categories have low support. Granular class-count tables and confusion cells are retained in the private research evidence rather than redistributed here. The reported fixed-14-class macro F1 includes every category, including those with zero precision or recall.

