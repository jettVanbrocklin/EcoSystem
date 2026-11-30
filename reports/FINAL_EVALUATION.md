# Frozen final evaluation - Step 11

The [final protocol](./FINAL_EVALUATION_PROTOCOL.json) was saved before test evaluation. Four fresh complete pipelines were fitted on all 2,000 provided training records and frozen before loading the 500-record test table: the selected full-feature unweighted depth-6 Gini tree with minimum five rows per leaf (seed 42), hard-majority and prior-probability references, and the original unweighted C=1 logistic reference. The logistic reference is a declared comparison, not a new selection candidate. No settings, thresholds, features, weights, or calibration were changed from test observations.

[The frozen manifest](./final_model_manifest.json) records complete parameters, transformed names, preprocessing state, class/probability mapping, package versions, source/code/development hashes, freeze time, artifact hashes, and reload verification. Numeric imputation/scaling and categorical imputation/encoding were learned from training only. Existing development models and memberships are preserved.

## Final test metrics

| Frozen model | Macro F1 (95% bootstrap interval) | Accuracy (95% bootstrap interval) | Balanced accuracy | Log loss |
| --- | --- | --- | ---: | ---: |
| selected | 0.5853 [0.5333, 0.6342] | 0.6180 [0.5760, 0.6600] | 0.5845 | 1.7668 |
| majority | 0.2138 [0.1998, 0.2269] | 0.4720 [0.4280, 0.5160] | 0.3333 | 19.0310 |
| prior_probability | 0.2138 [0.1998, 0.2269] | 0.4720 [0.4280, 0.5160] | 0.3333 | 0.9573 |
| logistic_reference | 0.4634 [0.4107, 0.5121] | 0.5600 [0.5140, 0.6000] | 0.4559 | 0.8223 |

Intervals use 2,000 ordinary row-bootstrap resamples of the fixed test predictions with seed 42; the same sampled row indices are used for every model. They are 95% percentile intervals conditional on these fitted pipelines and this synthetic sample. They omit training/model-selection uncertainty, do not establish real-plant performance, and are not a model-selection rule. Overlapping intervals alone are not a formal test of a paired difference.

## Per-class performance

| Model | Class | Precision | Recall | F1 | Support |
| --- | --- | ---: | ---: | ---: | ---: |
| selected | healthy | 0.4815 | 0.4906 | 0.4860 | 53 |
| selected | moderate_stress | 0.5932 | 0.6610 | 0.6253 | 236 |
| selected | high_stress | 0.6940 | 0.6019 | 0.6447 | 211 |
| majority | healthy | 0.0000 | 0.0000 | 0.0000 | 53 |
| majority | moderate_stress | 0.4720 | 1.0000 | 0.6413 | 236 |
| majority | high_stress | 0.0000 | 0.0000 | 0.0000 | 211 |
| prior_probability | healthy | 0.0000 | 0.0000 | 0.0000 | 53 |
| prior_probability | moderate_stress | 0.4720 | 1.0000 | 0.6413 | 236 |
| prior_probability | high_stress | 0.0000 | 0.0000 | 0.0000 | 211 |
| logistic_reference | healthy | 0.3333 | 0.1509 | 0.2078 | 53 |
| logistic_reference | moderate_stress | 0.5373 | 0.6102 | 0.5714 | 236 |
| logistic_reference | high_stress | 0.6154 | 0.6066 | 0.6110 | 211 |

The selected model calls 82 high-stress records moderate and 54 moderate records high; 2 high and 26 moderate records are called healthy. It flags 27 healthy records as stressed. These errors illustrate missed severity and false alarms; no agronomic cost policy is inferred. Undefined precision/F1 uses zero_division=0, and macro F1 includes all three classes.

![Final confusion matrices](./figures/final_confusions.png)

Rows are true labels and columns predictions in the fixed healthy/moderate/high order. Constant baselines expose class-imbalance effects; aggregate accuracy must be read with minority recall.

## Probability reliability

![Per-class reliability](./figures/final_reliability.png)

Each panel uses one-vs-rest outcomes and ten predeclared equal-width bins on [0,1]. The final bin includes 1; empty bins are omitted. Counts annotate plotted points. Wilson 95% bars describe uncertainty in observed bin frequencies, conditional on bin membership; they are not simultaneous bands or intervals on the mean predicted probability. Small bins and rare healthy outcomes make estimates unstable. No calibrator was fitted on test labels.

| Model | Class | One-vs-rest Brier score | Binned ECE | Nonempty bins below 20 records |
| --- | --- | ---: | ---: | ---: |
| selected | healthy | 0.0748 | 0.0326 | 1 |
| selected | moderate_stress | 0.2387 | 0.1131 | 4 |
| selected | high_stress | 0.2005 | 0.1014 | 2 |
| majority | healthy | 0.1060 | 0.1060 | 0 |
| majority | moderate_stress | 0.5280 | 0.5280 | 0 |
| majority | high_stress | 0.4220 | 0.4220 | 0 |
| prior_probability | healthy | 0.0950 | 0.0140 | 0 |
| prior_probability | moderate_stress | 0.2493 | 0.0075 | 0 |
| prior_probability | high_stress | 0.2440 | 0.0065 | 0 |
| logistic_reference | healthy | 0.0846 | 0.0441 | 5 |
| logistic_reference | moderate_stress | 0.2451 | 0.0994 | 1 |
| logistic_reference | high_stress | 0.1986 | 0.0665 | 1 |

Brier scores and ECE are descriptive supporting diagnostics, not selection criteria. ECE depends on the chosen bins. Reliability departures must be read with their counts and uncertainty.

- selected: 14 test rows have zero probability on their true class; log loss clips probabilities at float64 epsilon (2.22e-16).
- majority: 264 test rows have zero probability on their true class; log loss clips probabilities at float64 epsilon (2.22e-16).
- prior_probability: 0 test rows have zero probability on their true class; log loss clips probabilities at float64 epsilon (2.22e-16).
- logistic_reference: 0 test rows have zero probability on their true class; log loss clips probabilities at float64 epsilon (2.22e-16).

The hard-majority log loss is dominated by its impossible-label predictions. The prior reference supplies more useful constant probabilities. Tree leaf probabilities can also be overconfident; classification scores do not imply calibrated risks.

## Class balance and distribution diagnostics

These observations were computed after freezing and predicting; they did not inform any model changes. Numeric summaries (missingness, mean, sample SD, range), categorical counts/proportions and unseen categories are saved in [the complete results](./final_evaluation.json).

| Class | Training n / proportion | Test n / proportion |
| --- | --- | --- |
| healthy | 240 / 12.00% | 53 / 10.60% |
| moderate_stress | 929 / 46.45% | 236 / 47.20% |
| high_stress | 831 / 41.55% | 211 / 42.20% |

![Numeric distribution shifts](./figures/final_distribution_shift.png)

Mean differences are scaled by the training sample SD, not by an uncertainty standard error. They are descriptive and do not establish distribution equivalence or future representativeness. Matching means can conceal shape or conditional-label differences.

| Context predictor | Total variation in category proportions | Unseen test categories |
| --- | ---: | --- |
| plant_type | 0.0445 | none |
| habitat | 0.0300 | none |
| season | 0.0405 | none |

## One-time evaluation and reproduction

[The start marker](./final_evaluation_started.json) binds the first test access to the frozen manifest. [The observation checkpoint](./final_evaluation_observations.json) binds fixed predictions and distribution summaries to that run. [Saved per-record predictions](./final_test_predictions.csv) are sufficient for metrics, calibration summaries, bootstrap intervals, and confusion matrices. [The CSV](./final_evaluation.csv) summarizes aggregate metrics. Later runs regenerate reports from this saved evidence without refitting, test loading, or new inference; an incomplete marked evaluation without a checkpoint refuses to restart silently.

Run `python -m src.final_evaluation` from the documented environment. [The final notebook](../notebooks/03_final_evaluation.ipynb) replays saved evidence in a fresh kernel with data loading, fitting, network connections, and inference blocked. Frozen artifacts remain under [models/](../models/). Step 12 will add the local inference entry point; Step 13 will finish interpretation and reproducibility.

This is an educational experiment on deterministic synthetic data. Held-out performance measures this synthetic task; no causal biological claims, real-plant diagnosis, or deployment validity follow. Reusing this test set to tune a revised model would invalidate its independence. Lecture Section 6.8.1 governs this boundary.
