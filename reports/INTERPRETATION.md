# Interpretation and limitations - Step 13

The selected tree is interpreted using two complementary measures: raw-column permutation on the original development validation partition, using the saved development model that never fitted those rows; and training-derived Gini importance from the frozen final tree, aggregating one-hot columns back to their context field. Test rows, test labels, and test predictions are not used. This post-fit analysis does not select features or revise the model.

![Feature importance](./figures/feature_importance.png)

Permutation points show average macro-F1 decreases over ten seed-42 shuffles, with sample SD across shuffles. The bars are variability across random permutations, not confidence intervals or independent replications. The two panels use different models and data scopes: agreement is descriptive, while differences can reflect refitting and training-versus-validation effects.

| Predictor | Development permutation F1 decrease | Shuffle SD | Final-tree Gini fraction |
| --- | ---: | ---: | ---: |
| ethylene_ppm | 0.1072 | 0.0134 | 0.1412 |
| o2_ppm | 0.0957 | 0.0141 | 0.0912 |
| soil_humidity_pct | 0.0888 | 0.0100 | 0.2395 |
| leaf_color_index | 0.0839 | 0.0310 | 0.2422 |
| temperature_c | 0.0669 | 0.0211 | 0.1657 |
| plant_type | 0.0224 | 0.0071 | 0.0966 |
| air_humidity_pct | 0.0032 | 0.0020 | 0.0113 |
| habitat | 0.0019 | 0.0027 | 0.0031 |
| co2_ppm | 0.0000 | 0.0000 | 0.0041 |
| ldr_on_plant | 0.0000 | 0.0000 | 0.0051 |
| season | 0.0000 | 0.0000 | 0.0000 |

The largest development permutation decreases belong to ethylene_ppm, o2_ppm, soil_humidity_pct. A small or negative decrease means the feature contributes little marginal skill for this fitted model under these shuffles; it does not prove biological irrelevance. Removing a feature and refitting is a different experiment (the existing numeric-only robustness comparison covers one such ablation).

Gini importance measures how much training impurity reduction the fitted splits allocate to a field. It can favor continuous/high-cardinality variables and is not a held-out effect estimate. Correlated or redundant predictors can share predictive information, reducing marginal permutation effects and changing which tree splits receive credit. One-hot context contributions are summed rather than treated as separate biological variables.

For the logistic reference, a coefficient describes a class logit change with other transformed predictors fixed, relative to other class logits. Numeric coefficients refer to standardized inputs, and one-hot coefficients depend on the redundant encoding and L2 convention. Correlated predictors can exchange coefficient magnitude/sign across samples while preserving similar predictions; regularization stabilizes fitting without making individual coefficients causal. The earlier small Pearson correlations do not rule out nonlinear dependence or redundancy.

## Limits of the conclusions

- The source is synthetic and deterministic. Learning its label-generation patterns is not evidence of biological causation or validated real-plant diagnosis.
- health_score is a separate label whose observed ranges determine the class. It and health_class/record_id are excluded from every model input. Good score-derived predictions would be leakage rather than a sensor classifier.
- Only 2,000 training and 500 test records are provided. Healthy test support is 53, many development subgroups have very few healthy cases, and detailed reliability estimates are unstable. Bootstrap intervals condition on fixed predictions and omit model-selection/fitting uncertainty.
- No persistent individual-plant ID or measurement timestamp establishes independent plants, temporal generalization, or repeated-measure separation. Random splits do not validate new farms, sensor hardware, future seasons, or unseen species.
- Units/calibration of some simulated gas readings are uncertain; preserving values avoids inventing a physical conversion. Real sensor drift, missingness, measurement errors, and distribution changes require separate study.
- Environmental/context fields omit pests, diseases, root damage, visual symptoms, and other potential causes of poor health. Labels are not independent field diagnoses.
- The tree gives overconfident/zero probabilities on some mistakes. Neither the inference example nor normalized probabilities establishes calibrated agronomic risk or a validated intervention policy.
- Independent, realistically sampled and independently labeled plant observations, sensor validation, and external prospective evaluation are required before real-world diagnostic claims. Any revised model needs a newly justified evaluation protocol; the final test set must not become a tuning set.

[Complete importance values](./interpretation.json), [CSV](./feature_importance.csv), [final evaluation](./FINAL_EVALUATION.md), and [development robustness](./ROBUSTNESS.md) retain the numerical evidence. Reproduce with `python -m src.interpret_model`. The frozen models/settings and final evidence remain unchanged.
