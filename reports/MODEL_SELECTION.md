# Model selection — Step 9

The [protocol](./SELECTION_PROTOCOL.json) was saved before searching. The bounded search fits 22 candidates: two dummy references, four logistic C values and six tree structures, with unweighted/balanced variants of every learned model. Five shared stratified folds (seed 42) inside the 1,600 development-training rows produce the primary selection scores. Each fit learns its own complete preprocessing pipeline. All 22 candidates also receive a fixed 400-row validation check, with no search expansion.

CV is adopted upfront because the initial comparison is based on one split with only 48 healthy validation records. Fold standard deviations describe variability across overlapping fits, not confidence intervals. Validation is reused development evidence and can be optimistic. Step 10 will assess split sensitivity explicitly.

## Selection

Selected **tree_d6_leaf5_none**, with mean CV macro F1 **0.6060** (fold SD 0.0132). Candidates within 0.005 of the global best are ranked by the protocol's simplicity order, then mean CV log loss and declared order. The eligible set is: tree_d6_leaf1_none, tree_d6_leaf5_none.

| Candidate | CV macro F1 | Fold SD | CV log loss | Validation macro F1 | Validation accuracy | Validation log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| most_frequent | 0.2114 | 0.0005 | 19.3059 | 0.2116 | 0.4650 | 19.2834 |
| prior | 0.2114 | 0.0005 | 0.9756 | 0.2116 | 0.4650 | 0.9755 |
| logistic_C0.01_none | 0.4201 | 0.0101 | 0.8314 | 0.4140 | 0.5825 | 0.8256 |
| logistic_C0.01_balanced | 0.4890 | 0.0081 | 0.9152 | 0.5250 | 0.5450 | 0.9098 |
| logistic_C0.1_none | 0.4857 | 0.0221 | 0.8160 | 0.5152 | 0.5950 | 0.8151 |
| logistic_C0.1_balanced | 0.5009 | 0.0070 | 0.9042 | 0.5311 | 0.5475 | 0.9040 |
| logistic_C1_none | 0.5046 | 0.0337 | 0.8215 | 0.5327 | 0.6000 | 0.8177 |
| logistic_C1_balanced | 0.5039 | 0.0122 | 0.9104 | 0.5256 | 0.5425 | 0.9079 |
| logistic_C10_none | 0.5048 | 0.0324 | 0.8234 | 0.5289 | 0.5975 | 0.8182 |
| logistic_C10_balanced | 0.5049 | 0.0131 | 0.9119 | 0.5238 | 0.5400 | 0.9084 |
| tree_d2_leaf1_none | 0.4044 | 0.0186 | 0.9646 | 0.4176 | 0.5900 | 0.8751 |
| tree_d2_leaf1_balanced | 0.4593 | 0.0156 | 1.0265 | 0.4273 | 0.4525 | 0.9722 |
| tree_d2_leaf5_none | 0.4044 | 0.0186 | 0.9646 | 0.4176 | 0.5900 | 0.8751 |
| tree_d2_leaf5_balanced | 0.4593 | 0.0156 | 1.0265 | 0.4273 | 0.4525 | 0.9722 |
| tree_d4_leaf1_none | 0.4562 | 0.0575 | 1.2456 | 0.4388 | 0.6200 | 0.8009 |
| tree_d4_leaf1_balanced | 0.5405 | 0.0336 | 1.1546 | 0.5463 | 0.5625 | 1.2103 |
| tree_d4_leaf5_none | 0.4562 | 0.0575 | 1.2425 | 0.4496 | 0.6350 | 0.8646 |
| tree_d4_leaf5_balanced | 0.5405 | 0.0336 | 1.1944 | 0.5463 | 0.5625 | 1.2103 |
| tree_d6_leaf1_none | 0.6043 | 0.0116 | 2.3396 | 0.6286 | 0.6475 | 2.7990 |
| tree_d6_leaf1_balanced | 0.5722 | 0.0391 | 2.5607 | 0.5803 | 0.5925 | 2.9015 |
| tree_d6_leaf5_none | 0.6060 | 0.0132 | 2.0991 | 0.6369 | 0.6625 | 2.0644 |
| tree_d6_leaf5_balanced | 0.5776 | 0.0305 | 2.2691 | 0.5761 | 0.5875 | 2.2194 |

Balanced weights are estimated separately from each fitting partition. Compare matched rows above to see the tradeoff between equal-class F1 and probability log loss. Class weighting changes the fitted objective and probability distribution; these probabilities have no calibration guarantee. No custom decision threshold was introduced.

## Selected model's validation behavior

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| healthy | 0.5185 | 0.5833 | 0.5490 | 48 |
| moderate_stress | 0.6541 | 0.6505 | 0.6523 | 186 |
| high_stress | 0.7205 | 0.6988 | 0.7095 | 166 |

Validation log loss is 2.0644, compared with 0.8177 for the original C=1 logistic model. The selected tree assigns zero probability to the true label for 16 validation rows; log loss clips these at float64 epsilon. Leaf probabilities are therefore overconfident on some mistakes. Macro F1 remains the declared primary metric, and no calibration search was added after seeing these results.

Weighting improves the depth-4 tree's mean CV macro F1 from 0.4562 to about 0.5405, but reduces the depth-6, five-row-leaf tree from 0.6060 to 0.5776. For logistic C=0.01 it improves macro F1 from 0.4201 to 0.4890 while worsening probability log loss. The winning tree is unweighted; weighting is not uniformly beneficial. The leaf-size-1 and leaf-size-5 unweighted depth-6 trees are both within tolerance; the larger minimum leaf wins on declared simplicity.

Selected train macro F1: 0.7041; validation macro F1: 0.6369. The model remains imperfect; the search produced no perfect validation classifier. The score label and record ID remain excluded, and only the declared predictor allowlist enters the fitted pipeline. Prior leakage/duplicate audits still apply. Synthetic deterministic labeling does not imply real-world diagnostic validity.

## Frozen development configuration

Estimator parameters: `{"ccp_alpha": 0.0, "class_weight": null, "criterion": "gini", "max_depth": 6, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 5, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "monotonic_cst": null, "random_state": 42, "splitter": "best"}`.

Predictors: `air_humidity_pct`, `soil_humidity_pct`, `ethylene_ppm`, `co2_ppm`, `o2_ppm`, `ldr_on_plant`, `leaf_color_index`, `temperature_c`, `plant_type`, `habitat`, `season`.

Preprocessing: numeric median imputation and standardization; categorical most-frequent imputation and one-hot encoding with unknown categories ignored. All 27 transformed names, fitted state, fixed class order, fold memberships, fold-level metrics/warnings, source hashes, protocol hash, and package versions are in [the full summary](./model_selection.json). [The CSV](./model_selection.csv) provides aggregate scores. Fit convergence warnings cause failure; other fit warnings are recorded.

[The saved development pipeline](../models/selected_development_pipeline.joblib) fits 1,600 rows and reproduces validation probabilities after reload. It is separate from the Step 7 candidates, which remain byte-identical. [Selected validation predictions](../data/processed/selected_validation_predictions.csv) are local generated outputs. Source and membership hashes are unchanged. Test-file bytes were hash-verified, but the test table was never loaded or evaluated.

Run `python -m src.select_model` in the documented environment to reproduce. Next: Step 10 development robustness, then Step 11 refit on all 2,000 training records and evaluate the reserved test once. The selected development model is not the all-training final artifact.

Course connections: lecture Section 6.8 and Assignment 3 Q4–Q5 explain validation selection and selection optimism; Assignment 2 Q9–Q11 motivates regularization and conditioning.
