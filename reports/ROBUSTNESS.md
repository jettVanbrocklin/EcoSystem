# Development robustness - Step 10

The [protocol](./ROBUSTNESS_PROTOCOL.json) was saved before execution. Six fresh pipeline fits evaluate the fixed Step 9 classifier on stratified 80/20 splits of the provided training data, using seeds 42, 43, and 44. The model seed remains 42. Full and numeric-only pipelines share each split; context is dropped before fitting the numeric-only transformer. Imputation, scaling, and encoding are learned from each fit partition only. No hyperparameters, thresholds, calibration, or class weights are tuned.

Seed 42 exactly reproduces saved membership, fit order, selected-model probabilities, and validation metrics. Seeds 43/44 reuse the same 2,000 source training rows in new development partitions. They can therefore include previous validation rows in fitting and are exploratory robustness evidence, not fresh independent holdouts. Saved original memberships and artifacts remain unchanged.

## Split and feature sensitivity

| Seed | Features | Validation macro F1 | Accuracy | Log loss | Healthy recall | High-stress recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 42 | full | 0.6369 | 0.6625 | 2.0644 | 0.5833 | 0.6988 |
| 42 | numeric_only | 0.6251 | 0.6475 | 2.1826 | 0.5833 | 0.6446 |
| 43 | full | 0.6182 | 0.6500 | 1.6797 | 0.5208 | 0.6687 |
| 43 | numeric_only | 0.5988 | 0.6250 | 1.6241 | 0.5208 | 0.6265 |
| 44 | full | 0.6432 | 0.6675 | 1.7505 | 0.5833 | 0.6627 |
| 44 | numeric_only | 0.6206 | 0.6350 | 2.3964 | 0.5833 | 0.6506 |

All seeds are reported. Means, sample SDs, and ranges describe three overlapping splits; they are not confidence intervals and do not identify a best seed.

- full: macro F1 mean 0.6328, sample SD 0.0130, range 0.6182-0.6432.
- numeric_only: macro F1 mean 0.6148, sample SD 0.0141, range 0.5988-0.6251.

Paired full-minus-numeric macro-F1 differences by seed: 42: +0.0118, 43: +0.0194, 44: +0.0226.
Mean paired difference is +0.0180. This ablation compares two refitted trees; it is not a causal effect or a permutation-importance estimate. Numeric-only performance shows how much of this fixed model's skill survives removal of context. Similar performance supports a sensor-driven explanation; a large full-model gain would suggest important context contribution. Three splits cannot establish a universal dominance claim.

![Paired split robustness](./figures/robustness.png)

Macro F1 varies with split membership while log loss can remain poor because tree leaves assign overconfident or zero probabilities. Comparing the two panels prevents aggregate class performance from hiding probability-quality limitations.

## Original-validation subgroups

Only the original 400-record seed-42 validation partition is used for subgroup reporting. Metrics always include all three classes; absent classes receive zero F1 under the established convention. A flag is raised for group size below 30, any class support below 10, or an absent class. These are descriptive caution thresholds, not significance tests. Each grouping separately partitions the validation rows; plant-type and habitat rows must not be added together.

| Features | Grouping | Group | n | Healthy / moderate / high support | Macro F1 | High recall | Flags |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| full | plant_type | aloe_vera | 65 | 11 / 30 / 24 | 0.5816 | 0.5417 | none |
| full | plant_type | basil | 49 | 3 / 19 / 27 | 0.6921 | 0.8889 | small_class_support |
| full | plant_type | lettuce | 53 | 3 / 24 / 26 | 0.7150 | 0.8077 | small_class_support |
| full | plant_type | mint | 46 | 16 / 15 / 15 | 0.6030 | 0.8667 | none |
| full | plant_type | pothos | 49 | 4 / 29 / 16 | 0.6792 | 0.6875 | small_class_support |
| full | plant_type | rose | 49 | 6 / 24 / 19 | 0.6144 | 0.6842 | small_class_support |
| full | plant_type | snake_plant | 49 | 3 / 25 / 21 | 0.4646 | 0.5238 | small_class_support |
| full | plant_type | tomato | 40 | 2 / 20 / 18 | 0.6429 | 0.5556 | small_class_support |
| full | habitat | arid_garden | 36 | 6 / 18 / 12 | 0.5657 | 0.6667 | small_class_support |
| full | habitat | garden | 69 | 8 / 32 / 29 | 0.5628 | 0.7241 | small_class_support |
| full | habitat | greenhouse | 111 | 13 / 51 / 47 | 0.7082 | 0.7234 | none |
| full | habitat | hydroponic | 22 | 2 / 8 / 12 | 0.7720 | 0.9167 | small_group, small_class_support |
| full | habitat | indoor | 117 | 16 / 48 / 53 | 0.5943 | 0.5849 | none |
| full | habitat | shade_house | 45 | 3 / 29 / 13 | 0.6410 | 0.8462 | small_class_support |
| numeric_only | plant_type | aloe_vera | 65 | 11 / 30 / 24 | 0.5504 | 0.3333 | none |
| numeric_only | plant_type | basil | 49 | 3 / 19 / 27 | 0.6782 | 0.8519 | small_class_support |
| numeric_only | plant_type | lettuce | 53 | 3 / 24 / 26 | 0.6887 | 0.7308 | small_class_support |
| numeric_only | plant_type | mint | 46 | 16 / 15 / 15 | 0.5619 | 0.8000 | none |
| numeric_only | plant_type | pothos | 49 | 4 / 29 / 16 | 0.6939 | 0.6875 | small_class_support |
| numeric_only | plant_type | rose | 49 | 6 / 24 / 19 | 0.6302 | 0.6842 | small_class_support |
| numeric_only | plant_type | snake_plant | 49 | 3 / 25 / 21 | 0.4354 | 0.5238 | small_class_support |
| numeric_only | plant_type | tomato | 40 | 2 / 20 / 18 | 0.6429 | 0.5556 | small_class_support |
| numeric_only | habitat | arid_garden | 36 | 6 / 18 / 12 | 0.5682 | 0.4167 | small_class_support |
| numeric_only | habitat | garden | 69 | 8 / 32 / 29 | 0.5526 | 0.6897 | small_class_support |
| numeric_only | habitat | greenhouse | 111 | 13 / 51 / 47 | 0.7011 | 0.7021 | none |
| numeric_only | habitat | hydroponic | 22 | 2 / 8 / 12 | 0.7381 | 0.8333 | small_group, small_class_support |
| numeric_only | habitat | indoor | 117 | 16 / 48 / 53 | 0.5739 | 0.5283 | none |
| numeric_only | habitat | shade_house | 45 | 3 / 29 / 13 | 0.6247 | 0.8462 | small_class_support |

Subgroup precision and recall depend on class prevalence and small denominators. These random-split results do not test unseen species/habitats or independent plants; group differences are associations in synthetic data. Full precision/recall/F1, confusion matrices, and supports are retained in [the JSON](./robustness.json).

## Stress errors and practical meaning

| Seed | Features | High as moderate / true high | Moderate as high / true moderate | High as healthy | Moderate as healthy | Healthy as stressed / true healthy |
| --- | --- | --- | --- | ---: | ---: | --- |
| 42 | full | 46 / 166 | 43 / 186 | 4 | 22 | 20 / 48 |
| 42 | numeric_only | 55 / 166 | 40 / 186 | 4 | 22 | 20 / 48 |
| 43 | full | 52 / 166 | 40 / 186 | 3 | 22 | 23 / 48 |
| 43 | numeric_only | 59 / 166 | 43 / 186 | 3 | 22 | 23 / 48 |
| 44 | full | 54 / 166 | 35 / 186 | 2 | 22 | 20 / 48 |
| 44 | numeric_only | 56 / 166 | 48 / 186 | 2 | 20 | 20 / 48 |

For the original selected model, 46 high-stress records are downgraded to moderate and 43 moderate records are escalated to high. Another 4 high and 22 moderate records are called healthy; 20 healthy records receive a stress alert. Downgrading could delay a response; escalation could trigger unnecessary intervention. These interpretations illustrate error costs without defining an agronomic policy or asserting real-plant validity.

[Original validation errors](../data/processed/robustness_original_validation_errors.csv) retain IDs, allowed predictors, true/predicted classes, and probabilities for inspection, excluding the score label. [All validation predictions](../data/processed/robustness_validation_predictions.csv) retain seed and feature-set identity; repeated source records across seeds must not be treated as independent samples.

## Decision before final test evaluation

Retain the Step 9 configuration: the unweighted Gini decision tree with maximum depth 6, minimum five rows per leaf, model seed 42, full 11-feature allowlist, existing preprocessing, and ordinary argmax decisions. No model, feature, threshold, weighting, calibration, or split-seed selection is changed by Step 10.

Across all three declared split seeds, full-model macro F1 is 0.6182–0.6432 (mean 0.6328, sample SD 0.0130), while numeric-only macro F1 averages 0.6148. Full-minus-numeric differences are +0.0118, +0.0194, and +0.0226. Most classification performance survives removal of context, so context does not dominate these fixed-tree results. Its consistent modest gain supports retaining the full feature set. This is a comparison of refitted models on three overlapping development splits, not a causal claim or independent generalization estimate. Seed 42 remains the original reporting split; seed 44 is not selected because it scores highest.

Subgroup results show uneven performance and substantial uncertainty. In original validation, full-model plant-type macro F1 ranges from 0.4646 for snake plant (n=49) to 0.7150 for lettuce (n=53), but each has only three healthy records. Six of eight plant types have fewer than ten healthy records. Hydroponic habitat has only 22 records, including two healthy; its high macro F1 (0.7720) is unstable. These diagnostics do not justify species-specific thresholds or establish performance on unseen plants/habitats.

The selected tree still confuses stress severity: on seed 42, 46/166 high-stress records are called moderate and 43/186 moderate records are called high. Four high and 22 moderate records are called healthy, while 20/48 healthy records receive a stress prediction. Probability log loss remains poor across seeds (1.6797–2.0644), so retaining the classifier does not endorse its probabilities as calibrated risk estimates. The current educational task prioritizes macro F1; no cost-based agronomic policy is defined. These limitations are carried into final reporting without opening an additional tuning search.

Inspection of saved validation errors illustrates both uncertain and confident mistakes. Record `php_00019` (basil/garden, true moderate stress) is predicted high stress with probability 1.0 and zero probability on its true class. Record `php_00028` (pothos/indoor, true high stress) is predicted moderate stress with probability 0.7586, versus 0.2414 on high stress. These leaf-frequency outputs explain why reasonable aggregate F1 can coexist with poor log loss; they do not identify biological causes of the errors.

Step 10 supports retaining the selected configuration for the planned one-time final evaluation, with the limitations above. All-training refit and final test evaluation remain Step 11. Synthetic labels and random splits cannot validate real-plant diagnosis.

The source snapshot, saved memberships, selected artifact, and Step 9 results are hash-verified unchanged. Only development tables were loaded. [The full summary](./robustness.json), [aggregate CSV](./robustness.csv), and [subgroup CSV](./robustness_subgroups.csv) retain all six evaluations, memberships, settings, versions, hashes, and warnings. Reproduce with `python -m src.robustness`; [the notebook](../notebooks/02d_robustness.ipynb) executes with network/test-table guards.

Course connections: lecture Example 8.4.2 motivates class-specific errors and recall; Assignment 2 Q5 explains why precision changes with base rates. Macro F1 keeps equal class weighting, but it does not define the relative cost of downgrading high stress and raising a false alarm.
