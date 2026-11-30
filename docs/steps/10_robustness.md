# Step 10 Check development robustness

[All step guides](./README.md)

## 1 Goal

Check whether the selected model's apparent performance depends strongly on one random split, categorical context, or a small subgroup. This step assesses the existing choice before final testing; it is not another hyperparameter search.

## 2 How the goal was reached

The robustness protocol fixed split seeds 42, 43, and 44 while keeping the model seed at 42 and preserving the selected tree parameters. Each seed produced an 80/20 stratified split of the provided 2,000 training records. Seed 42 reproduced the original memberships, fit order, probabilities, and validation metrics exactly.

Each split fitted a full-feature pipeline and a numeric-only pipeline with context removed before fitting. Six fresh fits therefore compared the two feature sets on paired fitting/evaluation rows. Every seed was reported rather than selecting the most favorable one.

Full-model macro F1 ranged from 0.6182 to 0.6432, with mean 0.6328 and sample SD 0.0130. Numeric-only mean macro F1 was 0.6148. Full-minus-numeric gains were 0.0118, 0.0194, and 0.0226. Context added a modest consistent gain in these checks, while most performance survived its removal. These overlapping splits are not independent holdouts, and their SD is not a confidence interval.

On original seed-42 validation, the analysis reported metrics by plant type and habitat with group counts and all three class supports. It flagged groups below 30 rows or any class support below ten. For example, hydroponic habitat had only 22 records, including two healthy cases, so a favorable estimate was unstable.

Directed error counts made the stress tradeoff concrete: the original model called 46 of 166 high-stress records moderate and 43 of 186 moderate records high. Four high and 22 moderate records were called healthy; 20 of 48 healthy records received a stress prediction. Saved error examples also showed confident mistakes.

The reviewed decision retained the full-feature unweighted tree, preprocessing, and ordinary argmax behavior. No seed, threshold, weight, or calibration change followed these checks.

## 3 Why this step is needed in the pipeline

A single score can look reassuring while hiding split sensitivity, context dependence, subgroup uncertainty, or meaningful errors. Paired ablation tests whether removing a feature group changes this model's performance, while subgroup supports explain how much evidence each subgroup estimate has.

This gives the final choice a clearer justification and carries its limitations into Step 11. Interpreting missed severity and false alarms also connects class metrics to potential consequences without claiming that synthetic records establish an agronomic policy.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Robustness protocol](../../reports/ROBUSTNESS_PROTOCOL.json) | Seeds, paired feature sets, subgroup flags, and reporting rules. |
| [Implementation](../../src/robustness.py) | Fresh fits, membership reproduction, subgroup metrics, and directed errors. |
| [Report](../../reports/ROBUSTNESS.md) and [reviewed decision](../../reports/ROBUSTNESS_DECISION.md) | Numerical interpretation and decision to retain the selected model. |
| [Comparison CSV](../../reports/robustness.csv), [subgroup CSV](../../reports/robustness_subgroups.csv), and [full JSON](../../reports/robustness.json) | All evaluations, group supports, memberships, predictions references, and hashes. |
| [Robustness notebook](../../notebooks/02d_robustness.ipynb) and [tests](../../tests/test_robustness.py) | Executed checks and verification of ablation, positional subgroup alignment, and error directions. |

Lecture Example 8.4.2 and [Assignment 2](../../Assigments/assignment_2_1.py), Q5, explain class-specific errors and base-rate effects.
