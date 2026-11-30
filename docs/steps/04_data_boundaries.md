# Step 4 Establish data and leakage boundaries

[All step guides](./README.md)

## 1 Goal

Define which columns may be predictors and which records each stage may use. The goal is to prevent target leakage and keep a final test set independent of model development.

## 2 How the goal was reached

The schema explicitly allowed eight numeric sensor fields and three categorical fields: `plant_type`, `habitat`, and `season`. The helper that constructs modeling inputs returns predictors, target labels, and IDs separately. It excludes `health_class`, `health_score`, and `record_id` from predictors.

`health_score` is especially important: it is another label associated with the synthetic class-generation process. Allowing a model to read it would change the task from predicting health from measurements to recovering a class from label information. IDs are retained for traceability, not as measured plant-health predictors.

The audit documented column types, units, bounds, missing values, category vocabularies, and uncertain gas-reading units. Duplicate IDs, duplicate predictor rows, conflicting training labels, and exact train/test overlap checks were all zero. Test access at this stage was limited to structural/overlap checks; no test-label summaries or feature-distribution comparisons informed development.

The 2,000 provided training records were divided by a seed-42 stratified 80/20 split into 1,600 development-training rows and 400 validation rows. Stratification approximately preserves class proportions. Saved membership and metadata verify complete, disjoint assignment and bind the split to the snapshot hashes. The provided 500-row test split remained separate.

Because the source provides no persistent individual-plant ID or measurement timestamp, the project documented the limitations of random splitting rather than inventing a temporal or plant-group design.

## 3 Why this step is needed in the pipeline

Evaluation is meaningful only when the model cannot obtain answers through its inputs or through preprocessing fitted on evaluation rows. Explicit feature allowlists reduce the chance that a new column accidentally enters a model.

Saved memberships make comparisons fair: preprocessing, fixed models, and tuning can use the same development boundaries. The untouched test split later provides a final check after the settings are frozen. Structural separation does not establish real-world independence, but it prevents the exact-record contamination the audit can detect.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Schema and allowlist](../../src/schema.py) | Predictor, target, ID/exclusion, and class definitions. |
| [Split implementation](../../src/splits.py) | Integrity audits, deterministic memberships, and development-only loading. |
| [Boundary report](../../reports/DATA_BOUNDARIES.md) | Units, vocabularies, leakage decisions, and independence limitations. |
| [Structural evidence](../../reports/data_boundaries.json) | Audit counts, schema details, split counts, and hashes. |
| [Saved membership](../../data/processed/split_membership.csv) and [metadata](../../data/processed/split_metadata.json) | Local record assignments and their provenance. |
| [Split tests](../../tests/test_splits.py) | Rejection of overlap/conflicts and verification of deterministic boundaries. |

[Assignment 3](../../Assigments/assignment_3_3.py), Q5, and lecture Section 6.8.1 explain the optimism caused by selecting models on evaluation data.
