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

## 5 Glossary

- **Predictor or feature:** A field supplied to the model as input. The target or label is the class the model is meant to predict.
- **Numeric and categorical fields:** Numeric fields contain measurements; categorical fields contain group names such as habitat or season.
- **Schema:** The declared column structure and types of the table.
- **Allowlist:** An explicit list of permitted inputs. Fields outside the list are excluded even if they appear in the raw table.
- **Target leakage:** Allowing answer-related information, such as the separate health score, to influence a model that is supposed to predict from measurements.
- **Preprocessing:** Transformations applied before the classifier, such as filling missing values or scaling measurements. Learning their settings from evaluation data can also leak information.
- **Record ID:** A row identifier used for tracing records. It does not establish that each row represents a different persistent plant.
- **Duplicate and conflicting labels:** Duplicate predictor rows have identical inputs; conflicting labels occur when identical inputs have different target labels.
- **Stratified split:** A split designed to approximately retain each class's proportion in the resulting partitions.
- **Development training and validation:** The 1,600 rows used for a development model's fitting and the separate 400 rows used to check it. Both come from the provided training table.
- **Test set:** The separate 500 records reserved for evaluation after model choices are frozen.
- **Membership:** The saved assignment of each record to a particular data partition.
- **Disjoint:** Having no shared records. The fitting and validation memberships must be disjoint within a split.
- **Deterministic:** Producing the same result from the same inputs and settings under the recorded execution conditions.
- **Hash binding:** Recording fingerprints that tie a derived split or result to specific source-file bytes.
- **Temporal or grouped split:** Separating data by time or by an entity such as plant identity, instead of randomly assigning individual rows.
- **Evaluation optimism:** A score that overstates performance on fresh data because development choices were influenced by the records being evaluated.
