# Plant-health classification project report

Current status: core Steps 1–13 complete. Each numbered section retains the evidence available at that stage; the highest completed step supersedes earlier handoff statements. Optional optimizer, GDA/LDA, PCA, and neural-network extensions are explicitly deferred.

## Interpretation and reproducibility — Step 13

[The completed README](../README.md) replaces the planning template with the actual dataset/revision, predictor/label definitions, model/design, final results/uncertainty, inference, commands, notebook order, repository structure, and limitations. [The interpretation report](./INTERPRETATION.md) presents ten seed-42 raw-column permutation shuffles on original development validation using the disjointly fitted development model, alongside aggregated training-derived Gini importance from the frozen final tree. These different scopes are stated explicitly; no test rows or new model selection enter the analysis.

The largest development macro-F1 permutation decreases are ethylene (0.1072), oxygen (0.0957), and soil humidity (0.0888). The final tree assigns its largest Gini fractions to leaf color (0.2422) and soil humidity (0.2395). Different rankings reflect different fitted trees, evaluation scopes, and importance definitions; neither is a causal effect. The report explains correlation/redundancy, coefficient instability in the logistic reference, continuous/cardinality bias in Gini importance, and why shuffle SD is not a confidence interval.

The limitations cover deterministic synthetic labels, excluded score leakage, limited minority/subgroup support, uncertain simulated gas units and calibration, unobserved pests/disease/root/visual conditions, missing persistent plant/time IDs, poor probability quality, and the need for independent field labels and external prospective validation. Normalized probabilities and a working inference example do not establish real-plant risk calibration or diagnostic validity.

[The reproduction command](../src/reproduce_project.py) executed all six notebooks in fresh kernels with network and test-table loading blocked. Development regeneration used one disposable local copy; final saved-evidence replay used a separate copy to preserve historical hash bindings. Every candidate's validation metrics and all robustness results reproduce exactly; CV aggregate checks use absolute tolerance 1e-12. A separate clean process refitted the selected tree on all 2,000 raw training rows and matched preprocessing, tree structure/thresholds/values, labels, and training probabilities exactly. It never predicted on the test table.

[The reproducibility summary](./reproducibility.json) records each notebook's successful execution/audit, exact-match results, interpreter, and original protected hashes. Updated executed notebooks are saved, while original data, model artifacts, inference metadata, final observations, and reporting evidence remain unchanged. [The guide](./REPRODUCIBILITY.md) and [local setup](../LOCAL_SETUP.md) distinguish one-time downloads from offline commands and explain preservation of the frozen run. All 47 tests pass; dependency validation reports no broken requirements.

Step 13 completes the core project and local Git checkpoint. Source, tests, protocols, reports, final predictions, examples, and executed notebooks are included intentionally; raw/processed data, fitted models, figures, temporary copies, caches, and environments remain ignored. Optional extensions are explicitly deferred. The final test remains reporting evidence rather than a future tuning resource.

## Saved model and local inference — Step 12

[The local inference entry point](../src/predict.py) uses [the frozen preprocessing/classifier pipeline](../models/final_selected_pipeline.joblib) and [adjacent metadata](../models/final_selected_pipeline.metadata.json) exported from the Step 11 manifest. Metadata records artifact/manifest hashes, package versions, dataset revision/source hashes, seed, exact settings, fit count, raw/transformed feature names, class/probability mapping, and preprocessing state. The loader verifies the artifact hash before deserialization and checks runtime/model/metadata agreement. The model is reused without refitting, and inference has no raw-data, saved-split, or final-test dependencies.

CSV input requires all eleven documented predictors, with no target, score, or ID. Output is parsed row order, predicted class, and healthy/moderate/high probabilities. The existing feature allowlist drops extra labels/IDs. Missing values use training-fitted median/mode imputers, unseen categories use the frozen encoder's ignored-category behavior, and numeric scales are preserved. Clear errors cover missing/duplicate headers, empty or malformed CSVs, nonnumeric sensors, infinities, and attempts to overwrite an output file. [The inference report](./INFERENCE.md) documents the CLI, complete contract, and Python API.

[The handcrafted example](../examples/plant_measurements.csv) produces [a saved prediction](./inference_example_predictions.csv): healthy, with probabilities 0.573991/0.385650/0.040359 in the documented order. This is an unlabeled input/output demonstration, not an observed diagnosis; the final evaluation's calibration and synthetic-data limitations still apply.

[The reproducible verifier](../src/verify_inference.py) compares the frozen pipeline against the CLI in a fresh process using the recorded interpreter. Three cases cover valid inputs, missing numeric/categorical values, and unseen categories. Network connections, dataset loading, and fitting are blocked in the subprocess. Predicted classes and all probabilities agree exactly, fitted state is unchanged, and saved-model/Step 11 evidence hashes are preserved. [The verification summary](./inference_verification.json) stores the complete metadata and measured checks. All 46 tests pass. Next: Step 13 interpretation, final documentation, and reproducibility review.

## Frozen final evaluation — Step 11

[The final protocol](./FINAL_EVALUATION_PROTOCOL.json) was saved before opening test results. The selected full-feature, unweighted depth-6 Gini tree (minimum five rows per leaf, model seed 42) was refitted on all 2,000 training records alongside declared hard-majority, prior-probability, and original C=1 logistic references. [The manifest](./final_model_manifest.json) froze all four complete pipelines, fitted preprocessing state, feature/class mappings, parameters, versions, source/code/development hashes, artifact hashes, and reload verification before the final test table was loaded once. No test-driven changes followed.

| Frozen model | Test macro F1 | Test accuracy | Balanced accuracy | Test log loss |
| --- | ---: | ---: | ---: | ---: |
| Selected tree | 0.5853 | 0.6180 | 0.5845 | 1.7668 |
| Hard majority | 0.2138 | 0.4720 | 0.3333 | 19.0310 |
| Prior probability | 0.2138 | 0.4720 | 0.3333 | 0.9573 |
| C=1 logistic reference | 0.4634 | 0.5600 | 0.4559 | 0.8223 |

The selected tree's 95% percentile bootstrap interval is **0.5333–0.6342 for macro F1** and **0.5760–0.6600 for accuracy**, using 2,000 ordinary row resamples with seed 42 and shared sampled indices across models. These intervals condition on the fixed fitted pipelines and synthetic test observations; they exclude fitting/selection uncertainty. Test macro F1 is below original validation macro F1 0.6369. This outcome is reported without retuning or selecting a replacement from test scores.

Test supports are healthy 53 (10.6%), moderate stress 236 (47.2%), and high stress 211 (42.2%). Selected recalls are 0.4906, 0.6610, and 0.6019. The tree calls 82 high-stress records moderate and 54 moderate records high; two high and 26 moderate records are called healthy, while 27 healthy records are flagged stressed. These counts illustrate possible missed severity and false alarms, without defining an agronomic policy.

Per-class reliability uses ten fixed equal-width bins with observed-frequency Wilson bars and count annotations. The tree gives zero true-label probability to 14 test records. Its high-stress bin with mean prediction about 0.983 has observed high-stress frequency 0.775 (n=80), showing overconfidence. Log loss is worse than both logistic and prior probabilities despite better macro F1; class prediction quality does not imply calibrated risk. Sparse bins, especially for healthy labels, make detailed reliability conclusions uncertain. No calibrator was fitted to test data.

Post-freeze train/test reporting finds zero numeric missing values, absolute mean shifts below 0.10 training sample SD, and category total variations 0.0445 (plant type), 0.0300 (habitat), and 0.0405 (season), with no unseen test categories. Such descriptive similarities do not establish distribution equivalence or future representativeness and did not alter the model.

[The final report](./FINAL_EVALUATION.md), [full results](./final_evaluation.json), [CSV comparison](./final_evaluation.csv), [fixed predictions](./final_test_predictions.csv), [start marker](./final_evaluation_started.json), and [observation checkpoint](./final_evaluation_observations.json) preserve the final stage. [The notebook](../notebooks/03_final_evaluation.ipynb) replays the saved evidence with network access, data loading, fitting, model loading, and inference blocked. Original evidence, final artifacts, upstream models/results, and saved memberships are unchanged. All 41 tests pass. The final artifact is [the training-fitted selected pipeline](../models/final_selected_pipeline.joblib).

Step 11 is complete. Step 12 adds local inference; Step 13 completes interpretation and reproducibility. Test results are now reporting evidence, and any revised model requires a newly justified evaluation protocol. Lecture Section 6.8.1 governs this separation. Synthetic held-out performance does not establish real-plant diagnosis or biological causation.

## Development robustness — Step 10

[The predeclared protocol](./ROBUSTNESS_PROTOCOL.json) evaluates the fixed selected tree on split seeds 42, 43, and 44 with model seed 42, using fresh full/numeric-only pipelines for six fits. All splits use the provided training data only. Original seed-42 membership, fit order, model probabilities, and metrics reproduce exactly. Alternate splits overlap and reuse development labels, so their spread is descriptive rather than an independent generalization estimate; all seeds are reported.

Full-model macro F1 ranges from **0.6182 to 0.6432**, with mean **0.6328** and sample SD **0.0130**. Numeric-only mean macro F1 is **0.6148**. Full-minus-numeric gains of **0.0118, 0.0194, and 0.0226** support retaining context for this configuration, while the surviving sensor-only skill shows context does not dominate these checks. This ablation is not a causal attribution.

Original-validation plant-type/habitat metrics include group sizes and all class supports. Most plant types have fewer than ten healthy records; hydroponic habitat has only 22 observations (two healthy), making its favorable estimate unstable. The original full model downgrades 46/166 high-stress records to moderate and escalates 43/186 moderate records to high. Four high and 22 moderate records are called healthy, while 20/48 healthy records receive a stress alert. Error examples include confidence-1 mistakes, consistent with poor probability log loss across splits (1.6797–2.0644).

[The reviewed decision](./ROBUSTNESS_DECISION.md) retains the full-feature, unweighted depth-6 tree with minimum five rows per leaf and ordinary argmax decisions. No tuning, seed selection, threshold, calibration, or weighting change follows these checks. [The report](./ROBUSTNESS.md) and [full summary](./robustness.json) preserve every evaluation, memberships, subgroup/error details, versions, and hashes. [The notebook](../notebooks/02d_robustness.ipynb) executes offline with a guard rejecting test-table loading. Source, saved memberships, selected artifact, and Step 9 outputs remain unchanged. All 35 tests pass.

These checks support carrying the selected configuration into Step 11 all-training refit and the planned one-time final evaluation. Test results remain unopened. Synthetic/random-split results do not establish field validity. Lecture Example 8.4.2 motivates the class-error discussion; Assignment 2 Q5 explains why subgroup precision depends on base rates.

## Declared model selection — Step 9

[The protocol](./SELECTION_PROTOCOL.json) was saved before the search. It declares 22 candidates and 132 pipeline fits: hard/prior dummy references, logistic C in {0.01, 0.1, 1, 10}, and trees with depth in {2, 4, 6} and minimum leaf size in {1, 5}, with unweighted/balanced variants of every learned model. Five shared seed-42 stratified folds inside development-train fit preprocessing independently; all candidates also receive the fixed validation check. CV was chosen upfront because the initial single split and only 48 healthy validation records do not establish stable superiority. No search expansion occurred.

The declared 0.005 tolerance and simplicity ordering select the **unweighted depth-6 tree with minimum five rows per leaf**. Mean CV macro F1 is **0.6060**, with fold SD **0.0132**. Validation macro F1 is **0.6369**, accuracy **0.6625**, and log loss **2.0644**. The tree improves class F1 while giving much poorer log loss than the original logistic model (0.8177), reflecting overconfident leaf probabilities. Weighting helps some shallow/strongly regularized configurations but does not win overall. Ordinary argmax decisions remain in use.

[The selection report](./MODEL_SELECTION.md) explains the comparison and per-class behavior. [The full summary](./model_selection.json) binds the selected settings, feature allowlist, 27 transformed names, preprocessing state, fold memberships/results, package versions, and artifact hash to the dataset and membership hashes. [The executed notebook](../notebooks/02c_model_selection.ipynb) runs offline with a guard rejecting test-table loading. Serialization reproduces validation probabilities; raw source, saved memberships, and earlier candidate artifacts remain unchanged. All 32 tests pass.

This freezes a development configuration fitted on 1,600 rows. Next is Step 10 robustness, followed by the Step 11 all-training refit and final test evaluation. No test results have been opened. The synthetic-data limitation remains; selection performance does not validate real-plant diagnosis. Course connections: lecture Section 6.8, Assignment 3 Q4–Q5 (selection optimism), and Assignment 2 Q9–Q11 (regularization/conditioning).

## Problem definition — Step 1

Status: defined before implementation or inspection of model results. This section records the decisions required by Step 1 of [the working checklist](../ATTACK_PLAN.md), using [the project plan](../PLAN.md) and the course materials below.

### Problem and scope

Build a reproducible supervised multiclass classifier that predicts `health_class` from a single record of plant context and environmental measurements. Use the planned `soumikmahato/plant-health-points-synthetic` dataset, preserve its provided train/test separation, and perform development, training, evaluation, and inference locally on a CPU.

The expected target classes are `healthy`, `moderate_stress`, and `high_stress`. These are nominal classification labels for this workflow: do not encode them as a continuous regression target or assume that the spacing between stress levels is measurable. The labels and schema are provisional until verified against the local dataset snapshot in Steps 3–4; no dataset has been downloaded or audited as part of Step 1.

The planned inputs are:

| Input type | Columns |
| --- | --- |
| Categorical context | `plant_type`, `habitat`, `season` |
| Numeric measurements | `air_humidity_pct`, `soil_humidity_pct`, `ethylene_ppm`, `co2_ppm`, `o2_ppm`, `ldr_on_plant`, `leaf_color_index`, `temperature_c` |

Exclude `health_class` from the predictors because it is the target. Exclude `health_score` because it is a separate label and a potential source of target leakage. Retain `record_id` only for traceability and split-integrity checks. Verify measurement units and meanings during the data audit rather than inferring them solely from column names.

The final local pipeline should accept the documented input columns and return a predicted class and a probability for each class, with the probability-column order saved explicitly. Sensor hardware, watering automation, a user interface, and hosting are outside the present scope.

### The three course ingredients

| Ingredient | Decision |
| --- | --- |
| Model class | Multiclass logistic regression: one linear score per class, converted to probabilities with softmax. Fit imputation, standardization, and categorical encoding using training data only. |
| Objective | Minimize mean multiclass cross-entropy plus an L2 penalty on the weight matrix, leaving the intercept unpenalized. |
| Optimizer | Use numerical optimization, initially scikit-learn's L-BFGS solver. A manually implemented gradient-descent classifier is an optional learning exercise. |

For a transformed input row `x_i`, define the class scores as `z_i = x_i W + b` and probabilities as `p_ik = softmax(z_i)_k`. With `n` training examples, use the mathematical convention:

```text
J(W, b) = -(1/n) sum_i log(p_i,y_i) + (lambda/2) ||W||_F^2
```

Here `lambda > 0` controls regularization. This equation defines the educational objective; verify the library's penalty scaling before comparing its `C` parameter with a hand-coded `lambda`. Softmax scores share an offset redundancy, so equivalent predictions need not imply identical coefficient matrices.

Regularization constrains coefficient growth and helps when synthetic labels make the classes nearly separable. Compare this primary model against a majority-class baseline and a shallow decision tree. The tree provides a nonlinear comparison and uses greedy impurity-based splitting rather than the logistic regression objective.

### Evaluation decisions fixed in advance

Use **macro F1** as the primary selection metric: calculate F1 separately for each of the three expected classes and average them equally. Always supply the full class list when calculating metrics. Record undefined precision/F1 as zero under a documented `zero_division=0` convention and show class support so missing or rare classes are visible.

Supporting measures are per-class precision and recall, accuracy, multiclass log loss, and a labeled confusion matrix. Pay particular attention to recall for `high_stress` and errors between stress categories, while keeping macro F1 as the selection criterion. High accuracy alone can conceal failure on a minority class. Log loss measures probability quality and penalizes confident mistakes; it does not replace macro F1 as the primary criterion.

Define a negligible macro-F1 difference as **0.005 absolute** (half a percentage point on the 0–1 scale). This is a predeclared practical tolerance, not a claim of statistical equivalence. Apply the selection rule as follows:

1. Find the highest validation macro F1 among the declared candidates.
2. Keep candidates within 0.005 of that score, including the best candidate.
3. Prefer the simpler model family in this fixed order: majority baseline, logistic regression, shallow decision tree. Within logistic regression prefer stronger L2 regularization; within trees prefer lower depth, then larger minimum leaf size.
4. If candidates remain tied in simplicity, prefer lower validation log loss, calculated using aligned class probabilities. If still tied, use the first candidate in the recorded search order. Record any clipped zero probabilities used for log-loss calculation, especially for the majority baseline.

Use a fixed stratified development-train/validation split within the provided training data, with seed 42. Select preprocessing choices, features, regularization, tree complexity, and any optional calibration using development data only. If cross-validation is needed, use the same folds for all compared configurations and fit preprocessing separately within each fold; apply the selection rule to mean fold macro F1. Record the adopted protocol before searching.

Keep the provided test data reserved for the final evaluation stage after the settings are frozen. Early test access is limited to structural integrity checks such as schema and duplicate overlap. Refit the selected configuration on all provided training data before final evaluation. Do not choose settings from test results.

Predict the class with the greatest probability. No asymmetric error costs or custom stress threshold are assumed. Any future cost-based decision rule must be defined and selected on development data before final evaluation.

### Interpretation and limitations

This is an **educational modeling experiment on synthetic data**. The existing project plan describes the source as deterministic and synthetic; preserve that limitation and confirm the source documentation during dataset acquisition. Good held-out performance would show success at learning patterns in this synthetic dataset. It would not establish biological causation, validated real-plant diagnosis, or suitability for plant-care decisions.

Environmental measurements may omit disease, pests, root damage, and other causes of poor health. Deployment claims would require independently labeled real observations and external validation. There is no minimum accuracy target that justifies changing the evaluation protocol or hiding a disappointing result.

### Course connections

- [Lecture notes](../documents/COE379L_lecture_notes%20%281%29.pdf): Chapter 1 supplies the model/objective/optimizer framing; Sections 7.5–7.6 connect conditional likelihood to prediction; Sections 8.3–8.5 develop cross-entropy, class decisions, and softmax.
- [Lecture notes](../documents/COE379L_lecture_notes%20%281%29.pdf): Section 6.8.1 separates training, validation, and final test evaluation; Example 8.4.2 motivates class-specific metrics; Appendix C.7 supports local execution.
- [Assignment 3, Q5](../Assigments/assignment_3_3.py): selecting a validation winner creates optimism, motivating an untouched final test set.
- [Assignment 3, Q10–Q11](../Assigments/assignment_3_3.py): the cross-entropy gradient and separability motivate the classifier and its regularization.
- [Assignment 2, Q5](../Assigments/assignment_2_1.py): base-rate effects motivate reporting precision and recall alongside accuracy.

### Completion and handoff

Step 1 is complete: the problem, expected classes, model ingredients, selection metric and tie rule, and synthetic-data limitation are documented. Dataset validation remains scheduled for Steps 3–4. No training, evaluation, or performance claims have been made.

## Local workspace and environment — Step 2

Step 2 is complete. The existing parent-directory environment uses Python 3.11.5, and the required scientific/Jupyter packages have been installed and pinned in [requirements.txt](../requirements.txt). `pip check` reported no broken requirements. A project-local **EcoSystem (local CPU)** kernel points to that same interpreter, and [the first notebook](../notebooks/01_data_audit.ipynb) executed successfully in a fresh kernel with its outputs saved.

[The environment metadata](./environment.json) records the verified interpreter, platform, direct package versions, and seeds; [the full snapshot](./environment.freeze.txt) records all installed packages. [The shared configuration](../src/config.py) defines explicit split, model, and bootstrap seeds of 42. The seeded NumPy example produced `[8, 77, 65, 43, 43]`.

The planned local directories, ignore rules, and [run-metadata example](./run_metadata.example.json) are present. [Local setup instructions](../LOCAL_SETUP.md) explain interpreter/kernel selection, environment recreation, snapshot regeneration, and generated-output locations. Optional JAX/Optax are deferred; NumPy and scikit-learn provide the core CPU workflow. Course links were updated after the assignments moved inside the repository.

At the end of Step 2, no dataset had been downloaded and no model had been trained.

## Local dataset snapshot — Step 3

Step 3 is complete. [The acquisition module](../src/download_data.py) downloaded the original train/test CSVs and source card from dataset revision `d7b9f23bce2f5cf02c3be85c38506cf386d9d0b2`. [The provenance record](./dataset_snapshot.json) includes the exact source URLs, UTC download time, SHA-256 hashes, byte sizes, and structural counts. Original bytes are preserved locally under [data/raw/](../data/raw/); no cleaning or re-splitting has occurred.

The source files match the plan: **2,000 training rows and 500 test rows, with 14 columns each**. The source card describes deterministic synthetic generation and cautions against scientific, agronomic, or plant-care use. Neither the card nor the repository files declare a license at this revision; this is recorded as unspecified, with no reuse license inferred. The expected label names are documented by the card; empirical label auditing remains Step 4.

[The local loader](../src/data.py) checks snapshot identity, file hashes, schema, numeric parsing, and row counts. It never downloads files. Both real splits loaded successfully with network calls blocked, and repeated acquisition verified the existing files without rewriting them. Six self-contained [integrity/offline tests](../tests/test_data.py) passed, covering missing setup, corruption, changed schema/counts, offline reuse, and partial-snapshot overwrite protection.

Test-data access was limited to integrity and structural validation. No test-label summaries, feature distributions, training, or performance evaluation were performed. [Setup instructions](../LOCAL_SETUP.md) now include acquisition, offline verification, and test commands. Next: establish feature/leakage boundaries and save development splits in Step 4.

## Data and leakage boundaries — Step 4

Step 4 is complete. [The boundary report](./DATA_BOUNDARIES.md) documents the eight numeric and three categorical predictors, explicit exclusions for both labels and the ID, source-confirmed units and remaining ambiguities, development-training dtypes/missingness/vocabularies, and the structural integrity audit. The training label vocabulary matches the three expected classes. Unknown gas-reading units are preserved as unknown rather than silently converted.

The audit found no duplicate IDs, exact duplicate predictor rows, conflicting training labels for identical predictors, or exact train/test ID/predictor overlap. No persistent plant IDs or timestamps are supplied, so the declared seed-42 stratified random split was retained. [Saved membership](../data/processed/split_membership.csv) covers all 2,500 source records exactly once: 1,600 development-training, 400 validation, and 500 reserved test records. [Metadata](./data_boundaries.json) binds membership to the source revision and hashes; repeated generation gives identical membership bytes.

[The feature helper](../src/schema.py) returns predictors, target, and IDs separately. [The development loader](../src/splits.py) verifies saved membership and loads only training-source records. Twelve data/split tests passed, including rejection of overlap, membership tampering, and test-row entry into development. The notebook executes in a fresh kernel and displays development-training schema evidence without test distributions or test-label summaries.

No preprocessing or model fitting has occurred. Next: explore development-training data in Step 5.

## Development-training exploration — Step 5

Step 5 is complete in [the EDA report](./EDA_REPORT.md), [machine-readable summary](./eda_summary.json), and [executed notebook](../notebooks/01_data_audit.ipynb). All exploratory statistics and nine labeled figures use only the saved 1,600 development-training rows; validation and test data are excluded from this analysis.

Development-train contains 192 healthy records (12.00%), 743 moderate-stress records (46.44%), and 665 high-stress records (41.56%). A constant-majority prediction would achieve 46.44% accuracy on these same records; this is a descriptive reference, not held-out performance. These proportions reinforce the predeclared macro-F1 criterion and the need to report per-class recall.

Sensor-to-sensor Pearson correlations are weak: the largest absolute off-diagonal value is about 0.044. This does not establish independence or rule out nonlinear relationships. Class-conditional plots show shifts in leaf color, ethylene, and oxygen with overlap; context categories also differ in class composition. These are associations in synthetic data, not causal biological findings.

There are no missing/nonfinite sensor values, documented-bound violations, or overall-development 1.5-IQR flags. Within-class boxplot fences differ and can flag observations without contradicting that overall screen. Unknown gas units remain unresolved. No corrections, conversions, imputations, or row removals were performed.

The excluded `health_score` occupies nonoverlapping observed ranges: high stress 0–54, moderate stress 55–79, and healthy 80–100. Thresholds at 55 and 80 reproduce every development-training label; no observed score belongs to multiple classes. This is post-hoc evidence of synthetic label-generation leakage, not an independently evaluated model. The score remains excluded from all predictor lists.

The notebook embeds all nine figures with interpretations, and [local instructions](../LOCAL_SETUP.md) document report/figure regeneration. Raw files and saved membership are unchanged. No model or preprocessing has been fitted; next is Step 6, the reusable preprocessing pipeline.

## Reusable preprocessing — Step 6

Step 6 is complete in [the preprocessing report](./PREPROCESSING.md), [verification summary](./preprocessing_summary.json), and [pipeline module](../src/pipeline.py). A named-column allowlist drops labels, IDs, and extra fields before a `ColumnTransformer` fits median imputation/standardization on numeric features and most-frequent imputation/one-hot encoding on categorical features.

The preprocessor was fitted using 1,600 development-training records and transformed 400 validation records into the same 27 named columns without refitting. Learned imputer/scaler/category state remained unchanged through validation and smoke checks. Missing values, entirely missing training columns, unseen categories, a valid new row, and serialization/reloading were verified. No project classifier has been trained; validation data has only been transformed, and test records were not loaded for this step.

The project probability order is explicitly healthy, moderate stress, high stress. A helper verifies and reorders fitted classifiers' actual probability columns rather than assuming estimator order. Tests use synthetic classifiers only to verify that contract and fold-specific preprocessing. All 19 tests pass, and the notebook executes from a fresh kernel.

[The saved preprocessor](../models/development_preprocessor.joblib) is an intermediate development artifact. Future cross-validation must fit a fresh **complete preprocessing-plus-classifier pipeline** inside each fold. Next: train the baseline/logistic-regression/tree comparison in Step 7.

## Initial model comparison — Step 7

Step 7 is complete in [the model-comparison notebook](../notebooks/02_model_comparison.ipynb), [report](./MODEL_COMPARISON.md), [CSV table](./model_comparison.csv), and [full result metadata](./model_comparison.json). Each fixed candidate fitted a fresh complete preprocessing/classifier pipeline on the same 1,600 development-training records and was evaluated on the same 400 validation records. The test table was not loaded; no tuning or validation-driven setting changes occurred.

| Candidate | Validation accuracy | Validation macro F1 | Validation log loss | Healthy recall |
| --- | ---: | ---: | ---: | ---: |
| Hard majority | 0.4650 | 0.2116 | 19.2834 | 0.0000 |
| Prior probability | 0.4650 | 0.2116 | 0.9755 | 0.0000 |
| Logistic regression | 0.6000 | 0.5327 | 0.8177 | 0.2500 |
| Depth-4 tree | 0.6350 | 0.4496 | 0.8646 | 0.0000 |

Logistic regression used L-BFGS, L2 regularization with C=1 and l1_ratio=0, tolerance 1e-4, and maximum 1000 iterations; it converged in 42 iterations. The tree used Gini splits, maximum depth 4, and minimum 5 rows per leaf, producing 16 leaves. All candidates used seed 42 and emitted no fitting warnings. Fit timing and full parameter dictionaries are recorded in the result files.

Logistic regression leads on the predeclared primary metric, macro F1. The tree's higher accuracy masks its failure to identify any of the 48 healthy validation records; logistic regression recovers 12. The accuracy gaps between training and validation are 0.0150 for logistic regression and 0.02875 for the tree; macro-F1 gaps are about 0.0144 and 0.0198. These modest gaps do not show severe training memorization, but restricted boundaries and class imbalance leave substantial error. One validation split cannot establish stable superiority.

The hard-majority log loss reflects zero true-class probabilities clipped to float64 epsilon. The prior dummy supplies a more useful constant-probability reference. Metrics use an explicit class order, with matching numeric target codes for log loss, zero_division=0 for undefined precision/F1, and all three classes in every confusion matrix. Per-class precision, recall, F1, and support are saved alongside aggregate metrics.

All four saved development pipelines reproduce validation probabilities after reload, and evaluation leaves fitted preprocessing state unchanged. Three interpreted comparison figures are embedded in the notebook. All 23 tests and fresh-kernel notebook execution pass. These models remain development candidates on synthetic data; final selection/refitting and untouched-test evaluation are still pending. Next: Step 8, the class-math explanation.

## Course-math explanation and NumPy verification — Step 8

Step 8 is complete, including its optional implementation, numerical verification, and full-batch experiment. [The derivation](./SOFTMAX_MATH.md) explains row/sample dimensions, softmax, mean cross-entropy with an L2 penalty, unpenalized intercepts, analytic gradients, separability, and common-shift redundancy. It connects the multiclass residual gradient to Assignment 3 Q10 and regularization to Q11; the finite-difference check follows the verification principle in Assignment 5 Q2.

Local scikit-learn 1.9.1 source inspection establishes **lambda=1/(C*n)** for the unweighted L-BFGS model under our mean-loss convention. Thus C=1 with 1,600 training rows corresponds to lambda=0.000625. A common shift leaves the likelihood unchanged, but not generally the symmetric L2 penalty; the explanation distinguishes probability equivalence from equality of regularized objectives.

[The float64 NumPy implementation](../src/softmax.py) uses stable log-softmax and full-batch gradient descent with a design-based initial step and training-only Armijo backtracking. The largest finite-difference gradient error across all 15 tiny-example parameters is about 1.95e-11. It learns the simple synthetic problem with 100% training accuracy. On project development-train it reaches its 1e-8 full-gradient tolerance in 7,031 iterations.

With the same preprocessing and regularization, the NumPy penalized objective is 0.788710957930, differing from the tighter L-BFGS reference by about 5e-13. Maximum validation probability difference is about 6.2e-7, and all validation predicted labels agree. This is a numerical equivalence check, not hyperparameter selection or stronger-model evidence. The reference's tighter stopping tolerance is solely for optimizer verification.

[The math notebook](../notebooks/02b_softmax_math.ipynb) executes the derivation/check workflow and embeds its training convergence plot. [The complete summary](./softmax_math_summary.json) records source hashes, settings, versions, and measured errors. All 29 tests and fresh-kernel execution pass. The educational artifact is separate from Step 7 models; raw files, memberships, and those candidate artifacts remain unchanged. No test table was loaded. Next: Step 9, declared development-only tuning and selection.
