# Local plan of attack: plant-health classification

Use this as the working progress checklist alongside [PLAN.md](./PLAN.md). The original plan defines the project; this document puts the work in execution order. Check a box only when its output exists and has been verified. All implementation tasks start unchecked because the repository currently contains planning documents and course material, rather than an implemented training workflow.

The default path is a CPU-based project on your own computer: local data files, local Jupyter notebooks, local training, and local saved results. Internet access is needed initially to obtain packages and the dataset; after those are saved, the analysis, training, evaluation, and inference should work offline. No hosted notebook, paid API, cloud training, deployment, or GPU is needed for the core project.

## 1. Fix the problem definition before coding

- [x] Read [PLAN.md](./PLAN.md) and write a short problem statement: predict `health_class` from plant context and environmental measurements.
- [x] Record the three classes: `healthy`, `moderate_stress`, and `high_stress`. Confirmed against the provided training data in Step 4.
- [x] Define the three course ingredients: model class = regularized multiclass logistic regression; objective = cross-entropy plus an L2 penalty; fitting procedure = numerical optimization. A nonlinear classifier will provide a comparison.
- [x] Choose macro F1 as the primary model-selection metric, with per-class recall, accuracy, and log loss as supporting measures. Define negligible as within 0.005 of the best macro F1; prefer the simpler model, then lower validation log loss, using the fixed ordering in the report.
- [x] Record that this is an educational experiment on synthetic data, with no claim of validated real-plant diagnosis.

**Output completed:** [Project report: problem definition](./reports/PROJECT_REPORT.md#problem-definition--step-1). Course connection: lecture Chapter 1, Sections 7.5–7.6, and Section 8.5.

## 2. Prepare the local workspace and environment

- [x] Work inside the Git repository containing [README.md](./README.md). Project paths are relative to that repository.
- [x] Configure the existing parent-directory Python environment, `../.venv/Scripts/python.exe` (Python 3.11.5), using the environment configuration tool and [workspace defaults](./.vscode/settings.json). Inspected its packages before installation; no additional environment was created.
- [x] Create [data/raw/](./data/raw/), [data/processed/](./data/processed/), [notebooks/](./notebooks/), [src/](./src/), [models/](./models/), [reports/](./reports/), and [reports/figures/](./reports/figures/).
- [x] Install NumPy, pandas, SciPy, scikit-learn, Matplotlib, Seaborn, JupyterLab, ipykernel, and joblib. Verified imports together and passed `pip check`; dataset-download libraries remain deferred until a download route is chosen.
- [x] Register the project-local **EcoSystem (local CPU)** kernel using the existing environment. Execute [the first notebook](./notebooks/01_data_audit.ipynb) in a fresh kernel and save its interpreter, Python version, package versions, and seed banner.
- [x] Pin direct dependencies in [requirements.txt](./requirements.txt). Save [environment metadata](./reports/environment.json) and [the complete resolved package snapshot](./reports/environment.freeze.txt).
- [x] Define seed 42 and explicit split/model/bootstrap constants in [src/config.py](./src/config.py); verify a seeded NumPy generator. Future algorithms must receive these seeds explicitly when implemented.
- [x] Add [.gitignore](./.gitignore), [a run-metadata example](./reports/run_metadata.example.json), and [local setup/regeneration instructions](./LOCAL_SETUP.md). Verify generated data, models, plots, and kernel registrations are ignored.
- [x] Resolve the optional JAX decision: defer JAX/Optax and use the NumPy/scikit-learn CPU workflow. Compatibility and x64 verification are required only if that optional extension is undertaken later.

**Output completed:** a working local kernel, an executed setup notebook, and [documented environment](./LOCAL_SETUP.md). The fresh-kernel run and `pip check` passed. Lecture Appendix C.3 covers precision, C.6 reproducibility, and C.7 local execution. Next: Step 3, dataset acquisition.

## 3. Obtain and preserve a local dataset snapshot

- [x] Download the provided CSV splits into [data/raw/](./data/raw/) at revision `d7b9f23bce2f5cf02c3be85c38506cf386d9d0b2` using [the explicit acquisition command](./src/download_data.py).
- [x] Preserve the source dataset card and raw-file manifest locally. Record revision, UTC download time, source URLs, SHA-256 hashes, and use cautions in [dataset metadata](./reports/dataset_snapshot.json). No license is declared at this revision; do not infer one.
- [x] Confirm the expected sizes from [PLAN.md](./PLAN.md): 2,000 training rows and 500 test rows, each with the expected 14 columns. No discrepancy was found.
- [x] Build [src/data.py](./src/data.py) with local-only loading, snapshot hash checks, required schema/type checks, and expected row counts. Acquisition remains a separate command and refuses to overwrite existing raw files.
- [x] Verify both saved splits load with network calls blocked, repeat acquisition reuses the snapshot without changing its bytes or modification times, and missing setup gives a clear acquisition instruction. All six [snapshot tests](./tests/test_data.py) pass.

**Output completed:** original local raw-file bytes, saved source documentation, and [versioned provenance](./reports/dataset_snapshot.json). Hash verification detects changes; no labels or feature distributions were summarized. Next: Step 4, data/leakage boundaries and development splitting.

## 4. Establish the data and leakage boundaries

- [x] Extend [the data-audit notebook](./notebooks/01_data_audit.ipynb) with the problem definition, provenance, seed/environment banner, and saved boundary/schema checks. Fresh-kernel execution passed.
- [x] Define all eight numeric predictors explicitly in [src/schema.py](./src/schema.py), separate from the raw numeric-column list that also contains `health_score`.
- [x] Define categorical predictors explicitly: `plant_type`, `habitat`, and `season`.
- [x] Create the target from `health_class`; [the allowlist helper](./src/schema.py) returns predictors, target, and IDs separately, excluding both labels and the ID from model inputs.
- [x] Document units, loaded dtypes, documented bounds, development-training ranges, missingness, category counts, and unknown meanings in [the boundary report](./reports/DATA_BOUNDARIES.md). Gas-reading units remain uncertain; no conversion was applied.
- [x] Audit duplicate IDs/predictor rows and conflicting training labels. All checks are zero, including exact train/test ID and predictor overlap; [the structural evidence](./reports/data_boundaries.json) records the result.
- [x] Reserve the provided test split: access only schema/counts, IDs, and exact predictor-overlap checks; do not summarize test labels/scores or feature distributions.
- [x] Save a seed-42 stratified 80/20 split of the provided training data: 1,600 development-training and 400 validation records.
- [x] Save [membership](./data/processed/split_membership.csv) and [metadata](./data/processed/split_metadata.json); verify complete/disjoint assignment, deterministic regeneration, and source/hash binding. No persistent individual-plant ID or timestamp is provided, so retain the planned random design and document that limitation.

**Output completed:** [feature/target definitions](./src/schema.py), [boundary documentation](./reports/DATA_BOUNDARIES.md), and reproducible memberships with [a development-only loader](./src/splits.py). All 12 data/split tests pass; no preprocessing or models are fitted. Next: Step 5, development-training exploration. Lecture Section 6.8.1 and [Assignment 3, Q5](./Assigments/assignment_3_3.py) explain why selecting on evaluation data creates optimism.

**Test-set rule:** this checklist adopts a stricter boundary than the exploratory test comparisons in [PLAN.md](./PLAN.md). Move those comparisons to the final evaluation/reporting step. No model, feature, threshold, or preprocessing choice may depend on them.

## 5. Explore the development data and explain what you see

- [x] Plot development-training class counts/proportions: healthy 192 (12.00%), moderate stress 743 (46.44%), high stress 665 (41.56%). Moderate stress is the majority class; its descriptive in-sample reference accuracy is 46.44%, not held-out baseline performance.
- [x] Plot numeric distributions, missing-value counts, category frequencies, numeric/context distributions by class, and selected sensor pairs using only development-train. Nine labeled figures are embedded in [the audit notebook](./notebooks/01_data_audit.ipynb).
- [x] Inspect sensor correlations: maximum absolute off-diagonal Pearson r is about 0.044. Explain nonlinear dependence and coefficient instability in [the EDA report](./reports/EDA_REPORT.md); weak linear correlation does not prove independence.
- [x] Check documented bounds, finite values, and overall 1.5-IQR fences. No violations or overall IQR flags were found; within-class boxplot flags use different fences. Record no corrections/conversions/imputations/removals; retain all 1,600 rows.
- [x] Audit the excluded score: observed class ranges are high stress 0–54, moderate stress 55–79, and healthy 80–100. Post-hoc thresholds reproduce all development-training labels, documenting leakage; the score remains excluded from model inputs.
- [x] Add interpretations for every plot, explaining class imbalance, overlapping sensor distributions, synthetic construction, uncertain units, and association versus causation. Save [the reproducible summary](./reports/eda_summary.json).

**Output completed:** [EDA report](./reports/EDA_REPORT.md), [machine-readable summary](./reports/eda_summary.json), and nine interpreted figures embedded in [the executed notebook](./notebooks/01_data_audit.ipynb). Offline/scope checks and fresh-kernel execution passed; raw data and split membership are unchanged. No model or preprocessing is fitted. Next: Step 6. Course connections: [Assignment 2, Q6 and Q11](./Assigments/assignment_2_1.py), probability and covariance in Chapter 5, and regularization in Chapter 6.

## 6. Build one reusable preprocessing pipeline

- [x] Implement [src/pipeline.py](./src/pipeline.py) with an allowlist selector and a scikit-learn `ColumnTransformer` inside a reusable `Pipeline`; provide a builder that appends a cloned classifier.
- [x] Fit median imputation and standardization of all eight numeric predictors using only the 1,600 development-training records.
- [x] Fit most-frequent categorical imputation and one-hot encoding with unknown categories ignored using development-train only.
- [x] Preserve all 27 transformed names and define the fixed probability-column order healthy/moderate stress/high stress. Provide an explicit reorder helper and verify it with unequal synthetic class probabilities.
- [x] Transform 400 validation records without refitting; verify fitted imputer/scaler/category state is unchanged. Verify whole-pipeline fold-specific fitting in cross-validation tests; do not reuse the saved development preprocessor across folds.
- [x] Verify missing values, unseen categories, a valid new row, empty training columns, input errors, label/ID exclusion, and serialization/reloading. Save [the verification summary](./reports/preprocessing_summary.json) and [intermediate preprocessor](./models/development_preprocessor.joblib).

**Output completed:** [reusable preprocessing](./src/pipeline.py), [documented input/output contract](./reports/PREPROCESSING.md), and an executed notebook verification. All 19 tests and fresh-kernel execution pass; no project classifier is trained and test data was not loaded for this step. Next: Step 7, model comparison. Standardization supports the conditioning and optimization lessons from [Assignment 2, Q1–Q3 and Q11](./Assigments/assignment_2_1.py).

## 7. Train the minimum useful model comparison

- [x] Create and execute [02_model_comparison.ipynb](./notebooks/02_model_comparison.ipynb), importing shared comparison, evaluation, pipeline, and split utilities.
- [x] Fit hard-majority and prior-probability dummy baselines. Both have validation accuracy 0.4650 and macro F1 0.2116; preserve per-class results/confusions and explain zero-probability clipping versus the prior baseline's log loss.
- [x] Fit L2 multinomial logistic regression with L-BFGS, C=1, l1_ratio=0, tolerance 1e-4, and max_iter=1000. It converges in 42 iterations without warnings; validation accuracy is 0.6000 and macro F1 is 0.5327.
- [x] Fit the nonlinear comparison with a depth-4 Gini decision tree, minimum 5 rows per leaf, and seed 42. Validation accuracy is 0.6350 and macro F1 is 0.4496; healthy-class recall is zero.
- [x] Document model classes, objectives, fitting methods, and assumptions in [MODEL_COMPARISON.md](./reports/MODEL_COMPARISON.md). The tree greedily reduces Gini impurity rather than optimizing logistic regression's objective.
- [x] Save [the comparison table](./reports/model_comparison.csv), [full metrics/settings/diagnostics](./reports/model_comparison.json), local candidate pipelines, validation predictions, and three interpreted plots. Analyze modest train/validation gaps and poor minority recall; do not tune or declare a final selected model.

**Output completed:** four fixed development candidates (including the probability-prior reference), [executed comparison notebook](./notebooks/02_model_comparison.ipynb), and [results report](./reports/MODEL_COMPARISON.md). All 23 tests and fresh-kernel execution pass; offline/scope checks confirm no raw test-table loading and unchanged source/membership hashes. Logistic regression leads initial macro F1, but tuning/selection remains Step 9. Next: Step 8, the math connection. Course connections: lecture Sections 8.3–8.5; [Assignment 3, Q1 and Q10–Q12](./Assigments/assignment_3_3.py). The tree is a practical nonlinear comparison beyond the supplied derivations.

## 8. Connect the classifier to the class math

Complete the explanation first. The implementation exercise below is optional and can follow the core workflow without blocking it.

- [x] Explain `Z = XW + b`, row/sample dimensions (1600 × 27 inputs and three logits per row), softmax, and class ordering in [SOFTMAX_MATH.md](./reports/SOFTMAX_MATH.md).
- [x] Define mean cross-entropy plus `(lambda/2)||W||_F^2`, with unpenalized intercepts. Verify locally that the installed unweighted L-BFGS convention gives lambda=1/(C*n)=0.000625 for C=1 and n=1600.
- [x] Derive `dW = X.T @ (P - Y)/n + lambda*W` and `db = mean(P - Y, axis=0)` through the softmax/log-likelihood chain rule. Connect the matrix residual and mean/sum convention to [Assignment 3, Q10](./Assigments/assignment_3_3.py).
- [x] Explain separability/regularization using [Assignment 3, Q11](./Assigments/assignment_3_3.py), and distinguish likelihood shift-invariance from the symmetric L2 penalty's behavior under reference-class/common-weight shifts.
- [x] **Optional implementation completed:** build [a float64 NumPy classifier](./src/softmax.py) with stable log-softmax and full-batch GD using training-only Armijo backtracking; no JAX installation is required.
- [x] **Optional verification completed:** check all 15 tiny-example parameters with central finite differences (maximum error about 1.95e-11), normalized probabilities, finite extreme-logit loss, shift invariance, unpenalized intercepts, and a simple synthetic learning problem.
- [x] **Optional experiment completed:** use the same training-fitted preprocessing, split, and regularization convention for NumPy and a tighter L-BFGS reference. GD converges in 7,031 iterations; objective gap is about 5e-13 and maximum validation probability gap about 6.2e-7, with identical predicted labels. Save [the numerical summary](./reports/softmax_math_summary.json) and [executed math notebook](./notebooks/02b_softmax_math.ipynb).

**Output completed:** [course-math derivation](./reports/SOFTMAX_MATH.md), a checked NumPy implementation, matched-objective experiment, and fresh-kernel math notebook. All 29 tests pass; source/membership hashes and Step 7 candidate artifacts are unchanged, and no test table was loaded. Next: Step 9, declared tuning/selection. Gradient-check connection: [Assignment 5, Q2](./Assigments/assignment_5.py).

## 9. Tune a small, declared search and select the model

- [x] Preserve the initial fixed-validation comparison and declare [a compact search protocol](./reports/SELECTION_PROTOCOL.json) before execution: logistic `C` in `{0.01, 0.1, 1, 10}` and tree `max_depth` in `{2, 4, 6}` with `min_samples_leaf` in `{1, 5}`, unweighted/balanced variants, and two dummy references. Total: 22 candidates and 132 pipeline fits; no search expansion.
- [x] Adopt stratified 5-fold CV upfront inside the 1,600 development-training rows because one split with 48 healthy validation records cannot establish stable superiority. Use shared seed-42 folds and fresh complete pipelines in each fold; retain the 400-row fixed validation check. Explicit split-seed sensitivity remains Step 10.
- [x] Apply the declared macro-F1 tolerance/simplicity rule to mean CV scores: select the unweighted depth-6 tree with minimum five rows per leaf. Mean CV macro F1 is 0.6060 (fold SD 0.0132); validation macro F1 is 0.6369, accuracy 0.6625. Explain poor validation log loss (2.0644) and per-class behavior without changing the primary metric.
- [x] Compare balanced weighting for every learned configuration. Weighting helps some shallower/strongly regularized models but does not win overall. Keep ordinary argmax decisions; no threshold or calibration search was added.
- [x] Check the bounded results for perfect scores; none occur. Preserve the predictor allowlist and label/ID exclusions, source/membership hashes, and prior model artifacts. Offline execution rejects test-table loading and network access.
- [x] Save [the final development configuration and rationale](./reports/MODEL_SELECTION.md), [complete results and artifact metadata](./reports/model_selection.json), [CSV comparison](./reports/model_selection.csv), and [executed notebook](./notebooks/02c_model_selection.ipynb). The selected development pipeline fits 1,600 rows; all-training refit and test evaluation remain Step 11.

**Output completed:** a selected configuration with a bounded local compute cost, full fold/validation results, and an offline-executed notebook. All 32 tests pass. Test results remain unopened. Next: Step 10, development robustness. Course connections: lecture Section 6.8, [Assignment 3, Q4–Q5](./Assigments/assignment_3_3.py), and the regularization/conditioning work in [Assignment 2, Q9–Q11](./Assigments/assignment_2_1.py).

## 10. Check robustness on development data

- [x] Declare [the robustness protocol](./reports/ROBUSTNESS_PROTOCOL.json), then evaluate the fixed selected configuration on split seeds 42, 43, and 44, keeping model seed 42. Full-model macro F1 ranges from 0.6182 to 0.6432 (mean 0.6328, sample SD 0.0130). Report every seed; original seed-42 membership and selected probabilities are reproduced exactly. Overlapping splits are development diagnostics, not independent holdouts.
- [x] Report original-validation metrics by all eight plant types and six habitats, with group sizes and per-class supports. Flag groups below 30 records or any class support below 10; hydroponic has only 22 records, including two healthy. Preserve [full subgroup results](./reports/robustness_subgroups.csv).
- [x] Compare full and numeric-only predictors with fresh training-fitted preprocessing on each identical split (six fits total). Numeric-only mean macro F1 is 0.6148; full-minus-numeric gains are +0.0118, +0.0194, and +0.0226. Context provides a modest consistent gain in these checks; most performance survives its removal.
- [x] Inspect original validation errors and save directed counts for all six evaluations. The original model calls 46/166 high-stress records moderate and 43/186 moderate records high; four high and 22 moderate records are called healthy, while 20/48 healthy records are flagged stressed. Discuss response delays/false alarms and poor probability quality without asserting real-plant validity.
- [x] Record [the reviewed decision](./reports/ROBUSTNESS_DECISION.md): retain the Step 9 full-feature tree, parameters, preprocessing, and argmax rule. No new tuning, threshold, calibration, weighting, feature, or seed choice is made. Preserve source, saved memberships, Step 9 outputs, and fitted artifacts; test results remain unopened.

**Output completed:** [robustness report](./reports/ROBUSTNESS.md), [complete metrics/settings/memberships/hashes](./reports/robustness.json), [comparison CSV](./reports/robustness.csv), and [offline-executed notebook](./notebooks/02d_robustness.ipynb). All 35 tests pass. Next: Step 11, all-training refit and one-time final test evaluation. The per-class discussion connects to lecture Example 8.4.2 and the base-rate calculation in [Assignment 2, Q5](./Assigments/assignment_2_1.py).

## 11. Refit, freeze, and evaluate on the test split

- [x] Refit the selected full-feature, unweighted depth-6 tree with minimum five rows per leaf and model seed 42 on all 2,000 provided training rows, preserving the selected settings.
- [x] Save [the final protocol](./reports/FINAL_EVALUATION_PROTOCOL.json) before evaluation. Fit hard-majority, prior-probability, and original C=1 logistic reference pipelines on training only. Freeze all four artifacts, preprocessing state, parameters, mappings, feature names, versions, source/code/development hashes, and serialization checks in [the manifest](./reports/final_model_manifest.json) before loading test.
- [x] Perform one audited final stage with network blocked: test table loaded once, after freeze. Preserve a start marker and hash-bound observation checkpoint. [The executed final notebook](./notebooks/03_final_evaluation.ipynb) replays saved evidence with data loading, fitting, model loading, and inference blocked.
- [x] Save all metrics and labeled confusion matrices for the four frozen pipelines. Selected test macro F1 is 0.5853, accuracy 0.6180, balanced accuracy 0.5845, and log loss 1.7668. Per-class recalls are healthy 0.4906, moderate stress 0.6610, and high stress 0.6019.
- [x] Inspect fixed-bin one-vs-rest reliability plots with counts and Wilson uncertainty bars. The selected tree has 14 zero true-label probabilities; its high-stress bin with mean probability 0.983 has observed frequency 0.775 (n=80). Report poor probability quality; no calibrator is fitted.
- [x] Use 2,000 paired ordinary row-bootstrap resamples of saved test predictions, seed 42. Selected 95% percentile intervals are macro F1 [0.5333, 0.6342] and accuracy [0.5760, 0.6600]. Explain conditional synthetic-sample uncertainty and omitted fitting/selection uncertainty.
- [x] Report test class counts 53/236/211 and train/test diagnostics after freeze/prediction. Numeric absolute mean shifts are below 0.10 training SD; category total variations are 0.0445/0.0300/0.0405 with no unseen test categories. Do not infer equivalence or retune from these observations.
- [x] Save [complete final metrics](./reports/final_evaluation.json), [fixed per-record predictions](./reports/final_test_predictions.csv), [CSV comparison](./reports/final_evaluation.csv), plots, and exact provenance. Report lower test than original validation macro F1 and poor log loss without changing the model. Future changes require a newly justified evaluation protocol.

**Output completed:** [frozen final comparison/report](./reports/FINAL_EVALUATION.md), final training-fitted pipelines, complete metrics/provenance, and a fresh-kernel replay notebook. All 41 tests pass. Reusing saved predictions for reporting/bootstrap does not create another selection round. Next: Step 12, local inference. Lecture Section 6.8.1 governs the evaluation boundary.

## 12. Save and use the model locally

- [x] Reuse [the complete frozen selected pipeline](./models/final_selected_pipeline.joblib) without refitting and export [adjacent metadata](./models/final_selected_pipeline.metadata.json) from the frozen manifest. Record runtime versions, dataset revision/source hashes, raw/transformed features, class mapping, seed, parameters, preprocessing state, fit rows, and artifact/manifest hashes.
- [x] Implement [the local CSV entry point](./src/predict.py), returning parsed row order, predicted class, and three explicitly ordered probabilities. Inference requires the pipeline/metadata and project code/environment, with no raw-data or final-test dependencies.
- [x] Reject missing/duplicate/empty headers, empty tables, malformed row widths, nonnumeric numeric values, and infinities. Document frozen median/mode imputation, unknown-category encoding, ignored extras/labels/IDs, no unit conversion, ordinary argmax, and refusal to overwrite outputs.
- [x] Verify a fresh CLI process against the frozen pipeline on a three-row feature-only batch: valid row, missing values, and unseen categories. Labels and all probabilities agree exactly; fitted state and saved artifacts/evidence remain unchanged.
- [x] Save [a valid handcrafted example](./examples/plant_measurements.csv) without target, score, or ID, plus [its prediction](./reports/inference_example_predictions.csv): healthy with probabilities 0.5740/0.3857/0.0404 in healthy/moderate/high order. This is a contract demonstration, not a validated diagnosis.
- [x] Execute [the reproducible verifier](./src/verify_inference.py) with network, dataset loading, and fitting blocked in the fresh subprocess. Save [verification evidence](./reports/inference_verification.json) and [usage/input/output documentation](./reports/INFERENCE.md), including repository-root commands.

**Output completed:** a reusable hash-checked local model/metadata bundle, offline CSV/programmatic inference, example inputs/predictions, and fresh-process exact-match evidence. All 46 tests pass. Final test evidence remains unchanged. Next: Step 13, interpretation/documentation/reproducibility. A hosted service or user interface is outside the current project scope.

## 13. Finish the explanation and reproducibility checks

- [x] Compute raw-column development-validation permutation importance (10 seed-42 shuffles) and aggregated frozen final-tree Gini importance in [the interpretation report](./reports/INTERPRETATION.md). Explain different model/data scopes, correlated/redundant predictors, logistic coefficient instability, and predictive versus causal interpretation.
- [x] Document synthetic/deterministic labels, score leakage exclusions, small minority/subgroup samples, uncertain sensor units/calibration, missing plant conditions, lack of persistent plant/time IDs, poor probability quality, and need for independently labeled external validation.
- [x] Replace the README template with [completed project documentation](./README.md): actual dataset/revision, features/classes, model/design, final metrics/uncertainty, commands, notebook order, repository contents, and limitations. Do not invent a dataset license, sampling frequency, or real-plant validity.
- [x] Document one-time setup/downloads versus offline development, frozen reporting, inference, and reproduction in [LOCAL_SETUP.md](./LOCAL_SETUP.md) and [the reproducibility guide](./reports/REPRODUCIBILITY.md). Preserve final hash bindings by regenerating development in disposable copies.
- [x] Restart and run all six notebooks from top to bottom in fresh offline kernels, save updated executed notebooks, and retain visible guards/audits. Review labeled axes/classes, supports, and accompanying interpretations. All six pass without reopening test.
- [x] Reproduce all 22 search candidates, validation metrics, and six robustness evaluations from local training data; replay final metrics exactly from fixed predictions. In a separate clean process, refit the selected tree on all 2,000 training rows and verify exact preprocessing, tree structure/values, and training probabilities. No training download or new test inference occurs.
- [x] Save [machine-readable reproduction evidence](./reports/reproducibility.json) with notebook executions, exact-match checks, interpreter, and original protected hashes. Confirm the selected parameters, raw/transformed features, class order, seed, revision, model artifacts, and final reporting agree. Original model/data/report bytes remain unchanged.
- [x] Review and save a local project Git checkpoint containing intentional source, tests, protocols, reports, final saved predictions, examples, and executed notebooks. Keep raw/processed data, fitted models, figures, temporary copies, caches, and environments ignored. No remote publication is part of this step.

**Output completed:** a reproducible local project, interpreted/limited final report, six freshly executed notebooks, verified frozen evidence, and an intentional local checkpoint. All 47 tests pass, `pip check` reports no broken requirements, and all six notebooks reproduce offline. Core Steps 1–13 are complete. Lecture Appendix C.6–C.8 explains reproducibility and the expectation to interpret outputs.

## Optional extensions after the core workflow works

| Extension | Final status |
| --- | --- |
| Optimizer experiment | Explicitly deferred; the optional NumPy/L-BFGS equivalence experiment already covers the core math verification. |
| Generative LDA/GDA comparison | Explicitly deferred; no new model selection is justified on the used final test set. |
| PCA experiment | Explicitly deferred; not required for the selected tabular workflow. |
| Small neural network | Explicitly deferred; outside the bounded completed core experiment. |

The unchecked implementation boxes below describe these deferred ideas, not incomplete core requirements.

Mark each extension as completed or explicitly deferred. None is required to finish the core classification project, and all model comparisons must stay within the development-data protocol if the final test has not yet been opened.

- [ ] **Optimizer experiment:** compare full-batch GD, mini-batch SGD, momentum, and Adam on the same softmax problem. Tune learning rates separately, compare equal sample-evaluation budgets, and warm up JAX before timing. Use [Assignment 4, Q4–Q10](./Assigments/assignment_4_2.py) and lecture Chapter 10; start with a much smaller search than the assignment's repeated simulations.
- [ ] **Generative comparison:** try shrinkage LDA/GDA on numeric features and compare with softmax. Study covariance conditioning and explicitly state the Gaussian/shared-covariance assumptions. Avoid an unregularized full covariance over redundant one-hot features. Use [Assignment 4, Q1–Q3](./Assigments/assignment_4_2.py) and lecture Chapter 9.
- [ ] **PCA experiment:** fit standardization and PCA on training folds only; visualize the leading numeric sensor directions and compare validation classification with/without PCA. Choose component count using development results, since retained variance does not guarantee retained class information. Use [Assignment 5, Q7–Q10](./Assigments/assignment_5.py) and lecture Sections 13.2–13.5.
- [ ] **Small neural network:** only if useful for the learning objective or a demonstrated modeling gap, try one or two small ReLU hidden layers with regularization and early stopping. Keep CPU training bounded and compare against simpler models. Use [Assignment 5, Q1–Q6](./Assigments/assignment_5.py) and lecture Chapters 11–12.

The PDE/reduced-order-model exercises, deep residual networks, and generative models are useful course material but do not address a necessary part of this small tabular classification task.

## Course reference map

The assignments are Colab-exported Python files with notebook-only installation syntax and extensive top-level experiments. Read and adapt individual ideas; do not import or run the whole files as project modules.

| Source | What to carry into this project |
| --- | --- |
| [Assignment 2](./Assigments/assignment_2_1.py), Q1–Q3, Q5–Q6, Q9–Q11 | Gradient descent, conditioning, base rates, covariance, and regularization |
| [Assignment 3](./Assigments/assignment_3_3.py), Q1–Q6, Q10–Q12 | Generalization gaps, validation selection, sparsity/shrinkage, cross-entropy, and separability |
| [Assignment 4](./Assigments/assignment_4_2.py), Q1–Q10 | GDA assumptions, covariance stability, mini-batches, learning-rate schedules, and optimizer comparisons |
| [Assignment 5](./Assigments/assignment_5.py), Q1–Q10 | Gradient checks, neural-network training, and optional PCA |
| [Lecture notes](./documents/COE379L_lecture_notes%20%281%29.pdf), Chapters 1, 4, 6–10, 12–13, Appendix C | Model/objective/optimizer framing, statistical evaluation, optional extensions, and local reproducibility |

**Core completion:** Steps 1–13 now provide the baseline/math comparison, bounded selection, development robustness, one-time final evaluation, local inference, interpretation, and reproducibility checkpoint. The four optional extensions remain explicitly deferred.
