# Plant health classification

A reproducible local CPU experiment that predicts `health_class` from eight simulated environmental readings and three context fields. The core workflow (Steps 1–13) includes data auditing, leakage-safe preprocessing, baseline comparisons, a checked NumPy softmax implementation, bounded model selection, development robustness, one final test evaluation, and offline CSV inference.

For an explanation of each stage, see [the thirteen step guides](./docs/steps/README.md). Each separate document covers its goal, methods, role in the pipeline, and links to the relevant repository resources.

The selected model is an **unweighted depth-6 Gini decision tree with minimum five rows per leaf**, seed 42. Its complete pipeline was fitted on all 2,000 training records and frozen before evaluating the 500-record test split once. This is an educational synthetic-data experiment, not validated real-plant diagnosis; the tree's probabilities are poorly calibrated.

## Results

| Frozen model | Test macro F1 | Accuracy | Balanced accuracy | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Selected tree | **0.5853** | **0.6180** | **0.5845** | 1.7668 |
| Hard majority | 0.2138 | 0.4720 | 0.3333 | 19.0310 |
| Prior probabilities | 0.2138 | 0.4720 | 0.3333 | 0.9573 |
| C=1 logistic reference | 0.4634 | 0.5600 | 0.4559 | **0.8223** |

Selected-model 95% percentile bootstrap intervals are **0.5333–0.6342 for macro F1** and **0.5760–0.6600 for accuracy**, conditional on the fixed model and synthetic test sample. Recall is 0.4906 for healthy (53 records), 0.6610 for moderate stress (236), and 0.6019 for high stress (211). Fourteen predictions assign zero probability to the true label. The better macro F1 does not make the tree's probabilities calibrated risk estimates.

See [the final evaluation](./reports/FINAL_EVALUATION.md), [full metrics](./reports/final_evaluation.json), [fixed test predictions](./reports/final_test_predictions.csv), and [frozen manifest](./reports/final_model_manifest.json). Test results are final reporting evidence; no tuning follows them.

## Setup and quick inference

Run PowerShell from this repository root. The verified environment is Python 3.11.5, one directory above the repository:

```powershell
& ../.venv/Scripts/python.exe -m pip install -r requirements.txt
& ../.venv/Scripts/python.exe -m pip check
& ../.venv/Scripts/python.exe -m src.predict --export-metadata
& ../.venv/Scripts/python.exe -m src.predict --input examples/plant_measurements.csv
```

Installation requires network access. Inference uses the already-installed environment, [the saved pipeline](./models/final_selected_pipeline.joblib), [adjacent metadata](./models/final_selected_pipeline.metadata.json), and project code; no raw data or network access is needed. Model/data files are local ignored outputs, not bundled in a Git clone. Preserve or restore the frozen local bundle for verification/inference. The initial-stage commands in [LOCAL_SETUP.md](./LOCAL_SETUP.md) document a fresh project's execution order, not a reset of this completed evaluation. To create an environment on another computer, use `py -3.11 -m venv ../.venv` first.

For another input file, use `--input measurements.csv --output predictions.csv`. Output files must be new; omitting `--output` writes CSV to stdout. [The feature-only example](./examples/plant_measurements.csv) predicts healthy with probabilities approximately 0.5740/0.3857/0.0404 in healthy/moderate/high order. This example has no independently observed health label. See [the inference guide](./reports/INFERENCE.md) for the Python API, optional bundle paths, and full error/missing-value behavior.

## Dataset and features

The pinned source is [soumikmahato/plant-health-points-synthetic](https://huggingface.co/datasets/soumikmahato/plant-health-points-synthetic), revision `d7b9f23bce2f5cf02c3be85c38506cf386d9d0b2`. It provides 2,000 training and 500 test records. Acquisition preserves original bytes, source documentation, URLs, revision, and SHA-256 hashes in [snapshot metadata](./reports/dataset_snapshot.json). The saved source declares no license at this revision; no reuse license is inferred.

Observed plant types are aloe vera, basil, lettuce, mint, pothos, rose, snake plant, and tomato. These are simulated records, not independently observed plants. No persistent individual-plant ID or measurement timestamp establishes sampling frequency or longitudinal independence.

| Required predictor | Meaning / recorded scale |
| --- | --- |
| `air_humidity_pct` | Relative humidity, % |
| `soil_humidity_pct` | Simulated soil moisture, %; calibration unspecified |
| `ethylene_ppm` | Simulated gas reading; physical unit not independently confirmed |
| `co2_ppm` | Simulated gas reading; physical unit not independently confirmed |
| `o2_ppm` | Simulated gas reading; despite its name, physical unit remains uncertain |
| `ldr_on_plant` | Simulated light-dependent-resistor reading, 0–1023; not lux |
| `leaf_color_index` | Simulated greenness/color index, 0–100 |
| `temperature_c` | Temperature, degrees Celsius |
| `plant_type` | Plant context category |
| `habitat` | Growing context category |
| `season` | Seasonal category |

All eleven columns must be present in CSV input, in any order. Blank values use frozen training medians/modes; unknown context values are ignored by the fitted one-hot encoder. Output preserves parsed data-row order as `row_number`, followed by `predicted_class` and `probability_healthy`, `probability_moderate_stress`, `probability_high_stress`. Extra columns are ignored. Nonnumeric or infinite sensor inputs and malformed/empty CSVs fail clearly; units are never converted.

The target classes are `healthy`, `moderate_stress`, and `high_stress`. Development-training score ranges are respectively 80–100, 55–79, and 0–54, documenting synthetic label-generation/leakage evidence rather than independent diagnoses. Both label columns (`health_class`, `health_score`) and `record_id` are excluded from predictors. [The boundary report](./reports/DATA_BOUNDARIES.md) explains units, allowlists, IDs, and independence limits.

## Development and interpretation

The provided training table has a fixed seed-42 stratified 1,600/400 development split. Every fit learns a fresh allowlist/imputation/standardization/one-hot pipeline from its fit partition only. Macro F1 is primary; candidates within 0.005 of the best score follow a predeclared simplicity order. The declared 22-candidate search uses five shared stratified folds within development-train; validation is a development check. Ordinary argmax decisions are retained.

The initial lecture-aligned model is L2 multinomial logistic regression (cross-entropy objective, L-BFGS fitting). [The softmax derivation and NumPy experiment](./reports/SOFTMAX_MATH.md) connect model, objective, gradients, and optimization to the coursework and verify numerical agreement with a matched library objective. The selected tree instead uses greedy Gini reduction, not the logistic objective.

[Development robustness](./reports/ROBUSTNESS.md) reports every split seed (42, 43, 44), subgroup supports, and paired full/numeric-only comparisons. Full-model macro F1 ranges from 0.6182 to 0.6432; context adds a modest consistent gain. [Interpretation](./reports/INTERPRETATION.md) compares development-validation raw-column permutation effects with final-tree Gini importance. These are predictive associations, not biological causes. Correlated/redundant predictors can share importance and destabilize individual logistic coefficients; small Pearson correlations do not establish independence.

## Reproduce and review

After initial acquisition/setup, commands are offline:

```powershell
& ../.venv/Scripts/python.exe -m src.verify_inference
& ../.venv/Scripts/python.exe -m src.interpret_model
& ../.venv/Scripts/python.exe -m src.reproduce_project
& ../.venv/Scripts/python.exe -m unittest discover -s tests -v
```

[The reproducibility workflow](./reports/REPRODUCIBILITY.md) reruns development notebooks from local training data in a disposable copy, replays frozen final evidence in a separate copy, and checks an exact all-training refit without reopening test. It preserves the original hash-bound models, source data, and evaluation evidence. `--update-notebooks` also saves freshly executed notebooks after successful checks. Individual development commands overwrite generated development outputs; do not run them in place over a frozen run. [LOCAL_SETUP.md](./LOCAL_SETUP.md) documents acquisition, initial training/search, kernel setup, final-stage creation, cached reporting, and inference in order.

All **47 tests**, all **six fresh-kernel notebook executions**, and dependency validation passed. [The reproduction evidence](./reports/reproducibility.json) confirms exact development/final-metric agreement and an exact final-tree refit using training rows only. The core workflow is complete; optional extensions remain deferred.

| Notebook | Purpose |
| --- | --- |
| [01_data_audit](./notebooks/01_data_audit.ipynb) | Environment, snapshot/schema, boundaries, training-only EDA and preprocessing |
| [02_model_comparison](./notebooks/02_model_comparison.ipynb) | Fixed dummy, logistic, and nonlinear comparisons |
| [02b_softmax_math](./notebooks/02b_softmax_math.ipynb) | Derivation checks and matched NumPy/library optimization |
| [02c_model_selection](./notebooks/02c_model_selection.ipynb) | Declared search and development selection |
| [02d_robustness](./notebooks/02d_robustness.ipynb) | Split, context-ablation, subgroup, and error checks |
| [03_final_evaluation](./notebooks/03_final_evaluation.ipynb) | Saved-evidence replay, uncertainty, reliability, and distribution reporting |

## Repository and evidence

| Location | Contents |
| --- | --- |
| [src/](./src/) | Shared local data, pipeline, modeling, diagnostics, inference, and reproduction commands |
| [tests/](./tests/) | Synthetic fixtures and focused metric/pipeline/boundary/inference checks |
| [docs/steps/](./docs/steps/) | Separate explanations of all thirteen completed pipeline steps |
| [examples/](./examples/) | Feature-only inference input |
| [data/raw/](./data/raw/) | Local preserved snapshot, source card, and manifest (ignored) |
| [data/processed/](./data/processed/) | Local memberships and intermediate predictions (ignored) |
| [models/](./models/) | Local fitted pipelines and adjacent inference metadata (ignored) |
| [reports/](./reports/) | Project explanation, protocols, provenance, metrics, saved final predictions, and verification evidence |
| [reports/figures/](./reports/figures/) | Regenerable figures (ignored; embedded in executed notebooks) |

[The project report](./reports/PROJECT_REPORT.md), [progress checklist](./ATTACK_PLAN.md), [requirements](./requirements.txt), and [environment record](./reports/environment.json) provide the full course/reproducibility trail. Preserve the final manifest, artifacts, prediction checkpoint, and frozen development dependencies together. A revised model needs a new evaluation protocol rather than repeated tuning on this test set.

## Limitations and deferred work

Synthetic deterministic labels, uncertain sensor calibration/units, small minority/subgroup counts, and random-split evaluation limit the conclusions. Environmental fields omit disease, pests, root damage, and visual symptoms. There is no validated real-plant diagnosis, causal explanation, calibrated intervention policy, or proof of generalization across plants, hardware, sites, or time. Independent field measurements, independent labels, sensor validation, and prospective external evaluation are required before such claims. [The interpretation report](./reports/INTERPRETATION.md) develops these limitations and the probability-quality tradeoff.

Optional optimizer comparisons, LDA/GDA, PCA, and a neural network are explicitly deferred. The completed core project needs no hosted service, paid API, GPU, or deployment.
