# Reproducibility and completed workflow - Step 13

The final evaluation is a completed, frozen stage. Its artifacts, parameters, feature/class mappings, dataset revision, saved predictions, and original observation checkpoint must continue to describe the same run. Regenerating development summaries in place would change files referenced by the final manifest, even when scores reproduce. The reproducibility command therefore uses disposable copies and never reopens the final test table.

## One-time setup and acquisition

See [LOCAL_SETUP.md](../LOCAL_SETUP.md) for the verified Windows/Python 3.11.5 environment, pinned dependencies, local kernel registration, raw snapshot acquisition, and stage-specific commands. Installing packages and downloading the pinned dataset initially require network access. The analysis, training, reporting, inference, and checks below use installed packages and saved local files.

Initial acquisition is explicit (`python -m src.download_data`) and records revision `d7b9f23bce2f5cf02c3be85c38506cf386d9d0b2`. No training command implicitly downloads data. The source snapshot declares no license at this revision. Generated raw/processed data, fitted models/adjacent metadata, figures, caches, and local environments remain ignored by Git. Preserve the local model/evidence bundle separately; a clone alone does not contain ignored fitted artifacts.

## Complete offline reproduction

From the repository root:

```powershell
& ../.venv/Scripts/python.exe -m src.reproduce_project
```

Add `--update-notebooks` to copy successful, freshly executed notebooks back to the repository. The command uses the recorded interpreter and **EcoSystem (local CPU)** kernel. Each notebook gets a new kernel and runs every cell in order, with cleared prior outputs. A visible guard blocks network connections and rejects any test-table loading; the final notebook additionally forbids model loading, fitting, and inference while replaying saved predictions.

The command creates two disposable folders under the ignored project cache:

1. **Development regeneration:** copy local source, raw snapshot, saved memberships, reports, and models, then execute the audit, fixed comparison, math verification, selection, and robustness notebooks in order. These kernels load only the raw training table. They regenerate EDA/preprocessing, fit the original candidates, verify softmax numerics, reproduce all 22 declared search configurations, and reproduce all six robustness evaluations. The selected configuration and validation metrics must agree exactly; CV score aggregates must agree within absolute tolerance 1e-12.
2. **Frozen final replay:** use a separate copy of the original hash-bound evidence and dependencies, then execute the final notebook from its saved checkpoint. All four models' final metrics, calibration diagnostics, and bootstrap intervals must reproduce exactly without fitting, new inference, or test-table loading.
3. **Clean-process all-training refit check:** in the replay copy, fit a new tree on the 2,000 raw training rows with the frozen settings. Compare preprocessing, tree structure/thresholds/values, training labels, and every training probability exactly against the frozen selected pipeline. Do not save over a frozen artifact or predict on the test table.

Original raw/processed files, model files/metadata, and reports are hash-checked before and after. Only the requested notebook outputs and the new reproducibility summary are saved back. The temporary targets are checked to remain within the project cache before cleanup. A failure stops the process and is reported rather than silently accepting a changed result.

[The machine-readable evidence](./reproducibility.json) records each notebook's fresh execution, duration, cell count, executed hash, offline/test-access audit, clean-process refit result, selected configuration, exact-match checks, and original protected hashes. Absolute cache paths or timing/environment timestamps may differ across executions; those are not model-result changes.

## Notebook order and interpretation review

| Order | Notebook | Interpretation carried with outputs |
| --- | --- | --- |
| 1 | [Data audit](../notebooks/01_data_audit.ipynb) | Labeled EDA figures, score leakage, units, class imbalance, correlations, and preprocessing checks |
| 2 | [Fixed comparison](../notebooks/02_model_comparison.ipynb) | Class-ordered confusion matrices, train/validation metrics, minority recall, and probability baselines |
| 3 | [Softmax math](../notebooks/02b_softmax_math.ipynb) | Gradient checks, objective/probability agreement, convergence axes, and optimizer-only interpretation |
| 4 | [Declared selection](../notebooks/02c_model_selection.ipynb) | Candidate labels, macro F1/fold SD, fixed validation, simplicity rule, and log-loss tradeoff |
| 5 | [Robustness](../notebooks/02d_robustness.ipynb) | All seeds, paired feature ablation, subgroup supports, stress errors, and probability limitations |
| 6 | [Final evidence replay](../notebooks/03_final_evaluation.ipynb) | True/predicted class axes, class supports, intervals, fixed-bin reliability counts, and post-freeze distribution differences |

Earlier notebooks retain the conclusions available at their numbered stage, including historical handoffs. [The README](../README.md) and highest completed section of [the project report](./PROJECT_REPORT.md) describe the final state. Figures use named axes and class labels, and their accompanying prose explains scope and practical limits. [The interpretation report](./INTERPRETATION.md) adds development-only permutation and final-tree training-importance plots; the analysis does not select features or change the model.

## Additional checks

```powershell
& ../.venv/Scripts/python.exe -m src.interpret_model
& ../.venv/Scripts/python.exe -m src.verify_inference
& ../.venv/Scripts/python.exe -m unittest discover -s tests -v
& ../.venv/Scripts/python.exe -m pip check
```

Inference verifies adjacent metadata and compares valid/missing/unseen-category examples in a fresh process with network, dataset loading, and fitting blocked. [The inference evidence](./inference_verification.json) and [usage guide](./INFERENCE.md) document the unchanged model. Tests use synthetic fixtures and do not reevaluate the real test table. Metadata consistency checks bind the selected parameters, 11 raw/27 transformed features, class order, seed, revision, and final artifact identity across selection, robustness, final metrics, and inference.

The project checkpoint includes source, tests, protocols, reports, final saved predictions, feature-only examples, and executed notebooks. It excludes raw/processed data, fitted artifacts, generated figures, kernel registrations, credentials, caches, and environments through the established ignore rules. Optional optimizer comparisons, GDA/LDA, PCA, and neural-network extensions are explicitly deferred; they are not unfinished core requirements.

[Repository attributes](../.gitattributes) disable automatic newline conversion for provenance-bearing source, reports, notebooks, examples, and data/model paths. Their recorded bytes must survive checkout unchanged: a platform newline rewrite would invalidate SHA-256 bindings even when parsed content is identical. Staged Git blobs are checked against the working-file bytes before the checkpoint.

The reproducibility result is conditional on the recorded Windows environment and synthetic snapshot. It does not establish field validity, causal interpretation, independent plant sampling, or prospective performance. See [the complete limitations](./INTERPRETATION.md).
