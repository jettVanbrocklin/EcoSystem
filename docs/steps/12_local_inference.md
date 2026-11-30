# Step 12 Run local inference

[All step guides](./README.md)

## 1 Goal

Make the frozen model usable on new predictor rows through a local CSV command and Python API. Loading and prediction must preserve the training transformations and require neither network access nor the original dataset.

## 2 How the goal was reached

The implementation reused the unchanged final preprocessing/classifier artifact. It exported adjacent metadata from the frozen manifest, recording software versions, dataset revision/source hashes, raw/transformed feature names, class mapping, seed, settings, fitted state, and artifact identity.

The loader verifies the artifact SHA-256 before deserialization and checks runtime versions, feature/class mappings, classifier parameters, and preprocessing state. The inference bundle depends on the model, metadata, project code, and recorded environment; it does not load raw data, saved splits, or final test predictions.

The input contract requires all eleven predictor columns in any order. It preserves training-fitted numeric median and categorical mode imputation, ignores unseen categories through the fitted one-hot encoder, and drops extra columns including labels and IDs. It rejects missing/duplicate/empty headers, malformed row widths, empty inputs, nonnumeric sensor values, and infinities. It does not convert units or fit new preprocessing.

Output contains a one-based parsed `row_number`, predicted class, and healthy/moderate/high probability columns in fixed order. Decisions retain the estimator's ordinary argmax behavior. Existing output files are refused rather than overwritten.

A handcrafted feature-only example predicted healthy, with probabilities approximately 0.5740, 0.3857, and 0.0404. The row has no observed target, score, or ID; this demonstrates the interface rather than validating a diagnosis.

A verifier compared the frozen pipeline in its process with the CLI in a fresh subprocess on valid, missing-value, and unseen-category cases. The subprocess blocked network access, dataset loading, and fitting. Labels and probabilities matched exactly, fitted state was unchanged, and frozen model/final-evidence hashes were preserved.

## 3 Why this step is needed in the pipeline

A notebook experiment is not yet a reusable prediction interface. New inputs need the exact same transforms, column definitions, and class mapping as training; independently reconstructing them can silently change predictions.

Packaging the complete pipeline with metadata turns the model into a repeatable local tool and makes errors understandable. The fresh-process check demonstrates that prediction depends on saved artifacts rather than hidden notebook state. The final evaluation's synthetic-data and calibration limits still apply to every inference output.

## 4 Repository resources

| Resource | What to look for |
| --- | --- |
| [Inference entry point](../../src/predict.py) | CSV validation, metadata export, model checks, Python API, and output contract. |
| [Inference guide](../../reports/INFERENCE.md) | Repository-root commands, missing/unseen-value behavior, example, and API use. |
| [Frozen model](../../models/final_selected_pipeline.joblib) and [adjacent metadata](../../models/final_selected_pipeline.metadata.json) | Local saved bundle used for prediction. |
| [Example input](../../examples/plant_measurements.csv) and [saved output](../../reports/inference_example_predictions.csv) | Valid input without labels/ID and its exact prediction. |
| [Verifier](../../src/verify_inference.py) and [evidence](../../reports/inference_verification.json) | Fresh-process exact-match and offline checks. |
| [Inference tests](../../tests/test_predict.py) | Input handling, artifact integrity, ignored extras, and output-overwrite protection. |
