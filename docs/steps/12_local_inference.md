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

## 5 Glossary

- **Inference:** Applying an already fitted model to inputs to obtain predictions, without learning new model parameters.
- **CLI:** Command-line interface, the way to run the prediction tool with arguments in a terminal.
- **API:** Application programming interface; here, Python functions that other code can call to load the model and predict rows.
- **CSV:** Comma-separated values, a text table whose header names the input columns.
- **JSON:** JavaScript Object Notation, a text format for named fields, lists, and nested records; it stores the adjacent model metadata.
- **Frozen pipeline or bundle:** The saved preprocessing/classifier object, together with its metadata, used without refitting.
- **Metadata:** Information describing the saved model, including feature names, classes, versions, fitting settings, and checksums.
- **SHA-256:** A file-fingerprint algorithm used to detect whether the saved model's bytes differ from those recorded in metadata.
- **Serialization and deserialization:** Saving a fitted software object and reconstructing it from the saved representation. Deserialization is the loading direction.
- **Runtime:** The interpreter and software packages actually executing the inference code.
- **Input contract:** The required columns, accepted value types, and defined handling of missing or invalid values.
- **Imputation, median, and mode:** Filling missing values using the saved numeric middle value or most frequent category learned during training.
- **One-hot encoding and unseen category:** Categories become separate indicator columns. A value absent from fitting is unseen; the selected encoder ignores it by producing zeros for that field's learned indicators.
- **Parsed row:** A measurement row recognized by the CSV reader. Its output row number refers to parsed rows, not every physical line of the file.
- **Argmax:** Returning the class with the largest predicted probability, using the estimator's existing tie rule.
- **Fresh process or subprocess:** A newly started program with its own memory, used here to verify that loading and prediction do not depend on the parent process's variables.
- **Fitted state:** Learned values such as medians, scaling statistics, encoder categories, and tree splits that must remain unchanged during prediction.
- **Calibration:** Agreement of probabilities with real observed class frequencies. Probabilities summing to one is necessary for a forecast but does not establish calibration.
- **Artifact integrity:** Agreement between a saved object's recorded identity and its current bytes and settings; it is different from scientific or diagnostic validity.
