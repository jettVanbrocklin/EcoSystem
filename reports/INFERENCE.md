# Local inference - Step 12

The frozen selected model is a complete preprocessing-plus-classifier pipeline fitted on all 2,000 training records: an unweighted depth-6 Gini decision tree with minimum five rows per leaf, seed 42. Step 12 adds inference without changing the artifact or final evaluation evidence. This is an educational synthetic-data model; its probabilities are not calibrated real-plant risk estimates.

## Run locally

From the repository root, using the existing recorded environment:

```powershell
& ../.venv/Scripts/python.exe -m src.predict --export-metadata
& ../.venv/Scripts/python.exe -m src.predict --input examples/plant_measurements.csv
```

The first command exports [adjacent inference metadata](../models/final_selected_pipeline.metadata.json) from [the frozen manifest](./final_model_manifest.json). Repeating it verifies identical metadata without rewriting it. Inference loads [the final selected pipeline](../models/final_selected_pipeline.joblib) and that metadata only; it does not require raw data, development splits, test predictions, or final-report dependencies. Keep the repository's importable [source package](../src/) and recorded environment available.

To save predictions for your own CSV:

```powershell
& ../.venv/Scripts/python.exe -m src.predict --input measurements.csv --output predictions.csv
```

Omitting `--output` writes CSV to stdout. An output filename must be new; existing files are never overwritten. Optional `--model` and `--metadata` arguments select another copy of the frozen bundle. By default metadata is adjacent to the model, using the model basename with `.metadata.json`.

The loader checks the model SHA-256 before deserialization, the four runtime package versions, feature and class mappings, classifier parameters, transformed names, and fitted preprocessing state. The adjacent metadata records package versions, dataset revision/source hashes, seed, selection settings, fit-row count, feature names, class mapping, and the original manifest hash. It can travel with an unchanged copy of the model; the default model path remains repository-relative.

## Input and output contract

Every input row must supply all eleven named columns, in any column order:

| Type | Required columns |
| --- | --- |
| Numeric or missing | `air_humidity_pct`, `soil_humidity_pct`, `ethylene_ppm`, `co2_ppm`, `o2_ppm`, `ldr_on_plant`, `leaf_color_index`, `temperature_c` |
| Categorical or missing | `plant_type`, `habitat`, `season` |

Use the original recorded numeric scales and category spelling/case. [The boundary report](./DATA_BOUNDARIES.md) documents units and uncertain gas-reading meanings; no unit conversion or clipping occurs during inference. The [handcrafted example](../examples/plant_measurements.csv) uses valid in-range measurements and known context values. It has no target, score, or ID and does not carry an observed health label.

- All required columns must exist, even when an individual value is missing. Empty values and pandas' standard CSV missing-value tokens are imputed using frozen training medians for numeric fields and frozen most-frequent values for categorical fields.
- Unseen categorical values are accepted by the fitted one-hot encoder and contribute zeros for that categorical block. The encoder is never refitted.
- Extra fields, including `health_class`, `health_score`, and `record_id`, are ignored by the feature allowlist and are not copied into predictions.
- Duplicate/empty headers, missing predictors, empty input tables, inconsistent field counts, nonnumeric numeric values, and infinite measurements produce errors. Numeric input validity is not biological or sensor-domain validation.
- Output preserves parsed input-row order through a one-based `row_number`, followed by `predicted_class`, `probability_healthy`, `probability_moderate_stress`, and `probability_high_stress`. Blank physical CSV lines are skipped; row numbers refer to parsed measurement rows.
- Decisions use the frozen estimator's ordinary argmax behavior. No threshold or calibration is applied, and class probabilities sum to one.

## Verified example

[Saved example output](./inference_example_predictions.csv):

```csv
row_number,predicted_class,probability_healthy,probability_moderate_stress,probability_high_stress
1,healthy,0.5739910313901345,0.38565022421524664,0.04035874439461883
```

This demonstrates the input/output contract, not a verified plant-health diagnosis. The example's leaf-frequency probabilities carry the same probability-quality limitations described in [the final evaluation](./FINAL_EVALUATION.md).

Programmatic use:

```python
from src.predict import load_model, predict_rows, read_input_csv

pipeline = load_model()
rows = read_input_csv("examples/plant_measurements.csv")
predictions = predict_rows(rows, pipeline)
print(predictions)
```

## Offline and fresh-process verification

```powershell
& ../.venv/Scripts/python.exe -m src.verify_inference
& ../.venv/Scripts/python.exe -m unittest discover -s tests -v
```

[The verifier](../src/verify_inference.py) loads the original frozen pipeline in its own process, predicts a three-row feature-only batch, then runs [the CSV entry point](../src/predict.py) in a fresh subprocess using the same interpreter. The subprocess blocks network connections, dataset loaders, and pipeline fitting. Cases cover the valid example, missing numeric/categorical values, and unseen categories. Predicted labels and all three probabilities match exactly. The original fitted state, all saved model bytes, and Step 11 report/evidence hashes remain unchanged; no test data is reopened or evaluated.

[The verification summary](./inference_verification.json) saves interpreter, complete bundle metadata, checksums, cases, exact-match checks, and the example prediction. Step 11 had already verified saved-versus-original-fit probabilities before test access; this fresh-process check extends that serialization chain to the local CLI. All 46 tests pass, including inference integrity/input/output checks.

Step 12 is complete. Step 13 remains interpretation, final documentation, and reproducibility review.
