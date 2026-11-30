"""Compare the frozen pipeline with guarded offline inference in a fresh process."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.data import sha256
from src.pipeline import predict_class_probabilities
from src.predict import DEFAULT_MODEL, export_metadata, read_input_csv
from src.schema import CATEGORICAL_FEATURES, CLASSES, NUMERIC_FEATURES


def verify_inference():
    reports = PROJECT_ROOT / "reports"
    protected = sorted(path for path in reports.glob("final*") if path.is_file())
    protected += sorted((PROJECT_ROOT / "models").glob("*.joblib"))
    before = {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in protected}
    with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")), patch("socket.create_connection", side_effect=AssertionError("Network forbidden")):
        metadata_path = export_metadata()
        original = joblib.load(DEFAULT_MODEL)
        original_hash = joblib.hash(original)
        sample = read_input_csv(PROJECT_ROOT / "examples/plant_measurements.csv")
        batch = pd.concat([sample, sample, sample], ignore_index=True)
        batch.loc[1, NUMERIC_FEATURES[0]] = np.nan
        batch.loc[1, CATEGORICAL_FEATURES[0]] = pd.NA
        for name in CATEGORICAL_FEATURES:
            batch.loc[2, name] = "__unseen_verification__"
        expected_labels = original.predict(batch)
        expected_probabilities = predict_class_probabilities(original, batch)
        with tempfile.TemporaryDirectory() as directory:
            input_path, output_path = Path(directory) / "inputs.csv", Path(directory) / "predictions.csv"
            batch.to_csv(input_path, index=False)
            code = """import runpy, sys
from unittest.mock import patch
sys.argv[0] = 'src.predict'
with patch('socket.socket.connect', side_effect=AssertionError('Network forbidden')), patch('socket.create_connection', side_effect=AssertionError('Network forbidden')), patch('src.data.load_split', side_effect=AssertionError('Dataset loading forbidden')), patch('src.splits.load_development_split', side_effect=AssertionError('Dataset loading forbidden')), patch('sklearn.pipeline.Pipeline.fit', side_effect=AssertionError('Fitting forbidden')):
    runpy.run_module('src.predict', run_name='__main__')
"""
            completed = subprocess.run([sys.executable, "-c", code, "--input", str(input_path), "--output", str(output_path)],
                                       cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=60, check=False)
            if completed.returncode:
                raise RuntimeError(f"Fresh-process inference failed: {completed.stderr}")
            actual = pd.read_csv(output_path, converters={f"probability_{label}": float for label in CLASSES})
        np.testing.assert_array_equal(actual.predicted_class.to_numpy(), expected_labels)
        np.testing.assert_array_equal(actual.loc[:, [f"probability_{label}" for label in CLASSES]].to_numpy(), expected_probabilities.to_numpy())
        if actual.row_number.tolist() != [1, 2, 3] or original_hash != joblib.hash(original):
            raise AssertionError("Inference changed row order or fitted state.")
    after = {path.relative_to(PROJECT_ROOT).as_posix(): sha256(path) for path in protected}
    if before != after:
        raise AssertionError("Inference changed frozen models or final evaluation evidence.")
    example = actual.iloc[[0]]
    example.to_csv(reports / "inference_example_predictions.csv", index=False)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    summary = {"status": "offline local inference verified", "interpreter": sys.executable,
               "metadata": metadata_path.relative_to(PROJECT_ROOT).as_posix(), "metadata_sha256": sha256(metadata_path),
               "model_sha256": sha256(DEFAULT_MODEL), "bundle_metadata": metadata,
               "fresh_process_returncode": completed.returncode, "fresh_process_stderr": completed.stderr,
               "network_blocked": True, "dataset_loading_blocked_in_fresh_process": True,
               "fitting_blocked_in_fresh_process": True, "verification_rows": len(batch),
               "cases": ["valid feature-only row", "missing numeric and categorical values", "unseen categories"],
               "predicted_labels_match_exactly": True, "probabilities_match_exactly": True,
               "fitted_state_unchanged": True, "protected_artifacts_unchanged": before,
               "example_input": "examples/plant_measurements.csv",
               "example_output": "reports/inference_example_predictions.csv", "example_prediction": example.to_dict("records")[0]}
    (reports / "inference_verification.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(example.to_csv(index=False, lineterminator="\n"), end="")
    return summary


if __name__ == "__main__":
    verify_inference()
