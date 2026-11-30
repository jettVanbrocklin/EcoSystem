"""Inference input, artifact integrity, and output-contract checks."""

import importlib.metadata
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.data import sha256
from src.pipeline import build_model_pipeline, preprocessing_state
from src.predict import RUNTIME_PACKAGES, load_model, main, predict_rows, read_input_csv
from src.schema import CATEGORICAL_FEATURES, CLASSES, FEATURES, NUMERIC_FEATURES


def sample():
    X = pd.DataFrame({name: np.arange(9, dtype=float) for name in NUMERIC_FEATURES})
    for name in CATEGORICAL_FEATURES:
        X[name] = "example"
    return X


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.X = sample()
        self.pipeline = build_model_pipeline(DecisionTreeClassifier(max_depth=2, random_state=42)).fit(self.X, list(CLASSES) * 3)

    def test_feature_only_outputs_and_ignored_labels(self):
        original = joblib.hash(self.pipeline)
        result = predict_rows(self.X, self.pipeline)
        self.assertEqual(result.columns.tolist(), ["row_number", "predicted_class", *[f"probability_{label}" for label in CLASSES]])
        self.assertEqual(result.row_number.tolist(), list(range(1, 10)))
        np.testing.assert_allclose(result.iloc[:, 2:].sum(axis=1), 1)
        extra = self.X.assign(record_id="ignored", health_score=100, health_class="not_used")
        pd.testing.assert_frame_equal(result, predict_rows(extra, self.pipeline))
        self.assertEqual(original, joblib.hash(self.pipeline))

    def test_missing_unseen_and_invalid_numeric_inputs(self):
        missing = self.X.iloc[[0]].copy()
        missing.loc[:, list(NUMERIC_FEATURES)] = np.nan
        missing.loc[:, list(CATEGORICAL_FEATURES)] = pd.NA
        self.assertEqual(len(predict_rows(missing, self.pipeline)), 1)
        unseen = self.X.iloc[[0]].copy()
        unseen.loc[:, list(CATEGORICAL_FEATURES)] = "unseen"
        self.assertEqual(len(predict_rows(unseen, self.pipeline)), 1)
        invalid = self.X.copy().astype(object)
        invalid.loc[0, NUMERIC_FEATURES[0]] = "bad measurement"
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            predict_rows(invalid, self.pipeline)
        invalid.loc[0, NUMERIC_FEATURES[0]] = np.inf
        with self.assertRaisesRegex(ValueError, "infinity"):
            predict_rows(invalid, self.pipeline)

    def test_csv_headers_empty_and_ragged_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            for text, message in [("x,x\n1,2\n", "unique"), ("other\n1\n", "Missing required"),
                                  (",".join(FEATURES) + "\n", "at least one"),
                                  (",".join(FEATURES) + "\n1,2\n", "fields")]:
                path.write_text(text)
                with self.assertRaisesRegex(ValueError, message):
                    read_input_csv(path)

    def test_bundle_loading_needs_no_dataset_and_rejects_changed_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            joblib.dump(self.pipeline, model_path)
            metadata = {"format_version": 1, "features": list(FEATURES), "class_order": list(CLASSES),
                        "class_to_probability_column": {label: i for i, label in enumerate(CLASSES)},
                        "artifact_sha256": sha256(model_path),
                        "package_versions": {name: importlib.metadata.version(name) for name in RUNTIME_PACKAGES},
                        "parameters": self.pipeline.named_steps["classifier"].get_params(),
                        "transformed_features": self.pipeline[:-1].get_feature_names_out().tolist(),
                        "preprocessing_state": preprocessing_state(self.pipeline)}
            model_path.with_suffix(".metadata.json").write_text(json.dumps(metadata))
            with patch("src.data.load_split", side_effect=AssertionError("Dataset access forbidden")), patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
                loaded = load_model(model_path)
                pd.testing.assert_frame_equal(predict_rows(self.X, loaded), predict_rows(self.X, self.pipeline))
            with model_path.open("ab") as stream:
                stream.write(b"changed")
            with patch("src.predict.joblib.load", side_effect=AssertionError("Must check hash before unpickling")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    load_model(model_path)

    def test_cli_refuses_to_overwrite_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            self.X.to_csv(path, index=False)
            before = path.read_bytes()
            with patch("src.predict.load_model", return_value=self.pipeline), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as failure:
                    main(["--input", str(path), "--output", str(path)])
            self.assertEqual(failure.exception.code, 2)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
