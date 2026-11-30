"""Offline CSV inference using the frozen pipeline and adjacent metadata."""

import argparse
import csv
import importlib.metadata
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.data import sha256
from src.pipeline import predict_class_probabilities, preprocessing_state
from src.schema import CLASSES, FEATURES

DEFAULT_MODEL = PROJECT_ROOT / "models/final_selected_pipeline.joblib"
DEFAULT_MANIFEST = PROJECT_ROOT / "reports/final_model_manifest.json"
RUNTIME_PACKAGES = ("numpy", "pandas", "scikit-learn", "joblib")


def metadata_location(model_path, metadata_path=None):
    return Path(metadata_path) if metadata_path is not None else Path(model_path).with_suffix(".metadata.json")


def export_metadata(model_path=DEFAULT_MODEL, metadata_path=None, manifest_path=DEFAULT_MANIFEST):
    """Derive portable adjacent metadata without fitting or touching test data."""
    model_path = Path(model_path)
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = manifest["models"]["selected"]
    if sha256(model_path) != selected["artifact_sha256"]:
        raise ValueError("Model SHA-256 does not match the frozen selected artifact.")
    metadata = {
        "format_version": 1, "artifact_filename": model_path.name,
        "artifact_sha256": selected["artifact_sha256"], "frozen_manifest_sha256": sha256(manifest_path),
        "frozen_at_utc": manifest["frozen_at_utc"], "fit_rows": selected["fit_rows"],
        "dataset_revision": manifest["dataset_revision"], "source_sha256": manifest["source_sha256"],
        "features": manifest["features"], "excluded_columns": manifest["excluded_columns"],
        "class_order": manifest["class_order"], "class_to_probability_column": manifest["class_to_probability_column"],
        "transformed_features": selected["transformed_features"], "preprocessing_state": selected["preprocessing_state"],
        "selected_candidate": manifest["selected_candidate"], "estimator": selected["estimator"],
        "parameters": selected["parameters"], "model_seed": selected["parameters"]["random_state"],
        "package_versions": {name: manifest["package_versions"][name] for name in RUNTIME_PACKAGES},
        "decision_rule": "frozen estimator.predict argmax; no inference-time thresholds or calibration",
        "limitations": "Educational synthetic-data model; probabilities are not calibrated real-plant risk estimates.",
    }
    destination = metadata_location(model_path, metadata_path)
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Existing inference metadata differs; refusing to overwrite it.")
    else:
        with destination.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return destination


def load_model(model_path=DEFAULT_MODEL, metadata_path=None):
    """Validate the local bundle without requiring raw data or report dependencies."""
    model_path = Path(model_path)
    metadata_path = metadata_location(model_path, metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Inference metadata missing: {metadata_path}. Run: python -m src.predict --export-metadata")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1 or metadata["features"] != list(FEATURES) or metadata["class_order"] != list(CLASSES):
        raise ValueError("Inference metadata has an unexpected format, feature list, or class order.")
    if metadata["class_to_probability_column"] != {label: i for i, label in enumerate(CLASSES)}:
        raise ValueError("Inference metadata probability mapping disagrees with class order.")
    if sha256(model_path) != metadata["artifact_sha256"]:
        raise ValueError("Model SHA-256 does not match inference metadata.")
    for package in RUNTIME_PACKAGES:
        actual = importlib.metadata.version(package)
        if actual != metadata["package_versions"][package]:
            raise ValueError(f"Package version mismatch for {package}: expected {metadata['package_versions'][package]}, found {actual}. Use the recorded project environment.")
    pipeline = joblib.load(model_path)
    if pipeline.named_steps["classifier"].get_params() != metadata["parameters"]:
        raise ValueError("Loaded classifier settings disagree with inference metadata.")
    if pipeline[:-1].get_feature_names_out().tolist() != metadata["transformed_features"] or preprocessing_state(pipeline) != metadata["preprocessing_state"]:
        raise ValueError("Loaded preprocessing disagrees with inference metadata.")
    if set(pipeline.classes_) != set(CLASSES):
        raise ValueError("Loaded classifier has unexpected classes.")
    return pipeline


def read_input_csv(path):
    """Check headers before pandas can silently rename duplicate columns."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise ValueError("CSV needs nonempty, unique column names.")
        missing = sorted(set(FEATURES) - set(header))
        if missing:
            raise ValueError(f"Missing required predictors: {missing}")
        for number, row in enumerate(reader, start=2):
            if row and len(row) != len(header):
                raise ValueError(f"CSV record ending near line {number} has {len(row)} fields; expected {len(header)}.")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError("Input CSV must contain at least one measurement row.")
    return frame


def predict_rows(rows, pipeline):
    """Return one-based parsed row order and explicitly ordered probabilities."""
    if not isinstance(rows, pd.DataFrame) or rows.empty:
        raise ValueError("Inference requires a nonempty pandas DataFrame of named predictors.")
    probabilities = predict_class_probabilities(pipeline, rows)
    output = pd.DataFrame({"row_number": np.arange(1, len(rows) + 1),
                           "predicted_class": pipeline.predict(rows)})
    for label in CLASSES:
        output[f"probability_{label}"] = probabilities[label].to_numpy()
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--input", type=Path, help="CSV containing all eleven required predictor columns")
    action.add_argument("--export-metadata", action="store_true", help="Export adjacent metadata from the frozen final manifest")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Frozen selected joblib pipeline")
    parser.add_argument("--metadata", type=Path, help="Metadata JSON; defaults to the model basename with .metadata.json")
    parser.add_argument("--output", type=Path, help="New output CSV; omit to write CSV to stdout")
    args = parser.parse_args(argv)
    if args.export_metadata and args.output is not None:
        parser.error("--output is only used with --input; use --metadata for metadata export")
    try:
        if args.export_metadata:
            print(export_metadata(args.model, args.metadata))
            return 0
        rows = read_input_csv(args.input)
        pipeline = load_model(args.model, args.metadata)
        output = predict_rows(rows, pipeline)
        if args.output is None:
            output.to_csv(sys.stdout, index=False, lineterminator="\n")
        else:
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                output.to_csv(stream, index=False)
        return 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
