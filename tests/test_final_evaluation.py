"""Test reporting math and one-time test/replay boundaries on synthetic data."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src import final_evaluation as final
from src.final_diagnostics import bootstrap_intervals, distribution_diagnostics, reliability_diagnostics
from src.pipeline import build_model_pipeline
from src.schema import CATEGORICAL_FEATURES, CLASSES, NUMERIC_FEATURES


def frame(count):
    X = pd.DataFrame({name: np.arange(count, dtype=float) for name in NUMERIC_FEATURES})
    for name in CATEGORICAL_FEATURES:
        X[name] = "example"
    X["health_class"] = [CLASSES[i % 3] for i in range(count)]
    X["health_score"] = 50.0
    X["record_id"] = [f"synthetic_{i}" for i in range(count)]
    return X


class FinalDiagnosticTests(unittest.TestCase):
    def test_bootstrap_is_paired_deterministic_and_keeps_absent_classes(self):
        y = np.asarray(CLASSES * 8)
        predictions = {"perfect": y, "same": y.copy(), "majority": np.repeat(CLASSES[1], len(y))}
        a = bootstrap_intervals(y, predictions, resamples=100, seed=42)
        self.assertEqual(a, bootstrap_intervals(y, predictions, resamples=100, seed=42))
        self.assertEqual(a["perfect"], a["same"])
        self.assertEqual(a["perfect"]["accuracy"], {"lower": 1.0, "upper": 1.0})
        self.assertLess(a["majority"]["macro_f1"]["upper"], a["majority"]["accuracy"]["upper"])
        absent = bootstrap_intervals([CLASSES[0]] * 4, {"model": [CLASSES[0]] * 4}, 20)
        self.assertAlmostEqual(absent["model"]["macro_f1"]["lower"], 1 / 3)

    def test_reliability_bins_include_zero_one_and_internal_edges(self):
        p = np.asarray([[0, 1, 0], [0.1, 0.9, 0], [1, 0, 0]])
        r = reliability_diagnostics([CLASSES[1], CLASSES[0], CLASSES[0]], p)
        bins = r[CLASSES[0]]["bins"]
        self.assertEqual([b["count"] for b in bins], [1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
        for record in r.values():
            self.assertEqual(sum(b["count"] for b in record["bins"]), 3)
            for b in record["bins"]:
                if b["count"]:
                    self.assertLessEqual(b["wilson_lower"], b["observed_frequency"])
                    self.assertGreaterEqual(b["wilson_upper"], b["observed_frequency"])
        perfect = reliability_diagnostics(CLASSES, np.eye(3))
        self.assertEqual(perfect[CLASSES[0]]["brier_score_one_vs_rest"], 0)

    def test_distribution_summaries_use_train_scale_and_flag_unseen_context(self):
        train, test = frame(6), frame(3)
        test[NUMERIC_FEATURES[0]] += 10
        test[CATEGORICAL_FEATURES[0]] = "unseen"
        diagnostics = distribution_diagnostics(train, test)
        self.assertEqual(diagnostics["categorical"][CATEGORICAL_FEATURES[0]]["unseen_test_categories"], ["unseen"])
        self.assertEqual(diagnostics["categorical"][CATEGORICAL_FEATURES[0]]["total_variation"], 1)
        expected = (test[NUMERIC_FEATURES[0]].mean() - train[NUMERIC_FEATURES[0]].mean()) / train[NUMERIC_FEATURES[0]].std(ddof=1)
        self.assertAlmostEqual(diagnostics["numeric"][NUMERIC_FEATURES[0]]["mean_shift_in_train_sd"], expected)


class FinalBoundaryTests(unittest.TestCase):
    def test_checkpoint_replays_without_fitting_or_collecting_test_again(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "observations.json"
            checkpoint.write_text("{}")
            with patch.object(final, "CHECKPOINT", checkpoint), patch.object(final, "freeze_models", side_effect=AssertionError("Refit forbidden")), patch.object(final, "collect_observations", side_effect=AssertionError("Test access forbidden")), patch.object(final, "report_saved_evidence", return_value={"cached": True}):
                self.assertEqual(final.run_final_evaluation(), {"cached": True})

    def test_incomplete_started_run_refuses_to_reopen_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "started.json").write_text("{}")
            with patch.object(final, "CHECKPOINT", root / "checkpoint.json"), patch.object(final, "START", root / "started.json"), patch.object(final, "PREDICTIONS", root / "predictions.csv"), patch.object(final, "freeze_models", side_effect=AssertionError("Refit forbidden")):
                with self.assertRaisesRegex(RuntimeError, "without a complete checkpoint"):
                    final.run_final_evaluation()

    def test_real_checkpoint_reporting_needs_no_data_loading_or_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, test = frame(30), frame(500)
            pipeline = build_model_pipeline(DummyClassifier(strategy="prior")).fit(train, train.health_class)
            artifact = root / "model.joblib"
            joblib.dump(pipeline, artifact)
            manifest = {"protocol": {"model_order": ["selected"], "calibration": {"bins": 10, "small_bin_below": 20},
                                      "bootstrap": {"resamples": 20, "seed": 42}},
                        "models": {"selected": {"artifact": "model.joblib"}}, "selected_candidate": "synthetic",
                        "dataset_revision": "synthetic", "source_sha256": {}, "package_versions": {}}
            paths = {"PROJECT_ROOT": root, "REPORTS": root, "MANIFEST": root / "manifest.json", "START": root / "start.json",
                     "CHECKPOINT": root / "checkpoint.json", "PREDICTIONS": root / "predictions.csv", "SUMMARY": root / "summary.json", "PROTOCOL": root / "protocol.json"}
            with patch.multiple(final, **paths), patch.object(final, "verify_frozen"), patch.object(final, "make_figures"), patch.object(final, "write_report"):
                final.write_json(final.MANIFEST, manifest)
                final.write_json(final.PROTOCOL, manifest["protocol"])
                loaded = []
                def load(name):
                    loaded.append(name)
                    if name == "test":
                        self.assertTrue(final.START.exists())
                        self.assertEqual(final.read_json(final.START)["manifest_sha256"], final.sha256(final.MANIFEST))
                        return test
                    return train
                with patch.object(final, "load_split", side_effect=load):
                    final.collect_observations(manifest)
                self.assertEqual(loaded, ["train", "test"])
                with patch.object(final, "load_split", side_effect=AssertionError("Data loading forbidden")), patch.object(final.joblib, "load", side_effect=AssertionError("Model loading forbidden")):
                    result = final.run_final_evaluation()
                self.assertEqual(result["test_table_loads_in_final_stage"], 1)
                self.assertTrue(result["reporting_uses_saved_evidence_only"])
                self.assertEqual(result["test_rows"], 500)
                with self.assertRaisesRegex(RuntimeError, "already started"):
                    final.collect_observations(manifest)


if __name__ == "__main__":
    unittest.main()
