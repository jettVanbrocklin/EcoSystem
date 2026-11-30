"""Check ablation, subgroup alignment, and directed-error accounting."""

import unittest

import numpy as np
import pandas as pd

from src.pipeline import predict_class_probabilities
from src.robustness import build_robustness_pipeline, error_counts, subgroup_metrics
from src.schema import CATEGORICAL_FEATURES, CLASSES, NUMERIC_FEATURES


class RobustnessTests(unittest.TestCase):
    def test_numeric_ablation_ignores_context_and_keeps_only_numeric_outputs(self):
        X = pd.DataFrame({name: np.arange(12, dtype=float) for name in NUMERIC_FEATURES})
        y = np.asarray(CLASSES * 4)
        for name in CATEGORICAL_FEATURES:
            X[name] = y  # Deliberately maximally informative context.
        pipeline = build_robustness_pipeline({"max_depth": 3, "random_state": 42}, "numeric_only").fit(X, y)
        expected = predict_class_probabilities(pipeline, X)
        changed = X.copy()
        changed.loc[:, list(CATEGORICAL_FEATURES)] = "completely_new_context"
        np.testing.assert_array_equal(expected, predict_class_probabilities(pipeline, changed))
        self.assertEqual(pipeline[:-1].get_feature_names_out().tolist(),
                         [f"numeric__{name}" for name in NUMERIC_FEATURES])
        other = build_robustness_pipeline({"max_depth": 3, "random_state": 42}, "numeric_only").fit(changed, y)
        np.testing.assert_array_equal(expected, predict_class_probabilities(other, changed))

    def test_subgroups_use_positions_and_flag_absent_classes(self):
        X = pd.DataFrame({"plant_type": ["a", "b", "a", "b"]}, index=[20, 10, 40, 30])
        y = pd.Series([CLASSES[0], CLASSES[1], CLASSES[2], CLASSES[1]], index=X.index)
        p = pd.DataFrame(np.eye(3)[[0, 1, 2, 1]], columns=CLASSES, index=X.index)
        protocol = {"subgroups": ["plant_type"], "small_group_below": 30, "small_class_support_below": 10}
        rows = subgroup_metrics(X, y, y.to_numpy(), p, protocol)
        self.assertEqual(sum(row["rows"] for row in rows), 4)
        self.assertEqual(rows[0]["supports"], dict(zip(CLASSES, [1, 0, 1])))
        self.assertEqual(rows[1]["supports"], dict(zip(CLASSES, [0, 2, 0])))
        self.assertAlmostEqual(rows[0]["metrics"]["macro_f1"], 2 / 3)
        self.assertAlmostEqual(rows[1]["metrics"]["macro_f1"], 1 / 3)
        self.assertIn("absent_class", rows[0]["flags"])
        self.assertIn("small_class_support", rows[1]["flags"])

    def test_stress_error_directions_and_denominators(self):
        counts = error_counts({"confusion_matrix": [[3, 1, 2], [4, 5, 6], [7, 8, 9]]})
        self.assertEqual(counts["high_as_moderate"], 8)
        self.assertEqual(counts["moderate_as_high"], 6)
        self.assertEqual(counts["true_high"], 24)
        self.assertEqual(counts["true_moderate"], 15)
        self.assertEqual(counts["healthy_as_stressed"], 3)
        self.assertEqual(counts["all_errors"], 28)


if __name__ == "__main__":
    unittest.main()
