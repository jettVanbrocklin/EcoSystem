"""Check aggregation of one-hot tree importance to raw context fields."""

import unittest

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.interpret_model import aggregate_importance
from src.pipeline import build_model_pipeline
from src.schema import CATEGORICAL_FEATURES, CLASSES, FEATURES, NUMERIC_FEATURES


class InterpretationTests(unittest.TestCase):
    def test_context_categories_with_underscores_aggregate_to_their_raw_field(self):
        X = pd.DataFrame({name: np.zeros(12) for name in NUMERIC_FEATURES})
        for name in CATEGORICAL_FEATURES:
            X[name] = "constant"
        X["plant_type"] = ["healthy_plant", "moderate_plant", "high_plant"] * 4
        pipeline = build_model_pipeline(DecisionTreeClassifier(max_depth=2, random_state=42)).fit(X, list(CLASSES) * 4)
        grouped = aggregate_importance(pipeline)
        self.assertEqual(set(grouped), set(FEATURES))
        self.assertAlmostEqual(sum(grouped.values()), 1)
        self.assertAlmostEqual(grouped["plant_type"], 1)
        self.assertAlmostEqual(grouped["habitat"], 0)
        self.assertAlmostEqual(grouped["soil_humidity_pct"], 0)


if __name__ == "__main__":
    unittest.main()
