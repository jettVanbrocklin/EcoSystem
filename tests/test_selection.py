"""Selection-rule checks independent of the downloaded dataset."""

import json
import unittest

from src.select_model import PROTOCOL_PATH, candidates, select_candidate


class SelectionTests(unittest.TestCase):
    def test_declared_search_is_bounded(self):
        protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        grid = list(candidates(protocol))
        self.assertEqual(len(grid), 22)
        self.assertEqual(len({name for name, _, _ in grid}), 22)
        self.assertEqual(len(grid) * (protocol["folds"] + 1), protocol["fit_count"])

    def test_tolerance_is_relative_to_global_best(self):
        rows = [
            dict(candidate="simple", cv_mean_macro_f1=0.690, simplicity=[0], cv_mean_log_loss=0.1, search_order=0),
            dict(candidate="middle", cv_mean_macro_f1=0.695, simplicity=[1], cv_mean_log_loss=0.9, search_order=1),
            dict(candidate="best", cv_mean_macro_f1=0.700, simplicity=[2], cv_mean_log_loss=0.2, search_order=2),
        ]
        winner, eligible = select_candidate(rows, 0.005)
        self.assertEqual(winner, "middle")
        self.assertEqual(eligible, ["middle", "best"])

    def test_loss_then_declared_order_break_equal_simplicity(self):
        rows = [dict(candidate=name, cv_mean_macro_f1=0.7, simplicity=[0],
                     cv_mean_log_loss=loss, search_order=order)
                for order, (name, loss) in enumerate([("hard", 20), ("prior", 1), ("same", 1)])]
        self.assertEqual(select_candidate(rows, 0.005)[0], "prior")


if __name__ == "__main__":
    unittest.main()
