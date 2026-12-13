"""Tests for src/tune.py (Task 2c). Run from the project root:

    python -m unittest discover -s tests -v
"""
import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import tune as TU  # noqa: E402
from split_data import load_records  # noqa: E402


def row(k, alpha, correct):
    return {"k": k, "alpha": alpha, "correct": correct, "accuracy_percent": float(correct)}


def sentence(*pairs):
    return {"words": [w for w, _ in pairs], "tags": [t for _, t in pairs]}


class SelectionRuleTests(unittest.TestCase):
    def test_grid_is_the_agreed_one(self):
        self.assertEqual(TU.GRID_ALPHAS, (1.0, 0.1, 0.01, 0.001))
        self.assertEqual(TU.GRID_KS, (1, 2))

    def test_highest_accuracy_wins(self):
        rows = [row(1, 0.1, 50), row(2, 0.01, 70), row(1, 1.0, 60)]
        self.assertEqual(TU.select_best(rows), rows[1])

    def test_ties_go_to_the_smaller_k(self):
        rows = [row(2, 0.1, 70), row(1, 0.1, 70)]
        self.assertEqual(TU.select_best(rows), rows[1])

    def test_remaining_ties_go_to_the_larger_alpha(self):
        rows = [row(1, 0.01, 70), row(1, 0.1, 70), row(1, 0.001, 70)]
        self.assertEqual(TU.select_best(rows), rows[1])


class GridTests(unittest.TestCase):
    def test_every_combination_is_evaluated_once(self):
        train = [sentence(("a", "N"), ("b", "V"), ("።", "PUNC")) for _ in range(5)] \
            + [sentence(("c", "N"), ("b", "V"), ("።", "PUNC"))]
        validation = [sentence(("a", "N"), ("b", "V"), ("።", "PUNC")), sentence(("x", "N"), ("።", "PUNC"))]
        rows = TU.evaluate_grid(train, validation)
        self.assertEqual(len(rows), 8)
        self.assertEqual({(r["k"], r["alpha"]) for r in rows},
                         {(k, a) for k in TU.GRID_KS for a in TU.GRID_ALPHAS})
        for r in rows:
            self.assertEqual(r["validation_tokens"], 5)
            self.assertTrue(0 <= r["correct"] <= 5)


class SavedResultsTests(unittest.TestCase):
    """Checks the saved table and the saved model against each other and against a fresh run."""

    @classmethod
    def setUpClass(cls):
        table = ROOT / "results" / "parameters" / "smoothing_experiments.csv"
        config = ROOT / "models" / "model_config.json"
        train = ROOT / "data" / "processed" / "train.json"
        validation = ROOT / "data" / "processed" / "validation.json"
        if not all(p.exists() for p in (table, config, train, validation)):
            raise unittest.SkipTest("tuning results not found; run python src/tune.py --save-final")
        with open(table, encoding="utf-8") as f:
            cls.saved = list(csv.DictReader(f))
        cls.config = json.loads(config.read_text(encoding="utf-8"))
        cls.fresh = TU.evaluate_grid(load_records(train), load_records(validation))

    def test_the_table_has_the_8_combinations_and_one_selected_row(self):
        self.assertEqual(len(self.saved), 8)
        self.assertEqual(sum(r["selected"] == "yes" for r in self.saved), 1)

    def test_the_saved_table_can_be_reproduced(self):
        for saved, fresh in zip(self.saved, self.fresh):
            self.assertEqual((int(saved["k"]), float(saved["alpha"])), (fresh["k"], fresh["alpha"]))
            self.assertEqual(int(saved["correct"]), fresh["correct"])
            self.assertEqual(saved["accuracy_percent"], f"{fresh['accuracy_percent']:.2f}")

    def test_the_selected_row_follows_the_rule(self):
        best = TU.select_best(self.fresh)
        selected = next(r for r in self.saved if r["selected"] == "yes")
        self.assertEqual((int(selected["k"]), float(selected["alpha"])), (best["k"], best["alpha"]))

    def test_the_saved_model_uses_the_selected_values(self):
        selected = next(r for r in self.saved if r["selected"] == "yes")
        self.assertEqual(self.config["k"], int(selected["k"]))
        self.assertEqual(self.config["alpha"], float(selected["alpha"]))

    def test_the_saved_model_loads_and_is_valid(self):
        from estimate_hmm import load_model
        model = load_model(ROOT / "models")
        self.assertEqual(len(model.tags), 31)
        self.assertTrue(np.isclose(model.pi.sum(), 1.0))


if __name__ == "__main__":
    unittest.main()