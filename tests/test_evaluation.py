"""Tests for src/evaluate.py (Task 5). Run from the project root:

    python -m unittest discover -s tests -v

None of these tests opens the test subset.
"""
import csv
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import evaluate as EV  # noqa: E402
from estimate_hmm import load_model  # noqa: E402
from split_data import load_records  # noqa: E402
from viterbi import Tagger  # noqa: E402


def sentence(*pairs):
    return {"words": [w for w, _ in pairs], "tags": [t for _, t in pairs]}


class BaselineTests(unittest.TestCase):
    def setUp(self):
        train = [sentence(("a", "N"), ("a", "N"), ("a", "V"), ("b", "V"), ("b", "N"), ("c", "ADJ"))]
        self.baseline = EV.MostFrequentTagBaseline(train)

    def test_a_known_word_gets_its_most_frequent_tag(self):
        self.assertEqual(self.baseline.predict(["a"]), ["N"])

    def test_ties_go_to_the_alphabetically_first_tag(self):
        self.assertEqual(self.baseline.predict(["b"]), ["N"])  # V and N both occur once for b

    def test_an_unknown_word_gets_the_most_frequent_tag_overall(self):
        self.assertEqual(self.baseline.default_tag, "N")        # N occurs 3 times, V 2, ADJ 1
        self.assertEqual(self.baseline.predict(["zzz"]), ["N"])
        self.assertFalse(self.baseline.knows("zzz"))
        self.assertTrue(self.baseline.knows("c"))


class MetricTests(unittest.TestCase):
    gold = np.array(["N", "N", "V", "V", "V"])
    pred = np.array(["N", "V", "V", "V", "N"])

    def test_per_tag_scores_by_hand(self):
        table = EV.tag_table(self.gold, {"x": self.pred}, ["N", "V"]).set_index("tag")
        self.assertEqual(table.loc["N", "support"], 2)
        self.assertAlmostEqual(table.loc["N", "x_precision"], 1 / 2)      # TP 1, FP 1
        self.assertAlmostEqual(table.loc["N", "x_recall"], 1 / 2)         # TP 1, FN 1
        self.assertAlmostEqual(table.loc["V", "x_precision"], 2 / 3)      # TP 2, FP 1
        self.assertAlmostEqual(table.loc["V", "x_recall"], 2 / 3)         # TP 2, FN 1
        self.assertAlmostEqual(table.loc["V", "x_f1"], 2 / 3)

    def test_macro_and_weighted_f1_by_hand(self):
        scores = EV.summary_scores(self.gold, self.pred, ["N", "V"])
        self.assertAlmostEqual(scores["macro_f1"], (0.5 + 2 / 3) / 2)
        self.assertAlmostEqual(scores["weighted_f1"], (2 * 0.5 + 3 * (2 / 3)) / 5)

    def test_a_tag_without_gold_tokens_is_not_in_the_averages(self):
        self.assertEqual(EV.present_tags(self.gold, ["N", "V", "X"]), ["N", "V"])
        table = EV.tag_table(self.gold, {"x": self.pred}, ["N", "V", "X"]).set_index("tag")
        self.assertEqual(table.loc["X", "support"], 0)

    def test_a_tag_that_is_never_predicted_has_precision_zero_not_an_error(self):
        table = EV.tag_table(np.array(["N", "V"]), {"x": np.array(["N", "N"])}, ["N", "V"]).set_index("tag")
        self.assertEqual(table.loc["V", "x_precision"], 0.0)

    def test_accuracy_with_and_without_a_mask(self):
        mask = np.array([True, True, False, False, False])
        self.assertAlmostEqual(EV.accuracy_of(self.gold, self.pred), 3 / 5)
        self.assertAlmostEqual(EV.accuracy_of(self.gold, self.pred, mask), 1 / 2)
        self.assertIsNone(EV.accuracy_of(self.gold, self.pred, np.zeros(5, dtype=bool)))


class ConfusionTests(unittest.TestCase):
    gold = np.array(["N", "N", "N", "V", "V", "ADJ"])
    pred = np.array(["N", "V", "V", "V", "N", "N"])

    def test_counts_and_row_normalisation(self):
        counts, normalised = EV.confusion_tables(self.gold, self.pred, ["ADJ", "N", "V", "X"])
        self.assertEqual(counts.loc["N", "V"], 2)
        self.assertEqual(int(counts.values.sum()), 6)
        self.assertAlmostEqual(normalised.loc["N", "V"], 2 / 3)
        for tag in ("ADJ", "N", "V"):
            self.assertAlmostEqual(normalised.loc[tag].sum(), 1.0)
        self.assertEqual(normalised.loc["X"].sum(), 0.0)  # a tag without gold tokens gives a zero row

    def test_top_confusions_are_sorted_and_exclude_the_diagonal(self):
        counts, _ = EV.confusion_tables(self.gold, self.pred, ["ADJ", "N", "V"])
        top = EV.top_confusions(counts, n=5)
        self.assertEqual(list(top["count"]), [2, 1, 1])
        self.assertEqual((top.loc[0, "gold_tag"], top.loc[0, "predicted_tag"]), ("N", "V"))
        self.assertTrue((top["gold_tag"] != top["predicted_tag"]).all())


class AblationTests(unittest.TestCase):
    def test_every_transition_row_equals_the_tag_prior(self):
        train = [sentence(("a", "N"), ("b", "V"), ("።", "PUNC"))] * 3
        baseline = EV.MostFrequentTagBaseline(train)
        from estimate_hmm import smooth, count_parameters
        model = smooth(count_parameters(train, 0), 0.5, 0)
        free = EV.context_free_model(model, baseline)
        self.assertEqual(free.A.shape, model.A.shape)
        for row in free.A:
            np.testing.assert_allclose(row, free.pi)
        self.assertAlmostEqual(free.pi.sum(), 1.0)


class ProtocolTests(unittest.TestCase):
    def test_the_test_subset_is_only_opened_when_asked_for(self):
        with mock.patch.object(EV, "load_records", return_value=[]) as loader:
            EV.load_subset(test=False)
            self.assertNotIn("test.json", str(loader.call_args))
            EV.load_subset(test=True)
            self.assertIn("test.json", str(loader.call_args))


@unittest.skipUnless((ROOT / "models" / "model_config.json").exists()
                     and (ROOT / "data/processed/validation.json").exists(), "model or data not found")
class ValidationRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tagger = Tagger(load_model(ROOT / "models"))
        cls.train = load_records(ROOT / "data/processed/train.json")
        cls.validation = load_records(ROOT / "data/processed/validation.json")
        cls.baseline = EV.MostFrequentTagBaseline(cls.train)
        cls.results = EV.evaluate(cls.validation, cls.tagger, cls.baseline)
        cls.results["comparison"] = EV.comparison_table(cls.results["overall"])

    def test_the_hmm_accuracy_equals_the_accuracy_recorded_during_tuning(self):
        path = ROOT / "results" / "parameters" / "smoothing_experiments.csv"
        if not path.exists():
            self.skipTest("smoothing_experiments.csv not found")
        with open(path, encoding="utf-8") as f:
            selected = next(r for r in csv.DictReader(f) if r["selected"] == "yes")
        got = self.results["overall"].iloc[0]["accuracy"] * 100
        self.assertAlmostEqual(got, float(selected["accuracy_percent"]), places=2)

    def test_supports_and_confusion_counts_add_up_to_the_number_of_tokens(self):
        n_tokens = sum(len(r["words"]) for r in self.validation)
        self.assertEqual(int(self.results["per_tag"]["support"].sum()), n_tokens)
        self.assertEqual(int(self.results["confusion_counts"].values.sum()), n_tokens)

    def test_the_baseline_predicts_the_argmax_tag_for_a_known_word(self):
        word, counter = next((w, c) for w, c in self.baseline.tags_of_word.items() if len(c) > 1)
        expected = min(counter.items(), key=lambda item: (-item[1], item[0]))[0]
        self.assertEqual(self.baseline.predict([word]), [expected])

    def test_the_comparison_table_has_both_required_systems_and_the_differences(self):
        systems = list(self.results["comparison"]["system"])
        self.assertIn(EV.HMM_NAME, systems)
        self.assertIn(EV.BASELINE_NAME, systems)
        self.assertEqual(len(systems), 5)

    def test_the_known_and_unknown_subsets_partition_the_tokens(self):
        pred = EV.predict_all(self.validation, self.tagger, self.baseline,
                              Tagger(EV.context_free_model(self.tagger.model, self.baseline)))
        self.assertEqual(int(pred.unknown.sum()) + int((~pred.unknown).sum()), len(pred.gold))
        self.assertTrue((pred.never_seen <= pred.unknown).all())  # unseen words are always mapped to <UNK>


if __name__ == "__main__":
    unittest.main()