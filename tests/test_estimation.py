"""Tests for src/estimate_hmm.py (Task 2b). Run from the project root:

    python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import estimate_hmm as E  # noqa: E402
from split_data import load_records  # noqa: E402


def sentence(*pairs):
    return {"words": [w for w, _ in pairs], "tags": [t for _, t in pairs]}


# Two sentences: x/N y/V z/N   and   x/N y/V
TINY = [sentence(("x", "N"), ("y", "V"), ("z", "N")), sentence(("x", "N"), ("y", "V"))]


class CountingTests(unittest.TestCase):
    def setUp(self):
        self.counts = E.count_parameters(TINY, k=0)

    def test_tag_and_vocabulary_order(self):
        self.assertEqual(self.counts.tags, ["N", "V"])
        self.assertEqual(self.counts.vocabulary, ["x", "y", "z"])  # equal counts: x and y tie, then z

    def test_start_counts(self):
        self.assertEqual(list(self.counts.start), [2, 0])

    def test_transition_counts_stay_inside_sentences(self):
        # N->V twice, V->N once; nothing between the two sentences
        self.assertEqual(self.counts.transitions.tolist(), [[0, 2], [1, 0]])

    def test_sentence_final_tags_have_no_successor(self):
        # V occurs twice but only once with a successor, so C(V, .) = 1
        self.assertEqual(self.counts.transitions.sum(axis=1).tolist(), [2, 1])

    def test_emission_counts_and_unk_column(self):
        # columns: x, y, z, <UNK>
        self.assertEqual(self.counts.emissions.tolist(), [[2, 0, 1, 0], [0, 2, 0, 0]])

    def test_counts_reconcile(self):
        E.check_counts(self.counts)

    def test_two_one_word_sentences_have_no_transitions(self):
        counts = E.count_parameters([sentence(("a", "N")), sentence(("b", "V"))], k=0)
        self.assertEqual(counts.transitions.sum(), 0)
        self.assertEqual(counts.start.sum(), 2)

    def test_removed_words_are_counted_under_unk_with_their_tag(self):
        counts = E.count_parameters(TINY, k=1)  # z occurs once -> <UNK>
        self.assertEqual(counts.vocabulary, ["x", "y"])
        self.assertEqual(counts.emissions.tolist(), [[2, 0, 1], [0, 2, 0]])


class SmoothingTests(unittest.TestCase):
    def test_values_by_hand(self):
        model = E.smooth(E.count_parameters(TINY, k=0), alpha=0.5, k=0)
        np.testing.assert_allclose(model.pi, [2.5 / 3, 0.5 / 3])
        np.testing.assert_allclose(model.A, [[0.5 / 3, 2.5 / 3], [1.5 / 2, 0.5 / 2]])
        np.testing.assert_allclose(model.B, [[2.5 / 5, 0.5 / 5, 1.5 / 5, 0.5 / 5],
                                             [0.5 / 4, 2.5 / 4, 0.5 / 4, 0.5 / 4]])

    def test_distributions_sum_to_one_and_are_positive(self):
        for alpha in (1, 0.1, 0.001):
            E.check_model(E.smooth(E.count_parameters(TINY, k=0), alpha, 0))

    def test_unseen_events_get_a_positive_probability(self):
        model = E.smooth(E.count_parameters(TINY, k=0), alpha=0.01, k=0)
        self.assertGreater(model.A[0, 0], 0)      # N -> N never occurs
        self.assertGreater(model.B[1, 0], 0)      # V never emits x

    def test_check_model_detects_a_broken_row(self):
        model = E.smooth(E.count_parameters(TINY, k=0), alpha=0.5, k=0)
        model.B[0, 0] += 0.01
        with self.assertRaises(AssertionError):
            E.check_model(model)


class SaveLoadTests(unittest.TestCase):
    def test_round_trip(self):
        model = E.smooth(E.count_parameters(TINY, k=0), alpha=0.5, k=0)
        with tempfile.TemporaryDirectory() as directory:
            E.save_model(model, directory, {"train_file": "tiny"})
            loaded = E.load_model(directory)
        self.assertEqual(loaded.tags, model.tags)
        self.assertEqual(loaded.vocabulary, model.vocabulary)
        self.assertEqual((loaded.alpha, loaded.k), (0.5, 0))
        for name in ("pi", "A", "B"):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))


class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "data" / "processed" / "train.json"
        if not path.exists():
            raise unittest.SkipTest("data/processed/train.json not found")
        cls.records = load_records(path)
        cls.model, cls.counts = E.train_model(cls.records, k=1, alpha=0.1)

    def test_all_31_tags_are_states(self):
        self.assertEqual(len(self.model.tags), 31)

    def test_counts_match_the_training_file(self):
        self.assertEqual(self.counts.n_sentences, len(self.records))
        self.assertEqual(self.counts.n_tokens, sum(len(r["words"]) for r in self.records))

    def test_every_sentence_starts_once_and_ends_with_punc(self):
        punc = self.model.tags.index("PUNC")
        ends = sum(1 for r in self.records if r["tags"][-1] == "PUNC")
        self.assertEqual(ends, len(self.records))
        # PUNC is followed by something only inside a sentence: its outgoing count is below its total count
        self.assertLess(self.counts.transitions[punc].sum(), self.counts.emissions[punc].sum())

    def test_unk_column_is_the_last_one(self):
        self.assertEqual(self.model.B.shape[1], len(self.model.vocabulary) + 1)
        self.assertGreater(self.counts.emissions[:, -1].sum(), 0)

    def test_estimation_is_deterministic(self):
        again, _ = E.train_model(self.records, k=1, alpha=0.1)
        np.testing.assert_array_equal(self.model.A, again.A)
        np.testing.assert_array_equal(self.model.B, again.B)


if __name__ == "__main__":
    unittest.main()