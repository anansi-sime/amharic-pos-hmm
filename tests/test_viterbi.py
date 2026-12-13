"""Tests for src/viterbi.py (Task 3). Run from the project root:

    python -m unittest discover -s tests -v
"""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import viterbi as VT  # noqa: E402
from estimate_hmm import Model, train_model  # noqa: E402
from split_data import load_records  # noqa: E402


def random_model(n_tags, n_words, seed):
    """A small model with random (but valid) probabilities. The last column of B is <UNK>."""
    rng = np.random.default_rng(seed)

    def rows(shape):
        m = rng.random(shape) + 0.05
        return m / m.sum(axis=-1, keepdims=True)

    tags = [f"T{i}" for i in range(n_tags)]
    words = [f"w{i}" for i in range(n_words)]
    return Model(tags, words, 0.1, 1, rows((n_tags,)), rows((n_tags, n_tags)), rows((n_tags, n_words + 1)))


def brute_force(columns, log_pi, log_A, log_B):
    """Try every tag sequence and keep the best one (only possible for very short sentences)."""
    best_path, best_score = None, -np.inf
    for path in itertools.product(range(len(log_pi)), repeat=len(columns)):
        score = VT.joint_log_probability(path, columns, log_pi, log_A, log_B)
        if score > best_score:
            best_path, best_score = list(path), score
    return best_path, best_score


class SmallModelTests(unittest.TestCase):
    def test_viterbi_equals_brute_force_for_one_to_six_words(self):
        for seed in range(20):
            tagger = VT.Tagger(random_model(n_tags=3, n_words=4, seed=seed))
            rng = np.random.default_rng(100 + seed)
            for n in range(1, 7):
                columns = [int(c) for c in rng.integers(0, 5, size=n)]  # includes the <UNK> column 4
                path, score, _, _ = VT.viterbi(columns, tagger.log_pi, tagger.log_A, tagger.log_B)
                expected_path, expected_score = brute_force(columns, tagger.log_pi, tagger.log_A, tagger.log_B)
                self.assertEqual(path, expected_path, (seed, n))
                self.assertAlmostEqual(score, expected_score, places=9)

    def test_one_word_uses_only_initialisation_and_termination(self):
        tagger = VT.Tagger(random_model(4, 3, seed=1))
        path, score, V, backpointers = VT.viterbi([2], tagger.log_pi, tagger.log_A, tagger.log_B)
        scores = tagger.log_pi + tagger.log_B[:, 2]
        self.assertEqual(path, [int(scores.argmax())])
        self.assertAlmostEqual(score, scores.max())
        self.assertEqual(V.shape, (1, 4))

    def test_score_equals_the_joint_probability_of_the_returned_path(self):
        tagger = VT.Tagger(random_model(5, 6, seed=3))
        columns = [0, 3, 6, 1, 1, 2, 5, 4]
        path, score, _, _ = VT.viterbi(columns, tagger.log_pi, tagger.log_A, tagger.log_B)
        self.assertAlmostEqual(score, VT.joint_log_probability(path, columns, tagger.log_pi,
                                                               tagger.log_A, tagger.log_B), places=9)

    def test_backpointers_are_consistent_with_the_path(self):
        tagger = VT.Tagger(random_model(5, 6, seed=4))
        columns = [1, 2, 3, 4, 5, 6, 0]
        path, _, V, backpointers = VT.viterbi(columns, tagger.log_pi, tagger.log_A, tagger.log_B)
        self.assertEqual(backpointers.shape, (7, 5))
        self.assertTrue(((0 <= backpointers) & (backpointers < 5)).all())
        for i in range(1, len(path)):
            self.assertEqual(backpointers[i, path[i]], path[i - 1])

    def test_empty_sentence_gives_an_empty_result(self):
        tagger = VT.Tagger(random_model(3, 2, seed=5))
        self.assertEqual(tagger.decode([]).tags, [])

    def test_ties_go_to_the_first_tag_in_the_tag_order(self):
        n_tags, n_words = 4, 3
        uniform = Model([f"T{i}" for i in range(n_tags)], ["a", "b", "c"], 1.0, 1,
                        np.full(n_tags, 1 / n_tags), np.full((n_tags, n_tags), 1 / n_tags),
                        np.full((n_tags, n_words + 1), 1 / (n_words + 1)))
        self.assertEqual(VT.Tagger(uniform).tag(["a", "b", "c", "x"]), ["T0"] * 4)

    def test_unknown_words_use_the_unk_column(self):
        tagger = VT.Tagger(random_model(3, 4, seed=6))
        result = tagger.decode(["w1", "never-seen", "w3"])
        self.assertEqual(result.columns, [1, 4, 3])
        self.assertEqual(result.unknown, [False, True, False])

    def test_very_long_sentence_stays_finite(self):
        tagger = VT.Tagger(random_model(6, 5, seed=7))
        rng = np.random.default_rng(1)
        columns = [int(c) for c in rng.integers(0, 6, size=5000)]
        path, score, _, _ = VT.viterbi(columns, tagger.log_pi, tagger.log_A, tagger.log_B)
        self.assertEqual(len(path), 5000)
        self.assertTrue(np.isfinite(score))


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = ROOT / "data" / "processed" / "train.json"
        validation = ROOT / "data" / "processed" / "validation.json"
        if not (train.exists() and validation.exists()):
            raise unittest.SkipTest("processed files not found")
        model, _ = train_model(load_records(train), k=1, alpha=0.1)
        cls.tagger = VT.Tagger(model)
        cls.validation = load_records(validation)

    def test_brute_force_agrees_on_three_word_windows_of_real_sentences(self):
        t = self.tagger
        for record in self.validation[:6]:
            columns = t.columns(record["words"][:3])
            path, score, _, _ = VT.viterbi(columns, t.log_pi, t.log_A, t.log_B)
            expected_path, expected_score = brute_force(columns, t.log_pi, t.log_A, t.log_B)
            self.assertEqual(path, expected_path)
            self.assertAlmostEqual(score, expected_score, places=9)

    def test_every_validation_sentence_gets_one_valid_tag_per_word(self):
        for record in self.validation[:100]:
            result = self.tagger.decode(record["words"])
            self.assertEqual(len(result.tags), len(record["words"]))
            self.assertTrue(set(result.tags) <= set(self.tagger.tags))
            self.assertTrue(np.isfinite(result.score))

    def test_a_sentence_made_only_of_unknown_words_is_still_tagged(self):
        result = self.tagger.decode(["zzzqx", "yyyqw", "።"])
        self.assertEqual(result.unknown, [True, True, False])
        self.assertEqual(result.tags[-1], "PUNC")

    def test_decoding_is_deterministic(self):
        words = self.validation[0]["words"]
        self.assertEqual(self.tagger.tag(words), self.tagger.tag(words))


if __name__ == "__main__":
    unittest.main()