"""Tests for src/viterbi_demo.py (Task 3b). Run from the project root:

    python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import viterbi as VT  # noqa: E402
import viterbi_demo as D  # noqa: E402
from estimate_hmm import load_model  # noqa: E402
from split_data import load_records  # noqa: E402
from test_viterbi import random_model  # noqa: E402


class ShownTagsTests(unittest.TestCase):
    def test_every_shown_tag_has_its_best_predecessor_shown(self):
        for seed in range(10):
            tagger = VT.Tagger(random_model(8, 6, seed))
            columns = [int(c) for c in np.random.default_rng(seed).integers(0, 7, size=6)]
            _, _, V, bp = VT.viterbi(columns, tagger.log_pi, tagger.log_A, tagger.log_B)
            shown = D.choose_shown_tags(V, bp)
            for i in range(1, len(columns)):
                for t in shown[i]:
                    self.assertIn(int(bp[i, t]), shown[i - 1])

    def test_the_best_tags_of_every_position_are_shown(self):
        tagger = VT.Tagger(random_model(8, 6, 1))
        columns = [0, 1, 2, 3]
        _, _, V, bp = VT.viterbi(columns, tagger.log_pi, tagger.log_A, tagger.log_B)
        shown = D.choose_shown_tags(V, bp)
        for i in range(len(columns)):
            self.assertIn(int(V[i].argmax()), shown[i])
            self.assertEqual(shown[i], sorted(shown[i]))


class UnderflowTests(unittest.TestCase):
    def test_raw_product_equals_exp_of_the_log_score_for_a_short_sentence(self):
        model = random_model(4, 5, 2)
        tagger = VT.Tagger(model)
        result = tagger.decode(["w0", "w1", "w2", "x"])
        path = [tagger.tags.index(t) for t in result.tags]
        product = D.raw_product(path, result.columns, model)
        self.assertAlmostEqual(product / math.exp(result.score), 1.0, places=9)

    def test_raw_product_underflows_to_zero_while_the_log_score_stays_finite(self):
        model = random_model(4, 5, 3)
        tagger = VT.Tagger(model)
        words = ["w0", "w1", "w2", "w3", "x"] * 200          # 1000 words
        result = tagger.decode(words)
        path = [tagger.tags.index(t) for t in result.tags]
        self.assertEqual(D.raw_product(path, result.columns, model), 0.0)
        self.assertTrue(np.isfinite(result.score))
        self.assertLess(result.score, -745)                    # below the float64 limit of about e^-745

    def test_naive_decoder_agrees_with_the_log_decoder_when_nothing_underflows(self):
        model = random_model(5, 6, 4)
        tagger = VT.Tagger(model)
        words = ["w0", "w3", "x", "w1", "w5", "w2"]
        naive_path, first_zero = D.naive_viterbi(tagger.columns(words), model)
        self.assertIsNone(first_zero)
        self.assertEqual([tagger.tags[t] for t in naive_path], tagger.tag(words))


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        needed = [ROOT / "models" / "model_config.json", ROOT / "data/processed/train.json",
                  ROOT / "data/processed/validation.json"]
        if not all(p.exists() for p in needed):
            raise unittest.SkipTest("model or processed data not found")
        cls.model = load_model(ROOT / "models")
        cls.tagger = VT.Tagger(cls.model)
        cls.train = load_records(ROOT / "data/processed/train.json")
        cls.validation = load_records(ROOT / "data/processed/validation.json")
        cls.example = next(r for r in cls.train if r["sentence_id"] == D.EXAMPLE_SENTENCE_ID)
        cls.document = D.build_worked_example(cls.tagger, cls.example, {"k": cls.model.k, "alpha": cls.model.alpha})

    def test_the_example_sentence_has_three_or_four_words(self):
        self.assertIn(len(self.example["words"]), (3, 4))

    def test_the_document_contains_every_part_required_by_the_assignment(self):
        for required in ("pi(t)", "Values of A used", "Values of B used", "## 3. Initialisation",
                         "### Step 2", "### Step 3", "## 5. Backpointer matrix", "Termination", "Backtracking",
                         "Output tag sequence", "## 8. Recomputing cells by hand", "O(n * |T|^2)"):
            self.assertIn(required, self.document)

    def test_the_traced_sequence_equals_the_full_decoding(self):
        full = self.tagger.tag(self.example["words"])
        self.assertIn(f"gives {' '.join(full)}, identical", self.document)

    def test_the_saved_document_is_the_one_the_code_produces(self):
        saved = ROOT / "docs" / "viterbi_worked_example.md"
        if not saved.exists():
            self.skipTest("docs/viterbi_worked_example.md not found")
        self.assertEqual(saved.read_text(encoding="utf-8"), self.document)

    def test_the_demo_sentences_exist_in_the_validation_subset(self):
        ids = {r["sentence_id"] for r in self.validation}
        for sentence_id in D.DEMO_SENTENCE_IDS:
            self.assertIn(sentence_id, ids)

    def test_one_demo_sentence_has_unknown_words(self):
        by_id = {r["sentence_id"]: r for r in self.validation}
        flags = [any(self.tagger.decode(by_id[i]["words"]).unknown) for i in D.DEMO_SENTENCE_IDS]
        self.assertTrue(any(flags))

    def test_a_long_sequence_underflows_to_zero_with_the_real_model(self):
        text = D.build_underflow_demo(self.tagger, self.validation)
        self.assertIn("raw product of the probabilities : 0.0", text)


if __name__ == "__main__":
    unittest.main()