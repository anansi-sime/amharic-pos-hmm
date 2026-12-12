"""Tests for src/vocabulary.py (Task 2a). Run from the project root:

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import vocabulary as V  # noqa: E402
from split_data import load_records  # noqa: E402


def records(*sentences):
    return [{"words": list(words), "tags": ["N"] * len(words)} for words in sentences]


class VocabularyTests(unittest.TestCase):
    def setUp(self):
        # a: 4 times, b: 3 times, c: 2 times, d: once
        self.counts = V.count_words(records(["a", "a", "b", "c"], ["a", "b", "c", "d"], ["a", "b"]))

    def test_counts(self):
        self.assertEqual(self.counts, Counter({"a": 4, "b": 3, "c": 2, "d": 1}))

    def test_k1_drops_words_seen_once(self):
        self.assertEqual(V.build_vocabulary(self.counts, 1), ["a", "b", "c"])

    def test_k2_drops_words_seen_at_most_twice(self):
        self.assertEqual(V.build_vocabulary(self.counts, 2), ["a", "b"])

    def test_order_is_by_frequency_then_alphabet(self):
        counts = Counter({"z": 5, "a": 5, "m": 9})
        self.assertEqual(V.build_vocabulary(counts, 1), ["m", "a", "z"])

    def test_unk_is_never_part_of_the_vocabulary(self):
        self.assertNotIn(V.UNK, V.build_vocabulary(self.counts, 1))

    def test_known_words_stay_and_unknown_words_become_unk(self):
        vocabulary = set(V.build_vocabulary(self.counts, 1))
        mapped, flags = V.map_words(["a", "d", "x", "c"], vocabulary)
        self.assertEqual(mapped, ["a", V.UNK, V.UNK, "c"])
        self.assertEqual(flags, [False, True, True, False])

    def test_mapping_keeps_the_sentence_length(self):
        mapped, flags = V.map_words(["x"] * 7, set())
        self.assertEqual((len(mapped), len(flags)), (7, 7))

    def test_summary_numbers_add_up(self):
        summary = V.summarize(self.counts, records(["a", "d", "x"]), 1)
        self.assertEqual(summary["vocabulary_size"], 3)
        self.assertEqual(summary["training_types_mapped_to_unk"], 1)
        self.assertEqual(summary["training_tokens_mapped_to_unk"], 1)
        self.assertEqual(summary["validation_tokens_mapped_to_unk"], 2)


class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train, validation = ROOT / "data/processed/train.json", ROOT / "data/processed/validation.json"
        if not (train.exists() and validation.exists()):
            raise unittest.SkipTest("processed files not found")
        cls.counts = V.count_words(load_records(train))
        cls.validation = load_records(validation)

    def test_the_string_unk_does_not_occur_in_the_corpus(self):
        self.assertNotIn(V.UNK, self.counts)

    def test_vocabulary_and_unk_types_add_up_to_all_training_types(self):
        for k in V.THRESHOLDS:
            s = V.summarize(self.counts, self.validation, k)
            self.assertEqual(s["vocabulary_size"] + s["training_types_mapped_to_unk"], len(self.counts))
            self.assertEqual(s["training_tokens"], sum(self.counts.values()))

    def test_a_larger_k_gives_a_smaller_vocabulary_and_more_unk(self):
        s1, s2 = (V.summarize(self.counts, self.validation, k) for k in (1, 2))
        self.assertLess(s2["vocabulary_size"], s1["vocabulary_size"])
        self.assertGreater(s2["training_tokens_mapped_to_unk"], s1["training_tokens_mapped_to_unk"])
        self.assertGreaterEqual(s2["validation_tokens_mapped_to_unk"], s1["validation_tokens_mapped_to_unk"])

    def test_every_vocabulary_word_occurs_more_than_k_times(self):
        for k in V.THRESHOLDS:
            for word in V.build_vocabulary(self.counts, k):
                self.assertGreater(self.counts[word], k)


if __name__ == "__main__":
    unittest.main()