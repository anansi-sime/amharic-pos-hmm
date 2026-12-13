"""Tests for src/tokenizer.py (Task 4: same tokenisation rules as Task 1). Run from the project root:

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import preprocess as P  # noqa: E402
import tokenizer as TK  # noqa: E402
from split_data import load_records  # noqa: E402


class TokenizeTests(unittest.TestCase):
    def test_whitespace_of_any_kind_separates_tokens(self):
        self.assertEqual(TK.tokenize("ሰላም   ነው\tዛሬ\nነገ"), ["ሰላም", "ነው", "ዛሬ", "ነገ"])

    def test_a_trailing_mark_becomes_its_own_token(self):
        self.assertEqual(TK.tokenize("ተገኝተዋል፤ ውይይቱም ተጠናቋል።"), ["ተገኝተዋል", "፤", "ውይይቱም", "ተጠናቋል", "።"])

    def test_marks_at_both_ends_are_split(self):
        self.assertEqual(TK.tokenize('"ሚና"'), ['"', "ሚና", '"'])

    def test_several_trailing_marks_become_several_tokens(self):
        self.assertEqual(TK.tokenize("ሰላም።።"), ["ሰላም", "።", "።"])

    def test_punctuation_only_pieces_are_kept(self):
        self.assertEqual(TK.tokenize("። - /"), ["።", "-", "/"])

    def test_inner_punctuation_is_not_split(self):
        for word in ("ዶ/ር", "አ.ም", "6.8", "ከ25", "ጸረ-አውሮፕላን"):
            self.assertEqual(TK.tokenize(word), [word])

    def test_control_characters_are_removed(self):
        self.assertEqual(TK.tokenize("ተገለ\x91ጸ"), ["ተገለጸ"])
        self.assertEqual(TK.tokenize("\x93"), [])

    def test_empty_and_blank_text_give_no_tokens(self):
        self.assertEqual(TK.tokenize(""), [])
        self.assertEqual(TK.tokenize("  \n\t "), [])


class SentenceTests(unittest.TestCase):
    def test_sentences_end_after_each_full_stop(self):
        self.assertEqual(TK.tokenize_sentences("ሀ ለ። መ ሰ።"), [["ሀ", "ለ", "።"], ["መ", "ሰ", "።"]])

    def test_text_without_a_full_stop_is_one_sentence(self):
        self.assertEqual(TK.tokenize_sentences("ሀ ለ መ"), [["ሀ", "ለ", "መ"]])

    def test_an_unfinished_last_sentence_is_kept(self):
        self.assertEqual(len(TK.tokenize_sentences("ሀ። ለ መ")), 2)

    def test_exclamation_and_comma_are_not_boundaries(self):
        self.assertEqual(len(TK.tokenize_sentences("ሀ ! ለ ፣ መ።")), 1)


class SharedRuleTests(unittest.TestCase):
    def test_preprocessing_and_tokenizer_split_attached_marks_identically(self):
        log = P.DecisionLog()
        for word in ("ወሎ፣", '"ሚና"', "ሰላም።።", "ተፈጸመ።", "ከ25", "አ.ም"):
            pieces = P.split_attached_marks(P.Token(1, word, "N"), log)
            self.assertEqual([t.word for t in pieces], TK.tokenize(word), word)


class RoundTripTests(unittest.TestCase):
    """The training sentences, written as plain text and tokenised again, must give the same tokens."""

    @classmethod
    def setUpClass(cls):
        paths = [ROOT / "data/processed/train.json", ROOT / "data/processed/validation.json"]
        if not all(p.exists() for p in paths):
            raise unittest.SkipTest("processed files not found")
        cls.records = [r for p in paths for r in load_records(p)]

    def test_tokenising_the_written_out_sentences_gives_back_the_same_tokens(self):
        for record in self.records:
            self.assertEqual(TK.tokenize(" ".join(record["words"])), record["words"], record["sentence_id"])

    def test_each_written_out_sentence_is_one_sentence(self):
        for record in self.records:
            self.assertEqual(TK.tokenize_sentences(" ".join(record["words"])), [record["words"]])


if __name__ == "__main__":
    unittest.main()