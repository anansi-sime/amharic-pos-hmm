"""Tests for src/preprocess.py (Task 1b). Run from the project root:

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import preprocess as P  # noqa: E402
from preprocess import DecisionLog, Token  # noqa: E402


def rows(*items):
    """Build parse_articles-style rows from (word, tag) pairs; numbering lines from 1."""
    return [(i, [word, tag, "x"]) for i, (word, tag) in enumerate(items, start=1)]


def words_tags(tokens):
    return [(t.word, t.tag) for t in tokens]


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.log = DecisionLog()

    def test_lone_u0093_becomes_a_quotation_mark(self):
        out = P.clean_part(rows(("\x93", "PUNC")), self.log)
        self.assertEqual(words_tags(out), [('"', "PUNC")])
        self.assertEqual(self.log.counts["D2 replace lone U+0093 with a quotation mark"], 1)

    def test_control_character_inside_a_word_is_deleted(self):
        out = P.clean_part(rows(("ተገለ\x91ጸ", "V")), self.log)
        self.assertEqual(words_tags(out), [("ተገለጸ", "V")])
        self.assertEqual(self.log.counts["D2 delete a control character inside a word"], 1)

    def test_numeric_two_column_line_is_dropped(self):
        out = P.clean_part([(1, ["1 298", "1 298"])], self.log)
        self.assertEqual(out, [])
        self.assertEqual(self.log.counts["D3 drop a two-column numeric line"], 1)

    def test_two_column_full_stop_is_retagged(self):
        out = P.clean_part([(1, ["።", "::"])], self.log)
        self.assertEqual(words_tags(out), [("።", "PUNC")])
        self.assertEqual(self.log.counts["D4 retag a punctuation-only token as PUNC"], 1)

    def test_punctuation_only_token_gets_punc(self):
        out = P.clean_part(rows(("።", "V")), self.log)
        self.assertEqual(words_tags(out), [("።", "PUNC")])

    def test_attached_mark_is_split_and_word_keeps_its_tag(self):
        out = P.clean_part(rows(("ወሎ፣", "N")), self.log)
        self.assertEqual(words_tags(out), [("ወሎ", "N"), ("፣", "PUNC")])
        self.assertEqual(self.log.counts["D5 split attached marks: PUNC tokens created"], 1)

    def test_marks_at_both_ends_are_split(self):
        out = P.clean_part(rows(('"ሚና"', "N")), self.log)
        self.assertEqual(words_tags(out), [('"', "PUNC"), ("ሚና", "N"), ('"', "PUNC")])

    def test_attached_full_stop_is_counted_as_exposed_sentence_end(self):
        P.clean_part(rows(("ተፈጸመ።", "V")), self.log)
        self.assertEqual(self.log.counts["D5 split attached marks: splits that expose a sentence-final stop"], 1)

    def test_clean_words_and_inner_punctuation_are_untouched(self):
        out = P.clean_part(rows(("አ.ም", "N"), ("6.8", "NUMCR")), self.log)
        self.assertEqual(words_tags(out), [("አ.ም", "N"), ("6.8", "NUMCR")])

    def test_unexpected_column_count_stops_the_run(self):
        with self.assertRaises(ValueError):
            P.clean_part([(1, ["a", "N", "a", "extra"])], self.log)


class SentenceTests(unittest.TestCase):
    def setUp(self):
        self.log = DecisionLog()

    def test_unusable_tokens(self):
        self.assertTrue(P.is_unusable(Token(1, "", "V")))
        self.assertTrue(P.is_unusable(Token(1, "ላይ", "PUNC")))
        self.assertTrue(P.is_unusable(Token(1, "ተገኙ ቭ ።", "PUNC")))
        self.assertFalse(P.is_unusable(Token(1, '" "', "PUNC")))
        self.assertFalse(P.is_unusable(Token(1, "ላይ", "PREP")))

    def test_segmentation_cuts_after_each_full_stop(self):
        tokens = [Token(1, "a", "N"), Token(2, "።", "PUNC"), Token(3, "b", "N"), Token(4, "።", "PUNC")]
        self.assertEqual([len(s) for s in P.segment(tokens)], [2, 2])

    def test_fused_unusable_token_ends_its_sentence(self):
        tokens = [Token(1, "a", "N"), Token(2, "ተገኙ ቭ ።", "PUNC"), Token(3, "b", "N"), Token(4, "።", "PUNC")]
        self.assertEqual([len(s) for s in P.segment(tokens)], [2, 2])

    def test_exclamation_mark_is_not_a_boundary(self):
        tokens = [Token(1, "a", "N"), Token(2, "!", "PUNC"), Token(3, "b", "N"), Token(4, "።", "PUNC")]
        self.assertEqual(len(P.segment(tokens)), 1)

    def test_sentence_with_unusable_token_is_removed_whole(self):
        cleaned = [{"article_id": "a1", "part": "body", "tokens": [
            Token(1, "x", "N"), Token(2, "ላይ", "PUNC"), Token(3, "።", "PUNC"),
            Token(4, "y", "N"), Token(5, "።", "PUNC")]}]
        out = P.run_sentences(cleaned, self.log)
        self.assertEqual(len(out), 1)
        self.assertEqual(words_tags(out[0]["tokens"]), [("y", "N"), ("።", "PUNC")])
        self.assertEqual(self.log.counts["D6 sentences removed"], 1)
        self.assertEqual(self.log.counts["D6 tokens in removed sentences"], 3)

    def test_multiword_token_is_split_and_tag_is_copied(self):
        out = P.split_multiword(Token(1, "ኪሎ ሜትር", "N"), self.log)
        self.assertEqual(words_tags(out), [("ኪሎ", "N"), ("ሜትር", "N")])

    def test_spaced_hyphen_piece_becomes_punc(self):
        out = P.split_multiword(Token(1, "ህገ - ወጥ", "N"), self.log)
        self.assertEqual(words_tags(out), [("ህገ", "N"), ("-", "PUNC"), ("ወጥ", "N")])

    def test_quotation_mark_piece_is_split_off(self):
        out = P.split_multiword(Token(1, '" ባህላዊ', "ADJ"), self.log)
        self.assertEqual(words_tags(out), [('"', "PUNC"), ("ባህላዊ", "ADJ")])
        out = P.split_multiword(Token(2, '"ሴፍቲ ካቢኔት"', "N"), self.log)
        self.assertEqual(words_tags(out), [('"', "PUNC"), ("ሴፍቲ", "N"), ("ካቢኔት", "N"), ('"', "PUNC")])

    def test_token_made_of_two_quotation_marks_is_kept_as_two_punc_tokens(self):
        cleaned = [{"article_id": "a1", "part": "body", "tokens": [
            Token(1, "x", "N"), Token(2, '" "', "PUNC"), Token(3, "።", "PUNC")]}]
        out = P.run_sentences(cleaned, self.log)
        self.assertEqual(words_tags(out[0]["tokens"]), [("x", "N"), ('"', "PUNC"), ('"', "PUNC"), ("።", "PUNC")])


class ArticleTests(unittest.TestCase):
    def test_duplicate_body_is_dropped_and_first_copy_kept(self):
        body = rows(("a", "N"), ("።", "PUNC"))
        articles = [{"id": "x1", "line": 1, "title": [], "body": body},
                    {"id": "x2", "line": 10, "title": [], "body": list(body)},
                    {"id": "x3", "line": 20, "title": [], "body": rows(("b", "N"), ("።", "PUNC"))}]
        log = DecisionLog()
        kept = P.drop_duplicate_articles(articles, log)
        self.assertEqual([a["id"] for a in kept], ["x1", "x3"])
        self.assertEqual(log.counts["D8 drop duplicate article"], 1)


class WholeCorpusTests(unittest.TestCase):
    """Runs the full pipeline on data/raw/wic.vert.gz (takes a few seconds)."""

    @classmethod
    def setUpClass(cls):
        raw = ROOT / "data" / "raw" / "wic.vert.gz"
        if not raw.exists():
            raise unittest.SkipTest("data/raw/wic.vert.gz not found")
        cls.log, cls.summary, cls.records = P.run_pipeline(raw)
        cls.s = dict(cls.summary)

    def test_every_sentence_has_equal_words_and_tags(self):
        for record in self.records:
            self.assertEqual(len(record["words"]), len(record["tags"]))

    def test_sentence_ids_are_unique_and_consecutive(self):
        self.assertEqual([r["sentence_id"] for r in self.records], list(range(1, len(self.records) + 1)))

    def test_every_sentence_ends_with_a_full_stop_and_has_no_other(self):
        for record in self.records:
            self.assertEqual(record["words"][-1], "።")
            self.assertNotIn("።", record["words"][:-1])

    def test_every_sentence_records_its_article_and_part(self):
        for record in self.records:
            self.assertIn(record["part"], ("title", "body"))
            self.assertTrue(record["article_id"])

    def test_only_the_original_31_tags_remain(self):
        tags = {t for r in self.records for t in r["tags"]}
        self.assertEqual(len(tags), 31)
        self.assertNotIn("::", tags)

    def test_token_counts_reconcile_with_the_log(self):
        c = self.log.counts
        expected = (self.s["Tokens after D8 and D2-D5"] - c["D6 tokens in removed sentences"]
                    + c["D7 split multi-word tokens: extra tokens created"]
                    + c["D7 split attached marks: PUNC tokens created"])
        self.assertEqual(self.s["Tokens kept"], expected)

    def test_sentence_counts_reconcile(self):
        self.assertEqual(self.s["Sentences found (D9)"], self.s["Sentences removed (D6)"] + self.s["Sentences kept"])

    def test_raw_token_counts_reconcile(self):
        c = self.log.counts
        expected = (self.s["Word lines in the raw file"] - c["D8 tokens in dropped articles"]
                    - c["D3 drop a two-column numeric line"] + c["D5 split attached marks: PUNC tokens created"])
        self.assertEqual(self.s["Tokens after D8 and D2-D5"], expected)

    def test_running_twice_gives_identical_records(self):
        raw = ROOT / "data" / "raw" / "wic.vert.gz"
        _, _, again = P.run_pipeline(raw)
        self.assertEqual(self.records, again)


if __name__ == "__main__":
    unittest.main()