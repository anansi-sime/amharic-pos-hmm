"""Tests for src/tagger.py (Task 4). Run from the project root:

    python -m unittest discover -s tests -v
"""
import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import estimate_hmm  # noqa: E402
import tagger as TG  # noqa: E402
from split_data import load_records  # noqa: E402


@unittest.skipUnless((ROOT / "models" / "model_config.json").exists(), "saved model not found")
class TaggerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tagger = TG.load_tagger(ROOT / "models")

    def test_loading_and_tagging_never_retrain(self):
        with mock.patch.object(estimate_hmm, "train_model", side_effect=AssertionError("retrained")), \
                mock.patch.object(estimate_hmm, "count_parameters", side_effect=AssertionError("retrained")):
            tagger = TG.load_tagger(ROOT / "models")
            results = TG.tag_text(tagger, "ተማሪዎች በትምህርት ቤት ውስጥ ያነባሉ።")
        self.assertEqual(len(results), 1)

    def test_every_token_gets_one_tag_and_the_sentence_ends_with_punc(self):
        (result,) = TG.tag_text(self.tagger, "ጠቅላይ ሚኒስትሩ ዛሬ ተወያዩ።")
        self.assertEqual(len(result.words), len(result.tags))
        self.assertEqual(result.words[-1], "።")
        self.assertEqual(result.tags[-1], "PUNC")

    def test_attached_marks_are_tokenised_before_tagging(self):
        (result,) = TG.tag_text(self.tagger, "ተገኝተዋል፤ ተጠናቋል።")
        self.assertEqual(result.words, ["ተገኝተዋል", "፤", "ተጠናቋል", "።"])

    def test_unknown_words_are_marked_and_known_words_are_not(self):
        (result,) = TG.tag_text(self.tagger, "ዘዘዘዘ ።")
        self.assertEqual(result.unknown, [True, False])
        text = TG.format_result(result, 1)
        self.assertEqual(sum("<UNK>" in line for line in text.splitlines()), 1)

    def test_two_sentences_in_one_text_are_tagged_separately(self):
        self.assertEqual(len(TG.tag_text(self.tagger, "ዛሬ ተወያዩ። ትናንት ተጠናቋል።")), 2)

    def test_empty_text_gives_no_results(self):
        self.assertEqual(TG.tag_text(self.tagger, "   "), [])

    def test_csv_rows_match_the_printed_tokens(self):
        blocks, rows = TG.tag_many(self.tagger, ["ዛሬ ተወያዩ።", "ትናንት ተጠናቋል።"])
        self.assertEqual(len(blocks), 2)
        self.assertEqual([r[0] for r in rows], [1, 1, 1, 2, 2, 2])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.csv"
            TG.write_csv(rows, path)
            with open(path, encoding="utf-8") as f:
                saved = list(csv.reader(f))
        self.assertEqual(saved[0], ["sentence_id", "position", "word", "tag", "status"])
        self.assertEqual(len(saved) - 1, len(rows))


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *args):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        return subprocess.run([sys.executable, str(ROOT / "src" / "tagger.py"), *args], cwd=ROOT, env=env,
                              capture_output=True, text=True, encoding="utf-8")

    @unittest.skipUnless((ROOT / "models" / "model_config.json").exists(), "saved model not found")
    def test_command_line_prints_each_word_beside_its_tag(self):
        done = self.run_cli("ፕሮፌሰሩ አዲስ ሮቦት ፈጠሩ።")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("Sentence 1", done.stdout)
        self.assertIn("PUNC", done.stdout)
        self.assertIn("<UNK>", done.stdout)

    def test_a_missing_model_gives_a_clear_message(self):
        done = self.run_cli("ሰላም።", "--model-dir", "/nonexistent/model")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("No saved model", done.stderr)


class DemoSentenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "data" / "demo" / "demo_sentences.txt"
        if not cls.path.exists():
            raise unittest.SkipTest("demo sentences not found")
        cls.lines = TG.read_lines(cls.path)

    def test_there_are_at_least_five_sentences(self):
        self.assertGreaterEqual(len(self.lines), 5)

    def test_each_line_is_one_sentence_ending_with_a_full_stop(self):
        from tokenizer import tokenize_sentences
        for line in self.lines:
            sentences = tokenize_sentences(line)
            self.assertEqual(len(sentences), 1, line)
            self.assertEqual(sentences[0][-1], "።", line)

    def test_no_demo_sentence_occurs_in_wic(self):
        from tokenizer import tokenize
        wic = ROOT / "data" / "processed" / "all_sentences.json"
        if not wic.exists():
            self.skipTest("all_sentences.json not found")
        known = {tuple(r["words"]) for r in load_records(wic)}
        for line in self.lines:
            self.assertNotIn(tuple(tokenize(line)), known, line)


if __name__ == "__main__":
    unittest.main()