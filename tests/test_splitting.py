"""Tests for src/split_data.py (Task 1c). Run from the project root:

    python -m unittest discover -s tests -v
"""
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import split_data as S  # noqa: E402


def make_records(article_sizes):
    """Fake sentence records: article_sizes maps an article id to its number of sentences."""
    records, number = [], 0
    for article, n_sentences in article_sizes.items():
        for _ in range(n_sentences):
            number += 1
            records.append({"sentence_id": number, "article_id": article, "part": "body",
                            "first_line": number, "words": ["w", "።"], "tags": ["N", "PUNC"]})
    return records


class SplitTests(unittest.TestCase):
    def test_seed_is_the_agreed_one(self):
        self.assertEqual(S.SEED, 42)

    def test_sizes_for_the_real_number_of_articles(self):
        split = S.split_articles([f"a{i:04d}" for i in range(1064)])
        self.assertEqual([len(split[n]) for n in S.SUBSETS], [851, 106, 107])

    def test_sizes_for_a_small_corpus(self):
        split = S.split_articles(list("abcdefghij"))
        self.assertEqual([len(split[n]) for n in S.SUBSETS], [8, 1, 1])

    def test_subsets_are_disjoint_and_cover_every_article(self):
        ids = [f"a{i}" for i in range(200)]
        split = S.split_articles(ids)
        S.check_split(split, ids)  # raises AssertionError if not

    def test_same_seed_gives_the_same_split(self):
        ids = [f"a{i}" for i in range(100)]
        self.assertEqual(S.split_articles(ids, 42), S.split_articles(ids, 42))

    def test_result_does_not_depend_on_the_order_of_the_input(self):
        ids = [f"a{i}" for i in range(100)]
        shuffled = ids[:]
        random.Random(7).shuffle(shuffled)
        self.assertEqual(S.split_articles(ids), S.split_articles(shuffled))

    def test_duplicate_ids_in_the_input_are_counted_once(self):
        ids = [f"a{i}" for i in range(50)]
        self.assertEqual(S.split_articles(ids), S.split_articles(ids + ids))

    def test_a_different_seed_gives_a_different_split(self):
        ids = [f"a{i}" for i in range(100)]
        self.assertNotEqual(S.split_articles(ids, 1), S.split_articles(ids, 2))

    def test_check_split_detects_an_article_in_two_subsets(self):
        bad = {"train": ["a", "b"], "validation": ["b"], "test": ["c"]}
        with self.assertRaises(AssertionError):
            S.check_split(bad, ["a", "b", "c"])

    def test_check_split_detects_a_lost_article(self):
        bad = {"train": ["a"], "validation": ["b"], "test": []}
        with self.assertRaises(AssertionError):
            S.check_split(bad, ["a", "b", "c"])


class SubsetTests(unittest.TestCase):
    def test_all_sentences_of_an_article_go_to_one_subset_in_their_original_order(self):
        records = make_records({f"a{i}": 3 for i in range(30)})
        split = S.split_articles([r["article_id"] for r in records])
        subsets = S.subset_records(records, split)
        self.assertEqual(sum(len(v) for v in subsets.values()), len(records))
        for name, recs in subsets.items():
            self.assertEqual({r["article_id"] for r in recs}, set(split[name]))
            ids = [r["sentence_id"] for r in recs]
            self.assertEqual(ids, sorted(ids))

    def test_summary_counts_add_up(self):
        records = make_records({f"a{i}": 2 for i in range(40)})
        split = S.split_articles([r["article_id"] for r in records])
        subsets = S.subset_records(records, split)
        header, rows = S.build_summary(subsets, records)
        table = {row[0]: row[1:] for row in rows}
        for measure in ("Articles", "Sentences", "Tokens"):
            overall, train, validation, test = table[measure]
            self.assertEqual(overall, train + validation + test)

    def test_tag_inventory_counts_add_up(self):
        records = make_records({f"a{i}": 2 for i in range(40)})
        split = S.split_articles([r["article_id"] for r in records])
        rows = S.build_tag_inventory(S.subset_records(records, split), records)
        for tag, count, share, train, validation, test in rows:
            self.assertEqual(count, train + validation + test)
        self.assertAlmostEqual(sum(float(row[2]) for row in rows), 100.0, places=1)


class SavedFilesTests(unittest.TestCase):
    """Checks the files in data/processed against the code (skipped if they are missing)."""

    @classmethod
    def setUpClass(cls):
        processed = ROOT / "data" / "processed"
        needed = ["all_sentences.json", "train.json", "validation.json", "test.json", "split_info.json"]
        if not all((processed / name).exists() for name in needed):
            raise unittest.SkipTest("processed files not found; run preprocess.py and split_data.py")
        cls.all = S.load_records(processed / "all_sentences.json")
        cls.saved = {name: S.load_records(processed / f"{name}.json") for name in S.SUBSETS}
        cls.info = json.loads((processed / "split_info.json").read_text(encoding="utf-8"))

    def test_saved_files_match_a_fresh_split(self):
        split = S.split_articles([r["article_id"] for r in self.all], self.info["seed"])
        fresh = S.subset_records(self.all, split)
        for name in S.SUBSETS:
            self.assertEqual(self.saved[name], fresh[name])

    def test_the_recorded_seed_is_the_agreed_one(self):
        self.assertEqual(self.info["seed"], S.SEED)

    def test_no_article_appears_in_two_saved_files(self):
        articles = {name: {r["article_id"] for r in recs} for name, recs in self.saved.items()}
        self.assertTrue(articles["train"].isdisjoint(articles["validation"]))
        self.assertTrue(articles["train"].isdisjoint(articles["test"]))
        self.assertTrue(articles["validation"].isdisjoint(articles["test"]))

    def test_no_sentence_is_lost_or_duplicated(self):
        saved_ids = sorted(r["sentence_id"] for recs in self.saved.values() for r in recs)
        self.assertEqual(saved_ids, sorted(r["sentence_id"] for r in self.all))

    def test_split_info_matches_the_files(self):
        for name in S.SUBSETS:
            self.assertEqual(self.info["sentences"][name], len(self.saved[name]))
            self.assertEqual(self.info["articles"][name], len({r["article_id"] for r in self.saved[name]}))

    def test_tsv_files_have_one_line_per_token(self):
        processed = ROOT / "data" / "processed"
        for name in S.SUBSETS:
            lines = (processed / f"{name}.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "sentence_id\tword\ttag")
            self.assertEqual(len(lines) - 1, sum(len(r["words"]) for r in self.saved[name]))


if __name__ == "__main__":
    unittest.main()