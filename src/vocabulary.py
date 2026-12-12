"""Task 2a: the training vocabulary and the <UNK> mapping.

A word is kept in the vocabulary V only if it occurs MORE than k times in the training set
(k is 1 or 2, chosen later on the validation set). Every other word is mapped to <UNK>.
<UNK> itself is not part of V: the "+ 1" in the smoothing formula |V| + 1 stands for it.

Only the training and validation files are read here; the test file is never opened.

Run from the project root:   python src/vocabulary.py
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from split_data import load_records

UNK = "<UNK>"
THRESHOLDS = (1, 2)


def count_words(records):
    """Frequency of every word over all tokens of the given sentence records."""
    counts = Counter()
    for record in records:
        counts.update(record["words"])
    return counts


def build_vocabulary(word_counts, k):
    """Words that occur more than k times, most frequent first (ties in alphabetical order)."""
    kept = [(word, count) for word, count in word_counts.items() if count > k]
    kept.sort(key=lambda item: (-item[1], item[0]))
    return [word for word, _ in kept]


def map_word(word, vocabulary):
    """The word itself if it is in the vocabulary (a set), otherwise <UNK>."""
    return word if word in vocabulary else UNK


def map_words(words, vocabulary):
    """Map a list of words. Returns (mapped words, flags) where a flag is True for a word mapped to <UNK>."""
    mapped = [map_word(w, vocabulary) for w in words]
    return mapped, [m == UNK for m in mapped]


def summarize(train_counts, validation_records, k):
    """Numbers that describe the effect of the threshold k."""
    vocabulary = set(build_vocabulary(train_counts, k))
    train_tokens = sum(train_counts.values())
    unk_types = sum(1 for word in train_counts if word not in vocabulary)
    unk_tokens = sum(count for word, count in train_counts.items() if word not in vocabulary)
    validation_words = [w for r in validation_records for w in r["words"]]
    validation_unk = sum(1 for w in validation_words if w not in vocabulary)
    return {"k": k,
            "vocabulary_size": len(vocabulary),
            "training_word_types": len(train_counts),
            "training_types_mapped_to_unk": unk_types,
            "training_tokens": train_tokens,
            "training_tokens_mapped_to_unk": unk_tokens,
            "training_unk_percent": f"{unk_tokens / train_tokens * 100:.2f}",
            "validation_tokens": len(validation_words),
            "validation_tokens_mapped_to_unk": validation_unk,
            "validation_unk_percent": f"{validation_unk / len(validation_words) * 100:.2f}"}


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Training vocabulary and <UNK> statistics.")
    parser.add_argument("--train", default="data/processed/train.json")
    parser.add_argument("--validation", default="data/processed/validation.json")
    parser.add_argument("--stats-dir", default="results/statistics")
    args = parser.parse_args()

    train = load_records(args.train)
    validation = load_records(args.validation)
    counts = count_words(train)
    assert UNK not in counts, "the corpus itself contains the string <UNK>"

    stats_dir = Path(args.stats_dir)
    stats_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    write_csv(stats_dir / "word_frequency.csv", ["word", "count"], ordered)
    summaries = [summarize(counts, validation, k) for k in THRESHOLDS]
    header = list(summaries[0])
    write_csv(stats_dir / "unknown_word_summary.csv", header, [[s[h] for h in header] for s in summaries])

    print(f"Training tokens: {sum(counts.values()):,} | word types: {len(counts):,} | "
          f"types seen once: {sum(1 for c in counts.values() if c == 1):,}")
    print()
    print(f"{'k':<4}{'|V|':>9}{'types->UNK':>13}{'train tokens->UNK':>20}{'validation tokens->UNK':>25}")
    for s in summaries:
        print(f"{s['k']:<4}{s['vocabulary_size']:>9,}{s['training_types_mapped_to_unk']:>13,}"
              f"{s['training_tokens_mapped_to_unk']:>12,} ({s['training_unk_percent']:>5}%)"
              f"{s['validation_tokens_mapped_to_unk']:>14,} ({s['validation_unk_percent']:>5}%)")
    print()
    print("Most frequent training words:", ordered[:8])


if __name__ == "__main__":
    main()