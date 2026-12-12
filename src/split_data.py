"""Task 1c: corpus statistics and the article-level train/validation/test split.

Reads data/processed/all_sentences.json (written by preprocess.py) and writes:
    data/processed/train|validation|test.json   sentence-level files (article ids kept)
    data/processed/train|validation|test.tsv    the same sentences as: sentence_id, word, tag
    data/processed/article_split.csv            which subset every article was assigned to
    data/processed/split_info.json              seed, method and sizes of the split
    results/statistics/corpus_summary.csv       the Task 1 summary table
    results/statistics/tag_inventory.csv        count and share of every tag
    results/figures/tag_distribution.png        bar chart of the tag counts

Run from the project root:   python src/split_data.py
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from preprocess import sha256_of, write_sentences_json

SEED = 42
TRAIN_SHARE, VALIDATION_SHARE = 0.8, 0.1  # the test subset gets the remaining articles
SUBSETS = ("train", "validation", "test")


# The split
def load_records(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_articles(article_ids, seed=SEED):
    """Shuffle the article ids once with a fixed seed and cut the list 80% / 10% / 10%.

    The ids are sorted first, so the result does not depend on the order of the file.
    Sizes: train = round(0.8 * n), validation = round(0.1 * n), test = all the rest.
    """
    ids = sorted(set(article_ids))
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = round(TRAIN_SHARE * n)
    n_validation = round(VALIDATION_SHARE * n)
    return {"train": ids[:n_train],
            "validation": ids[n_train:n_train + n_validation],
            "test": ids[n_train + n_validation:]}


def check_split(split, all_article_ids):
    """No article is in two subsets, none is lost and none is duplicated."""
    sets = {name: set(ids) for name, ids in split.items()}
    for name in SUBSETS:
        assert len(split[name]) == len(sets[name]), f"duplicate article in {name}"
    assert sets["train"].isdisjoint(sets["validation"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["validation"].isdisjoint(sets["test"])
    assert sets["train"] | sets["validation"] | sets["test"] == set(all_article_ids)


def subset_records(records, split):
    """Give every sentence to the subset of its article. Sentence order is kept."""
    subset_of = {article: name for name, ids in split.items() for article in ids}
    out = {name: [] for name in SUBSETS}
    for record in records:
        out[subset_of[record["article_id"]]].append(record)
    return out


# Statistics
def subset_stats(records):
    words = [w for r in records for w in r["words"]]
    return {"Articles": len({r["article_id"] for r in records}),
            "Sentences": len(records),
            "Tokens": len(words),
            "Word types": len(set(words)),
            "Tags": len({t for r in records for t in r["tags"]})}


def unseen_share(records, vocabulary):
    """Percentage of tokens whose word does not occur in the training vocabulary."""
    words = [w for r in records for w in r["words"]]
    return sum(1 for w in words if w not in vocabulary) / len(words) * 100


def build_summary(subsets, all_records):
    """Rows of the summary table: a measure and its value for overall, train, validation, test."""
    columns = {"Overall": all_records, **subsets}
    stats = {name: subset_stats(recs) for name, recs in columns.items()}
    total_tokens = stats["Overall"]["Tokens"]
    vocabulary = {w for r in subsets["train"] for w in r["words"]}
    all_tags = {t for r in all_records for t in r["tags"]}
    rows = []
    for measure in ("Articles", "Sentences", "Tokens", "Word types", "Tags"):
        rows.append([measure] + [stats[name][measure] for name in columns])
    rows.append(["Share of tokens (%)"] + [f"{stats[n]['Tokens'] / total_tokens * 100:.1f}" for n in columns])
    rows.append(["Mean sentence length"] + [f"{stats[n]['Tokens'] / stats[n]['Sentences']:.1f}" for n in columns])
    rows.append(["Tokens unseen in train (%)", "-", "-"]
                + [f"{unseen_share(subsets[n], vocabulary):.1f}" for n in ("validation", "test")])
    absent = {n: sorted(all_tags - {t for r in subsets[n] for t in r["tags"]}) for n in SUBSETS}
    rows.append(["Tags absent from the subset", "-"] + [" ".join(absent[n]) or "none" for n in SUBSETS])
    return list(columns), rows


def build_tag_inventory(subsets, all_records):
    """Rows: tag, count and share overall, then the count in each subset."""
    overall = Counter(t for r in all_records for t in r["tags"])
    per_subset = {n: Counter(t for r in subsets[n] for t in r["tags"]) for n in SUBSETS}
    total = sum(overall.values())
    rows = []
    for tag, count in overall.most_common():
        rows.append([tag, count, f"{count / total * 100:.2f}"] + [per_subset[n][tag] for n in SUBSETS])
    return rows


# Output files
def write_tsv(records, path):
    """The assignment's long format: one token per line with its sentence id."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("sentence_id\tword\ttag\n")
        for record in records:
            for word, tag in zip(record["words"], record["tags"]):
                assert "\t" not in word and "\n" not in word, word
                f.write(f"{record['sentence_id']}\t{word}\t{tag}\n")


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_article_split(subsets, split, path):
    per_article = {}
    for name in SUBSETS:
        for record in subsets[name]:
            entry = per_article.setdefault(record["article_id"], [name, 0, 0])
            entry[1] += 1
            entry[2] += len(record["words"])
    rows = []
    for name in SUBSETS:
        for article in sorted(split[name]):
            _, n_sentences, n_tokens = per_article[article]
            prefix = re.match(r"[A-Za-z]+", article).group(0)
            rows.append([article, name, prefix, n_sentences, n_tokens])
    write_csv(path, ["article_id", "subset", "source_prefix", "sentences", "tokens"], rows)
    return rows


def write_tag_figure(inventory_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tags = [row[0] for row in inventory_rows]
    counts = [row[1] for row in inventory_rows]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(tags, counts, color="#3b6ea5")
    ax.set_yscale("log")
    ax.set_ylabel("tokens (log scale)")
    ax.set_title("WIC tag distribution after preprocessing")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Split the preprocessed WIC corpus by article.")
    parser.add_argument("--input", default="data/processed/all_sentences.json")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--stats-dir", default="results/statistics")
    parser.add_argument("--fig-dir", default="results/figures")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    records = load_records(args.input)
    article_ids = [r["article_id"] for r in records]
    split = split_articles(article_ids, args.seed)
    check_split(split, article_ids)
    subsets = subset_records(records, split)
    assert sum(len(v) for v in subsets.values()) == len(records)

    out_dir, stats_dir, fig_dir = Path(args.out_dir), Path(args.stats_dir), Path(args.fig_dir)
    for directory in (out_dir, stats_dir, fig_dir):
        directory.mkdir(parents=True, exist_ok=True)

    for name in SUBSETS:
        write_sentences_json(subsets[name], out_dir / f"{name}.json")
        write_tsv(subsets[name], out_dir / f"{name}.tsv")
    write_article_split(subsets, split, out_dir / "article_split.csv")
    info = {"seed": args.seed,
            "method": "sort the article ids, shuffle once with random.Random(seed), "
                      "take the first 80% as train, the next 10% as validation, the rest as test",
            "articles": {name: len(split[name]) for name in SUBSETS},
            "sentences": {name: len(subsets[name]) for name in SUBSETS}}
    (out_dir / "split_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    header, rows = build_summary(subsets, records)
    write_csv(stats_dir / "corpus_summary.csv", ["Measure"] + header, rows)
    inventory = build_tag_inventory(subsets, records)
    write_csv(stats_dir / "tag_inventory.csv",
              ["tag", "count", "share_percent", "train", "validation", "test"], inventory)
    write_tag_figure(inventory, fig_dir / "tag_distribution.png")

    print(f"Seed: {args.seed}\n")
    print(f"{'Measure':<30}" + "".join(f"{h:>14}" for h in header))
    for row in rows[:-1]:
        print(f"{row[0]:<30}" + "".join(f"{(f'{v:,}' if isinstance(v, int) else v):>14}" for v in row[1:]))
    print()
    for name, tags in zip(SUBSETS, rows[-1][2:]):
        print(f"Tags absent from {name}: {tags}")
    print()
    for name in SUBSETS:
        print(f"SHA-256 {name + '.json':<16}{sha256_of(out_dir / (name + '.json'))}")


if __name__ == "__main__":
    main()