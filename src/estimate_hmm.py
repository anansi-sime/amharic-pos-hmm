"""Task 2b: estimate the HMM parameters pi, A and B from the training set.

All counts come from the training file only. The smoothed probabilities follow the assignment:

    pi(t)     = (C_start(t) + alpha) / (N_sentences + alpha * |T|)         (our reading, see M2)
    A(t'->t)  = (C(t', t) + alpha) / (C(t', .) + alpha * |T|)
    B(t, w)   = (C(t, w) + alpha) / (C(t) + alpha * (|V| + 1))

where C(t', .) counts t' only where it has a successor in the same sentence, and the "+ 1" in |V| + 1
stands for <UNK>.

Run from the project root, for example:
    python src/estimate_hmm.py --k 1 --alpha 0.1            (print the checks only)
    python src/estimate_hmm.py --k 1 --alpha 0.1 --save     (also write the model and the exports)
"""
import argparse
import csv
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from preprocess import sha256_of
from split_data import load_records
from vocabulary import UNK, build_vocabulary, count_words


@dataclass
class Counts:
    """Raw counts from the training set. `emissions` has one extra last column for <UNK>."""
    tags: list
    vocabulary: list
    start: np.ndarray
    transitions: np.ndarray
    emissions: np.ndarray
    n_sentences: int
    n_tokens: int


@dataclass
class Model:
    """Smoothed probabilities. B has one column per vocabulary word, then one for <UNK>."""
    tags: list
    vocabulary: list
    alpha: float
    k: int
    pi: np.ndarray
    A: np.ndarray
    B: np.ndarray


# ----------------------------------------------------------------------------------------
# Counting and smoothing
# ----------------------------------------------------------------------------------------
def count_parameters(records, k):
    """Count starts, transitions (inside sentences only) and emissions on the training records."""
    vocabulary = build_vocabulary(count_words(records), k)
    column = {word: i for i, word in enumerate(vocabulary)}
    unk_column = len(vocabulary)
    tags = sorted({t for r in records for t in r["tags"]})
    row = {tag: i for i, tag in enumerate(tags)}

    n_tags = len(tags)
    start = np.zeros(n_tags)
    transitions = np.zeros((n_tags, n_tags))
    emissions = np.zeros((n_tags, len(vocabulary) + 1))
    n_tokens = 0
    for record in records:
        tag_ids = [row[t] for t in record["tags"]]
        start[tag_ids[0]] += 1
        for previous, current in zip(tag_ids, tag_ids[1:]):  # never crosses a sentence boundary
            transitions[previous, current] += 1
        for tag_id, word in zip(tag_ids, record["words"]):
            emissions[tag_id, column.get(word, unk_column)] += 1  # a removed word counts as <UNK>
        n_tokens += len(tag_ids)
    return Counts(tags, vocabulary, start, transitions, emissions, len(records), n_tokens)


def check_counts(counts):
    """The counts must add up to the sizes of the training set."""
    assert counts.start.sum() == counts.n_sentences
    assert counts.transitions.sum() == counts.n_tokens - counts.n_sentences
    assert counts.emissions.sum() == counts.n_tokens


def smooth(counts, alpha, k):
    """Add-alpha smoothing of pi, A and B with the formulas of the assignment."""
    n_tags = len(counts.tags)
    n_columns = counts.emissions.shape[1]  # |V| + 1
    pi = (counts.start + alpha) / (counts.n_sentences + alpha * n_tags)
    A = (counts.transitions + alpha) / (counts.transitions.sum(axis=1, keepdims=True) + alpha * n_tags)
    B = (counts.emissions + alpha) / (counts.emissions.sum(axis=1, keepdims=True) + alpha * n_columns)
    return Model(counts.tags, counts.vocabulary, alpha, k, pi, A, B)


def train_model(records, k, alpha):
    counts = count_parameters(records, k)
    check_counts(counts)
    model = smooth(counts, alpha, k)
    check_model(model)
    return model, counts


def check_model(model):
    """Every distribution sums to 1 and every probability is positive and finite."""
    n_tags, n_columns = len(model.tags), len(model.vocabulary) + 1
    assert model.tags == sorted(model.tags) and len(set(model.tags)) == n_tags
    assert len(set(model.vocabulary)) == len(model.vocabulary) and UNK not in model.vocabulary
    assert model.pi.shape == (n_tags,)
    assert model.A.shape == (n_tags, n_tags)
    assert model.B.shape == (n_tags, n_columns)
    assert np.isclose(model.pi.sum(), 1.0)
    assert np.allclose(model.A.sum(axis=1), 1.0)
    assert np.allclose(model.B.sum(axis=1), 1.0)
    for matrix in (model.pi, model.A, model.B):
        assert np.all(np.isfinite(matrix)) and np.all(matrix > 0)


# ----------------------------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------------------------
def save_model(model, directory, config):
    """Write the model files. numpy .npy files are used because they are byte-for-byte reproducible."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tagset.json").write_text(json.dumps(model.tags, ensure_ascii=False) + "\n", encoding="utf-8")
    vocabulary = {"unk": UNK, "unk_column": len(model.vocabulary), "words": model.vocabulary}
    (directory / "vocabulary.json").write_text(json.dumps(vocabulary, ensure_ascii=False) + "\n", encoding="utf-8")
    np.save(directory / "pi.npy", model.pi)
    np.save(directory / "A.npy", model.A)
    np.save(directory / "B.npy", model.B)
    config = {"alpha": model.alpha, "k": model.k, "n_tags": len(model.tags),
              "vocabulary_size": len(model.vocabulary), "numpy_version": np.__version__,
              "python_version": platform.python_version(), **config}
    (directory / "model_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")


def load_model(directory):
    """Load a saved model from disk (no retraining)."""
    directory = Path(directory)
    tags = json.loads((directory / "tagset.json").read_text(encoding="utf-8"))
    vocabulary = json.loads((directory / "vocabulary.json").read_text(encoding="utf-8"))["words"]
    config = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    model = Model(tags, vocabulary, config["alpha"], config["k"], np.load(directory / "pi.npy"),
                  np.load(directory / "A.npy"), np.load(directory / "B.npy"))
    check_model(model)
    return model


def write_csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_exports(model, counts, directory, top_n=10):
    """Readable tables: pi, the transition matrix and the most probable words of every tag."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "initial_probabilities.csv", ["tag", "sentences_starting_with_tag", "probability"],
              [[t, int(counts.start[i]), f"{model.pi[i]:.6f}"] for i, t in enumerate(model.tags)])
    write_csv(directory / "transition_matrix.csv", ["previous_tag"] + model.tags,
              [[t] + [f"{p:.6f}" for p in model.A[i]] for i, t in enumerate(model.tags)])
    words = model.vocabulary + [UNK]
    rows = []
    for i, tag in enumerate(model.tags):
        order = sorted(range(len(words)), key=lambda j: (-counts.emissions[i, j], words[j]))[:top_n]
        for rank, j in enumerate(order, start=1):
            rows.append([tag, rank, words[j], int(counts.emissions[i, j]), f"{model.B[i, j]:.6f}"])
    write_csv(directory / "emission_top_words.csv", ["tag", "rank", "word", "count", "probability"], rows)


def write_heatmap(model, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(model.A, xticklabels=model.tags, yticklabels=model.tags, cmap="Blues", ax=ax,
                cbar_kws={"label": "P(next tag | previous tag)"})
    ax.set_xlabel("next tag")
    ax.set_ylabel("previous tag")
    ax.set_title(f"Transition probabilities A (alpha = {model.alpha}, k = {model.k})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------
def describe(model, counts):
    print(f"Tags: {len(model.tags)} | vocabulary: {len(model.vocabulary):,} words + {UNK} | "
          f"sentences: {counts.n_sentences:,} | tokens: {counts.n_tokens:,}")
    print(f"Counts reconcile: starts {int(counts.start.sum()):,} = sentences; "
          f"transitions {int(counts.transitions.sum()):,} = tokens - sentences; "
          f"emissions {int(counts.emissions.sum()):,} = tokens")
    print("Checks passed: pi and every row of A and B sum to 1; all probabilities are positive")
    first = np.argsort(-model.pi)[:5]
    print("\nMost likely first tags:", ", ".join(f"{model.tags[i]} {model.pi[i]:.3f}" for i in first))
    flat = np.argsort(-model.A, axis=None)[:5]
    pairs = [divmod(int(i), len(model.tags)) for i in flat]
    print("Highest transition probabilities:",
          ", ".join(f"{model.tags[p]}->{model.tags[c]} {model.A[p, c]:.3f}" for p, c in pairs))
    words = model.vocabulary + [UNK]
    for tag in ("PUNC", "V"):
        i = model.tags.index(tag)
        top = sorted(range(len(words)), key=lambda j: (-counts.emissions[i, j], words[j]))[:4]
        print(f"Most frequent words of {tag}:", ", ".join(f"{words[j]} ({int(counts.emissions[i, j])})" for j in top))
    i = model.tags.index("N")
    print(f"Probability that N emits <UNK>: {model.B[i, -1]:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Estimate pi, A and B from the training set.")
    parser.add_argument("--train", default="data/processed/train.json")
    parser.add_argument("--k", type=int, required=True, help="rare-word threshold (words seen k times or fewer become <UNK>)")
    parser.add_argument("--alpha", type=float, required=True, help="add-alpha smoothing value")
    parser.add_argument("--save", action="store_true", help="write the model files and the readable exports")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--params-dir", default="results/parameters")
    parser.add_argument("--fig-dir", default="results/figures")
    args = parser.parse_args()

    records = load_records(args.train)
    model, counts = train_model(records, args.k, args.alpha)
    print(f"Estimated from {args.train} with k = {args.k}, alpha = {args.alpha}\n")
    describe(model, counts)

    if args.save:
        save_model(model, args.model_dir, {"train_file": args.train, "train_file_sha256": sha256_of(args.train),
                                           "n_sentences": counts.n_sentences, "n_tokens": counts.n_tokens})
        write_exports(model, counts, args.params_dir)
        Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
        write_heatmap(model, Path(args.fig_dir) / "transition_heatmap.png")
        print(f"\nSaved the model to {args.model_dir}/ and the exports to {args.params_dir}/")


if __name__ == "__main__":
    main()