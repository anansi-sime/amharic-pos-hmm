"""Task 5: evaluation of the HMM tagger and of the most-frequent-tag baseline.

Metrics (scikit-learn is used for the metrics only, never for tagging):
    token accuracy overall, on words known to the model, on words mapped to <UNK>, on words never seen
    precision, recall and F1 per tag; macro F1 and weighted F1
    a row-normalised confusion matrix and the five most frequent confusions
    a comparison with the most-frequent-tag baseline

Conventions (decided before any test result was seen):
    - Macro F1 and weighted F1 are computed over the tags that occur in the GOLD labels of the evaluated
      subset. A tag with no gold token has no recall and is not part of the average. The same set of tags is
      used for the HMM and for the baseline.
    - Precision of a tag that is never predicted is set to 0 (zero_division = 0).
    - "Unknown word" means a word the model maps to <UNK> (the tagger marks exactly these words).

Run from the project root:
    python src/evaluate.py          development check on the VALIDATION subset (prints only)
    python src/evaluate.py --test   FINAL evaluation on the TEST subset; writes results/evaluation/*
The test subset is evaluated once, after every setting is fixed.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from estimate_hmm import Model, load_model
from split_data import load_records
from viterbi import Tagger


HMM_NAME = "HMM + Viterbi"
BASELINE_NAME = "Most-frequent-tag baseline"
ABLATION_NAME = "Ablation: HMM without transitions"


# ----------------------------------------------------------------------------------------
# The baseline
# ----------------------------------------------------------------------------------------
class MostFrequentTagBaseline:
    """Each word seen in training gets its most frequent training tag; any other word gets the most
    frequent tag overall. Ties are broken alphabetically."""

    def __init__(self, train_records):
        self.tags_of_word = defaultdict(Counter)
        self.tag_counts = Counter()
        for record in train_records:
            for word, tag in zip(record["words"], record["tags"]):
                self.tags_of_word[word][tag] += 1
                self.tag_counts[tag] += 1
        self.default_tag = self._best(self.tag_counts)

    @staticmethod
    def _best(counter):
        return min(counter.items(), key=lambda item: (-item[1], item[0]))[0]

    def knows(self, word):
        return word in self.tags_of_word

    def train_count(self, word):
        """How many times the word occurs in the training data (0 if never)."""
        return sum(self.tags_of_word[word].values()) if word in self.tags_of_word else 0

    def predict(self, words):
        return [self._best(self.tags_of_word[w]) if w in self.tags_of_word else self.default_tag for w in words]


def context_free_model(model, baseline):
    """The same model with every transition row replaced by the (smoothed) tag prior.

    Decoding with it uses the emissions B and the tag frequencies only, no information about the
    neighbouring tags. Comparing it with the full HMM shows what the transition model adds.
    """
    n_tags = len(model.tags)
    counts = np.array([baseline.tag_counts[t] for t in model.tags], dtype=float)
    prior = (counts + model.alpha) / (counts.sum() + model.alpha * n_tags)
    return Model(model.tags, model.vocabulary, model.alpha, model.k, prior, np.tile(prior, (n_tags, 1)), model.B)


# ----------------------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------------------
@dataclass
class Predictions:
    gold: np.ndarray
    hmm: np.ndarray
    baseline: np.ndarray
    no_context: np.ndarray   # the HMM with its transitions replaced by the tag prior (ablation)
    unknown: np.ndarray      # True where the HMM maps the word to <UNK>
    never_seen: np.ndarray   # True where the word does not occur in the training data at all
    seen_once: np.ndarray    # True where the word occurs exactly once in the training data


def predict_all(records, tagger, baseline, ablation_tagger):
    gold, hmm, base, ablation, unknown, never, once = [], [], [], [], [], [], []
    for record in records:
        result = tagger.decode(record["words"])
        gold += record["tags"]
        hmm += result.tags
        ablation += ablation_tagger.tag(record["words"])
        base += baseline.predict(record["words"])
        unknown += result.unknown
        never += [not baseline.knows(w) for w in record["words"]]
        once += [baseline.train_count(w) == 1 for w in record["words"]]
    return Predictions(np.array(gold), np.array(hmm), np.array(base), np.array(ablation),
                       np.array(unknown), np.array(never), np.array(once))


# ----------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------
def accuracy_of(gold, pred, mask=None):
    """Token accuracy, optionally restricted to the tokens where `mask` is True (None if no token)."""
    if mask is not None:
        gold, pred = gold[mask], pred[mask]
    return float(accuracy_score(gold, pred)) if len(gold) else None


def present_tags(gold, tagset):
    """The tags that occur in the gold labels: the tags that macro F1 is averaged over."""
    seen = set(gold)
    return [t for t in tagset if t in seen]


def tag_table(gold, predictions, tagset):
    """Support, precision, recall and F1 of every tag, for each system in `predictions` (a dict)."""
    table = pd.DataFrame({"tag": tagset, "support": [int((gold == t).sum()) for t in tagset]})
    for system, pred in predictions.items():
        p, r, f, _ = precision_recall_fscore_support(gold, pred, labels=tagset, zero_division=0)
        table[f"{system}_precision"], table[f"{system}_recall"], table[f"{system}_f1"] = p, r, f
    return table


def summary_scores(gold, pred, labels):
    """Macro F1 (every tag in `labels` counts equally) and weighted F1 (weighted by tag frequency)."""
    return {"macro_f1": float(f1_score(gold, pred, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(gold, pred, labels=labels, average="weighted", zero_division=0))}


def overall_table(pred_set, labels):
    rows = []
    for system, pred in ((HMM_NAME, pred_set.hmm), (BASELINE_NAME, pred_set.baseline),
                         (ABLATION_NAME, pred_set.no_context)):
        row = {"system": system, "tokens": len(pred_set.gold),
               "accuracy": accuracy_of(pred_set.gold, pred),
               "accuracy_known_words": accuracy_of(pred_set.gold, pred, ~pred_set.unknown),
               "accuracy_unknown_words": accuracy_of(pred_set.gold, pred, pred_set.unknown),
               "accuracy_never_seen_words": accuracy_of(pred_set.gold, pred, pred_set.never_seen),
               "accuracy_seen_once_words": accuracy_of(pred_set.gold, pred, pred_set.seen_once)}
        row.update(summary_scores(pred_set.gold, pred, labels))
        row["tags_in_averages"] = len(labels)
        rows.append(row)
    return pd.DataFrame(rows)


def confusion_tables(gold, pred, tagset):
    """Counts and row-normalised matrices (rows: gold tag, columns: predicted tag)."""
    counts = confusion_matrix(gold, pred, labels=tagset)
    sums = counts.sum(axis=1, keepdims=True)
    normalised = np.divide(counts, sums, out=np.zeros(counts.shape), where=sums > 0)
    return (pd.DataFrame(counts, index=tagset, columns=tagset),
            pd.DataFrame(normalised, index=tagset, columns=tagset))


def top_confusions(counts, n=5):
    """The n most frequent off-diagonal cells: (gold tag, predicted tag, count, share of the gold tag)."""
    rows = []
    for gold_tag in counts.index:
        total = counts.loc[gold_tag].sum()
        for predicted_tag in counts.columns:
            if gold_tag != predicted_tag and counts.loc[gold_tag, predicted_tag] > 0:
                value = int(counts.loc[gold_tag, predicted_tag])
                rows.append((gold_tag, predicted_tag, value, value / total))
    rows.sort(key=lambda r: (-r[2], r[0], r[1]))
    return pd.DataFrame(rows[:n], columns=["gold_tag", "predicted_tag", "count", "share_of_gold_tag"])


def comparison_table(overall):
    """The required table (HMM and baseline) plus the ablation and the two differences."""
    table = overall[["system", "accuracy", "macro_f1", "weighted_f1"]].copy()
    by_name = overall.set_index("system")
    for label, first, second in (("Difference (HMM minus baseline)", HMM_NAME, BASELINE_NAME),
                                 ("Difference (HMM minus ablation) = what the transitions add", HMM_NAME,
                                  ABLATION_NAME)):
        table.loc[len(table)] = [label] + [by_name.loc[first, c] - by_name.loc[second, c]
                                           for c in ("accuracy", "macro_f1", "weighted_f1")]
    return table


# ----------------------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------------------
def write_heatmap(normalised, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(normalised, cmap="Blues", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "share of the gold tag"})
    ax.set_xlabel("predicted tag")
    ax.set_ylabel("gold tag")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(results, out_dir, fig_dir, subset_name):
    out_dir, fig_dir = Path(out_dir), Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    results["overall"].to_csv(out_dir / "overall_metrics.csv", index=False, float_format="%.4f")
    results["comparison"].to_csv(out_dir / "baseline_comparison.csv", index=False, float_format="%.4f")
    results["per_tag"].to_csv(out_dir / "per_tag_metrics.csv", index=False, float_format="%.4f")
    results["confusion_counts"].to_csv(out_dir / "confusion_matrix_counts.csv")
    results["confusion_normalised"].to_csv(out_dir / "confusion_matrix.csv", float_format="%.4f")
    results["top_confusions"].to_csv(out_dir / "top_confusions.csv", index=False, float_format="%.4f")
    write_heatmap(results["confusion_normalised"], fig_dir / "confusion_matrix.png",
                  f"Row-normalised confusion matrix (HMM, WIC {subset_name} subset)")


# ----------------------------------------------------------------------------------------
# Running the evaluation
# ----------------------------------------------------------------------------------------
def evaluate(records, tagger, baseline):
    tagset = list(tagger.tags)
    pred_set = predict_all(records, tagger, baseline, Tagger(context_free_model(tagger.model, baseline)))
    labels = present_tags(pred_set.gold, tagset)
    counts, normalised = confusion_tables(pred_set.gold, pred_set.hmm, tagset)
    return {"overall": overall_table(pred_set, labels),
            "comparison": None,
            "per_tag": tag_table(pred_set.gold, {"hmm": pred_set.hmm, "baseline": pred_set.baseline}, tagset),
            "confusion_counts": counts, "confusion_normalised": normalised,
            "top_confusions": top_confusions(counts), "labels": labels, "predictions": pred_set}


def load_subset(test, validation_path="data/processed/validation.json", test_path="data/processed/test.json"):
    """The test file is opened only when `test` is True."""
    return load_records(test_path if test else validation_path)


def print_report(results, name):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    overall = results["overall"]
    print(f"{name}: {overall.loc[0, 'tokens']:,} tokens; macro and weighted F1 are averaged over "
          f"{overall.loc[0, 'tags_in_averages']} tags (those with gold tokens)\n")
    show = overall.set_index("system").T
    print(show.to_string(float_format=lambda x: f"{x:.4f}"))
    pred_set = results["predictions"]
    print(f"\nTokens by word status: mapped to <UNK> {int(pred_set.unknown.sum()):,}; never seen in training "
          f"{int(pred_set.never_seen.sum()):,}; seen once in training {int(pred_set.seen_once.sum()):,}")
    print("\nBaseline comparison:")
    print(results["comparison"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nPer tag (sorted by support):")
    table = results["per_tag"].sort_values(["support", "tag"], ascending=[False, True])
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nFive most frequent confusions of the HMM (gold -> predicted):")
    print(results["top_confusions"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    absent = [t for t in results["per_tag"]["tag"] if t not in results["labels"]]
    print("\nTags with no gold token in this subset (not in the averages):", ", ".join(absent) or "none")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the HMM tagger and the baseline.")
    parser.add_argument("--test", action="store_true", help="FINAL evaluation on the test subset (use once)")
    parser.add_argument("--train", default="data/processed/train.json")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--out-dir", default=None, help="where to write tables (default: only with --test)")
    parser.add_argument("--fig-dir", default="results/figures")
    args = parser.parse_args()

    tagger = Tagger(load_model(args.model_dir))
    baseline = MostFrequentTagBaseline(load_records(args.train))
    records = load_subset(args.test)
    name = "TEST SUBSET (final evaluation)" if args.test else "VALIDATION SUBSET (development check)"
    results = evaluate(records, tagger, baseline)
    results["comparison"] = comparison_table(results["overall"])
    print_report(results, name)

    out_dir = args.out_dir or ("results/evaluation" if args.test else None)
    if out_dir:
        write_outputs(results, out_dir, args.fig_dir, "test" if args.test else "validation")
        print(f"\nWrote the tables to {out_dir}/ and the confusion matrix figure to {args.fig_dir}/")


if __name__ == "__main__":
    main()