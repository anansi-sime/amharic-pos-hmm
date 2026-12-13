"""Task 2c: choose alpha and k on the validation set, then train and save the final model.

The grid and the selection rule were fixed before any result was seen (decision M6):
    alpha in {1, 0.1, 0.01, 0.001}  x  k in {1, 2}
    the combination with the highest validation token accuracy wins;
    ties go to the smaller k, then to the larger alpha.

Only the training and validation files are read. The test file is never opened.

Run from the project root:
    python src/tune.py                 (evaluate the 8 combinations and write the table)
    python src/tune.py --save-final    (also train the final model and save it with its exports)
"""
import argparse
import csv
from pathlib import Path

from estimate_hmm import (check_counts, check_model, count_parameters, smooth, train_model, save_model,
                          write_exports, write_heatmap)
from preprocess import sha256_of
from split_data import load_records
from viterbi import Tagger, accuracy_on

GRID_ALPHAS = (1.0, 0.1, 0.01, 0.001)
GRID_KS = (1, 2)


def evaluate_grid(train, validation, alphas=GRID_ALPHAS, ks=GRID_KS):
    """Train a model for every (k, alpha) and measure its token accuracy on the validation set."""
    rows = []
    for k in ks:
        counts = count_parameters(train, k)  # the counts depend on k only, so they are made once
        check_counts(counts)
        for alpha in alphas:
            model = smooth(counts, alpha, k)
            check_model(model)
            scores, total = accuracy_on(Tagger(model), validation)
            rows.append({"k": k, "alpha": alpha, "vocabulary_size": len(model.vocabulary),
                         "validation_tokens": total["all"],
                         "correct": round(scores["all"] / 100 * total["all"]),
                         "accuracy_percent": scores["all"],
                         "known_accuracy_percent": scores["known"],
                         "unknown_accuracy_percent": scores["unknown"]})
    return rows


def select_best(rows):
    """Highest number of correct tokens; ties go to the smaller k, then to the larger alpha."""
    return min(rows, key=lambda r: (-r["correct"], r["k"], -r["alpha"]))


def write_table(rows, best, path):
    header = ["k", "alpha", "vocabulary_size", "validation_tokens", "correct", "accuracy_percent",
              "known_accuracy_percent", "unknown_accuracy_percent", "selected"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for r in rows:
            writer.writerow([r["k"], r["alpha"], r["vocabulary_size"], r["validation_tokens"], r["correct"],
                             f"{r['accuracy_percent']:.2f}", f"{r['known_accuracy_percent']:.2f}",
                             f"{r['unknown_accuracy_percent']:.2f}", "yes" if r is best else "no"])


def write_figure(rows, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k in sorted({r["k"] for r in rows}):
        part = sorted((r for r in rows if r["k"] == k), key=lambda r: r["alpha"])
        ax.plot([r["alpha"] for r in part], [r["accuracy_percent"] for r in part], marker="o", label=f"k = {k}")
    ax.scatter([best["alpha"]], [best["accuracy_percent"]], s=200, facecolors="none", edgecolors="red",
               label="selected")
    ax.set_xscale("log")
    ax.set_xlabel("alpha (log scale)")
    ax.set_ylabel("validation token accuracy (%)")
    ax.set_title("Choosing alpha and k on the validation set")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Choose alpha and k on the validation set.")
    parser.add_argument("--train", default="data/processed/train.json")
    parser.add_argument("--validation", default="data/processed/validation.json")
    parser.add_argument("--params-dir", default="results/parameters")
    parser.add_argument("--fig-dir", default="results/figures")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--save-final", action="store_true", help="train the final model and save it")
    args = parser.parse_args()

    train, validation = load_records(args.train), load_records(args.validation)
    rows = evaluate_grid(train, validation)
    best = select_best(rows)

    print(f"{'k':<4}{'alpha':>8}{'|V|':>9}{'accuracy':>11}{'known':>9}{'unknown':>10}")
    for r in rows:
        mark = "   <-- selected" if r is best else ""
        print(f"{r['k']:<4}{r['alpha']:>8}{r['vocabulary_size']:>9,}{r['accuracy_percent']:>10.2f}%"
              f"{r['known_accuracy_percent']:>8.2f}%{r['unknown_accuracy_percent']:>9.2f}%{mark}")
    print(f"\nSelected: k = {best['k']}, alpha = {best['alpha']} "
          f"(validation accuracy {best['accuracy_percent']:.2f}% on {best['validation_tokens']:,} tokens)")

    params_dir, fig_dir = Path(args.params_dir), Path(args.fig_dir)
    params_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    write_table(rows, best, params_dir / "smoothing_experiments.csv")
    write_figure(rows, best, fig_dir / "smoothing_validation.png")

    if args.save_final:
        model, counts = train_model(train, best["k"], best["alpha"])
        config = {"train_file": args.train, "train_file_sha256": sha256_of(args.train),
                  "n_sentences": counts.n_sentences, "n_tokens": counts.n_tokens,
                  "selected_on": "validation token accuracy",
                  "validation_accuracy_percent": round(best["accuracy_percent"], 4),
                  "validation_known_accuracy_percent": round(best["known_accuracy_percent"], 4),
                  "validation_unknown_accuracy_percent": round(best["unknown_accuracy_percent"], 4)}
        save_model(model, args.model_dir, config)
        write_exports(model, counts, params_dir)
        write_heatmap(model, fig_dir / "transition_heatmap.png")
        print(f"\nSaved the final model to {args.model_dir}/ and the tables to {params_dir}/")


if __name__ == "__main__":
    main()