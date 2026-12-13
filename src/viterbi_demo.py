"""Task 3b: the worked Viterbi example, the underflow demonstration and tagged example sentences.

Loads the saved model (no retraining) and writes three files:
    docs/viterbi_worked_example.md              the hand-traceable example (one real 4-token sentence)
    results/evaluation/underflow_demo.txt       why the decoder works with logarithms
    results/evaluation/viterbi_demo_sentences.txt  three tagged sentences, one with unknown words

Only the training and validation files are read. The test file is never opened.

Run from the project root:   python src/viterbi_demo.py
"""
import argparse
import math
from pathlib import Path

import numpy as np

from estimate_hmm import load_model
from split_data import load_records
from viterbi import Tagger

EXAMPLE_SENTENCE_ID = 1136          # the only 4-token sentence in train and validation
DEMO_SENTENCE_IDS = (2039, 3909, 57)  # validation sentences: short, with a number, many unknown words
TOP_TAGS = 3                        # tags shown per position besides the ones that are needed


def fmt(x):
    return f"{x:.3f}"


def prob(x):
    return f"{x:.4g}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------
# Which tags to show in the hand-traceable tables
# ----------------------------------------------------------------------------------------
def choose_shown_tags(V, backpointers, top=TOP_TAGS):
    """Per position: the `top` best tags, plus every tag that a shown tag points back to.

    With this choice the best predecessor of every shown tag is itself shown, so each number in the
    tables is exactly the value that the decoder computes with all tags.
    """
    n = V.shape[0]
    shown = [set(int(t) for t in np.argsort(-V[i], kind="stable")[:top]) for i in range(n)]
    for i in range(n - 1, 0, -1):
        shown[i - 1] |= {int(backpointers[i, t]) for t in shown[i]}
    return [sorted(s) for s in shown]


# ----------------------------------------------------------------------------------------
# The worked example
# ----------------------------------------------------------------------------------------
def build_worked_example(tagger, record, model_info):
    result = tagger.decode(record["words"])
    words, n = record["words"], len(record["words"])
    names = tagger.tags
    V, bp, cols = result.V, result.backpointers, result.columns
    logA, logB, logpi = tagger.log_A, tagger.log_B, tagger.log_pi
    shown = choose_shown_tags(V, bp)
    path = [names.index(t) for t in result.tags]
    out = []
    w = out.append

    w("# Viterbi Worked Example\n")
    w("This document traces the Viterbi algorithm on one real sentence of the WIC corpus. It is produced by "
      "`src/viterbi_demo.py` from the saved model in `models/` and contains no hand-typed numbers.\n")

    w("## 1. Sentence and model\n")
    w(f"- Sentence {record['sentence_id']}, {record['part']} of article `{record['article_id']}` "
      f"(training subset): {' '.join(words)}")
    w(f"- Gold tags (for reference): {' '.join(record['tags'])}")
    unknown = [wd for wd, flag in zip(words, result.unknown) if flag]
    if unknown:
        w(f"- Word(s) not in the vocabulary, mapped to `<UNK>`: {', '.join(unknown)}")
    else:
        w("- All words are in the vocabulary.")
    w(f"- Model: {len(names)} tags, k = {model_info['k']}, alpha = {model_info['alpha']}.")
    w("- All logarithms are natural logarithms. Numbers are rounded to 3 decimals (probabilities to 4 "
      "significant digits); the program computes with full precision, so a recomputation from the rounded "
      "values can differ by 0.001.\n")

    w("## 2. Tags shown\n")
    w(f"The model has {len(names)} tags. At every position the tables show the {TOP_TAGS} tags with the highest "
      "score V and, in addition, every tag to which a shown tag points back. Consequently the best predecessor "
      "of every shown tag is itself shown, and every number below is exactly the value computed with all "
      f"{len(names)} tags.\n")
    w(md_table(["Position", "Word", "Shown tags"],
               [[i + 1, words[i] if not result.unknown[i] else f"{words[i]} (UNK)",
                 ", ".join(names[t] for t in shown[i])] for i in range(n)]))
    w("")

    w("## 3. Initialisation\n")
    w("V_1(t) = log pi(t) + log B(t, w_1)\n")
    col0 = "`<UNK>`" if result.unknown[0] else words[0]
    w(f"Word w_1 = {col0}.\n")
    w(md_table(["Tag t", "pi(t)", "log pi(t)", "B(t, w_1)", "log B(t, w_1)", "V_1(t)"],
               [[names[t], prob(tagger.model.pi[t]), fmt(logpi[t]), prob(tagger.model.B[t, cols[0]]),
                 fmt(logB[t, cols[0]]), fmt(V[0, t])] for t in shown[0]]))
    w("")

    w("## 4. Recursion\n")
    w("V_i(t) = max over t' of [ V_(i-1)(t') + log A(t' -> t) ] + log B(t, w_i). The table of each step lists "
      "the candidates V_(i-1)(t') + log A(t' -> t) (rows t', columns t); the largest candidate of every column "
      "is in bold and its row is the backpointer.\n")
    for i in range(1, n):
        rows_prev, cols_now = shown[i - 1], shown[i]
        word_i = "`<UNK>`" if result.unknown[i] else words[i]
        w(f"### Step {i + 1}: word w_{i + 1} = {word_i}\n")
        candidates = {(p, t): V[i - 1, p] + logA[p, t] for p in rows_prev for t in cols_now}
        best_prev = {}
        for t in cols_now:
            best_prev[t] = max(rows_prev, key=lambda p: (candidates[(p, t)], -p))  # first maximum wins ties
            assert best_prev[t] == bp[i, t], "the shown rows must contain the true best predecessor"
            assert abs(candidates[(best_prev[t], t)] + logB[t, cols[i]] - V[i, t]) < 1e-9
        table = []
        for p in rows_prev:
            row = [f"{names[p]} (V = {fmt(V[i - 1, p])})"]
            for t in cols_now:
                cell = fmt(candidates[(p, t)])
                row.append(f"**{cell}**" if best_prev[t] == p else cell)
            table.append(row)
        table.append(["max"] + [fmt(candidates[(best_prev[t], t)]) for t in cols_now])
        table.append(["backpointer"] + [names[best_prev[t]] for t in cols_now])
        table.append([f"log B(t, w_{i + 1})"] + [fmt(logB[t, cols[i]]) for t in cols_now])
        table.append([f"**V_{i + 1}(t)**"] + [f"**{fmt(V[i, t])}**" for t in cols_now])
        w(md_table(["t' \\ t"] + [names[t] for t in cols_now], table))
        w("")
        w("Values of A used (probability, then log):\n")
        w(md_table(["t' \\ t"] + [names[t] for t in cols_now],
                   [[names[p]] + [f"{prob(tagger.model.A[p, t])} ({fmt(logA[p, t])})" for t in cols_now]
                    for p in rows_prev]))
        w("")
        w(f"Values of B used: " + ", ".join(
            f"B({names[t]}, {word_i}) = {prob(tagger.model.B[t, cols[i]])} (log {fmt(logB[t, cols[i]])})"
            for t in cols_now) + ".\n")

    w("## 5. Backpointer matrix\n")
    union = sorted(set().union(*[set(s) for s in shown[1:]])) if n > 1 else []
    if union:
        rows = []
        for i in range(1, n):
            rows.append([f"{i + 1} ({words[i]})"] + [names[bp[i, t]] if t in shown[i] else "-" for t in union])
        w(md_table(["Position (word)"] + [names[t] for t in union], rows))
    w("")

    w("## 6. Termination and backtracking\n")
    last = n - 1
    w(f"Termination: t*_{n} = argmax over t of V_{n}(t) = **{names[path[last]]}**, with V_{n} = {fmt(V[last, path[last]])}.\n")
    steps = [f"t*_{n} = {names[path[last]]}"]
    for i in range(last, 0, -1):
        steps.append(f"t*_{i} = bp_{i + 1}({names[path[i]]}) = {names[path[i - 1]]}")
    w("Backtracking: " + "; ".join(steps) + ".\n")
    w("Output tag sequence:\n")
    w(md_table(["Position", "Word", "Predicted tag", "Gold tag"],
               [[i + 1, words[i], f"**{result.tags[i]}**", record["tags"][i]] for i in range(n)]))
    w("")
    differs = sum(1 for predicted, gold in zip(result.tags, record["tags"]) if predicted != gold)
    if differs:
        w(f"{differs} of the {n} predicted tags differ from the gold tags. The trace shows how the algorithm "
          "reaches its answer; it does not depend on whether the answer is correct.\n")
    w(f"Joint log probability of the sequence: log P(W, T) = {fmt(result.score)}, that is P(W, T) = "
      f"{math.exp(result.score):.3e}.\n")

    w("## 7. Check against the program\n")
    full = tagger.tag(words)
    assert full == result.tags
    w(f"Decoding the sentence with all {len(names)} tags (`Tagger.tag` in `src/viterbi.py`) gives "
      f"{' '.join(full)}, identical to the sequence traced above. The program's score "
      f"({result.score:.6f}) equals V_{n}({names[path[last]]}).\n")

    w("## 8. Recomputing cells by hand\n")
    w("Two cells of the tables, recomputed with a calculator from the rounded values above "
      "(the results can differ from the tables by 0.001):\n")
    for i in sorted({1, last}) if n > 1 else []:
        t, p = path[i], path[i - 1]
        parts = (V[i - 1, p], logA[p, t], logB[t, cols[i]])
        w(f"- V_{i + 1}({names[t]}) = V_{i}({names[p]}) + log A({names[p]} -> {names[t]}) + log B({names[t]}, "
          f"{'<UNK>' if result.unknown[i] else words[i]}) = {fmt(parts[0])} + ({fmt(parts[1])}) + ({fmt(parts[2])}) "
          f"= {fmt(sum(parts))}")
    w("")

    w("## 9. Cost\n")
    w(f"This sentence has n = {n} words and the model has |T| = {len(names)} tags. Each of the n - 1 recursion steps "
      f"compares |T| x |T| = {len(names) ** 2} pairs, so the time is O(n * |T|^2) "
      f"(about {(n - 1) * len(names) ** 2:,} comparisons here). The matrices V and the backpointers store "
      f"n x |T| values, so the memory is O(n * |T|).")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------------------
# Underflow demonstration
# ----------------------------------------------------------------------------------------
def raw_product(path, columns, model):
    """P(W, T) computed by multiplying the probabilities themselves (no logarithms)."""
    product = float(model.pi[path[0]] * model.B[path[0], columns[0]])
    for i in range(1, len(path)):
        product *= float(model.A[path[i - 1], path[i]]) * float(model.B[path[i], columns[i]])
    return product


def naive_viterbi(columns, model):
    """Viterbi on raw probabilities (what the log-space version avoids). Returns the tag indices."""
    n, n_tags = len(columns), len(model.tags)
    V = np.zeros((n, n_tags))
    bp = np.zeros((n, n_tags), dtype=int)
    V[0] = model.pi * model.B[:, columns[0]]
    for i in range(1, n):
        candidates = V[i - 1][:, None] * model.A
        bp[i] = candidates.argmax(axis=0)
        V[i] = candidates.max(axis=0) * model.B[:, columns[i]]
    path = [int(V[-1].argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(bp[i, path[-1]]))
    path.reverse()
    first_zero = next((i + 1 for i in range(n) if not V[i].any()), None)
    return path, first_zero


def build_underflow_demo(tagger, validation, min_tokens=200):
    model = tagger.model
    words, gold = [], []
    used = 0
    for record in validation:
        words += record["words"]
        gold += record["tags"]
        used += 1
        if len(words) >= min_tokens:
            break
    info = np.finfo(np.float64)
    out = []
    w = out.append
    w("UNDERFLOW DEMONSTRATION")
    w("=" * 70)
    w(f"Smallest positive normal float64: {info.tiny:.3e}; smallest subnormal: 5e-324. Below this, a product is 0.0.")
    w(f"Test sequence: the first {used} validation sentences written one after the other "
      f"({len(words)} tokens).")
    w("")
    w(f"{'tokens':>7}  {'log P(W,T)':>12}  {'about 10^':>10}  {'raw product of the probabilities':>34}")
    lengths = [10, 25, 50, 100, 140, 150, 160, 175, len(words)]
    for length in sorted({l for l in lengths if l <= len(words)}):
        result = tagger.decode(words[:length])
        path = [tagger.tags.index(t) for t in result.tags]
        product = raw_product(path, result.columns, model)
        w(f"{length:>7}  {result.score:>12.2f}  {result.score / math.log(10):>10.1f}  {product:>34.6e}")
    full = tagger.decode(words)
    path = [tagger.tags.index(t) for t in full.tags]
    product = raw_product(path, full.columns, model)
    w("")
    w(f"Whole sequence ({len(words)} tokens):")
    w(f"  raw product of the probabilities : {product!r}")
    w(f"  log score (sum of logarithms)    : {full.score:.4f}")
    w(f"  average log probability per token: {full.score / len(words):.3f}")
    w("")
    naive_path, first_zero = naive_viterbi(full.columns, model)
    log_correct = sum(a == b for a, b in zip(full.tags, gold))
    naive_correct = sum(tagger.tags[t] == g for t, g in zip(naive_path, gold))
    w("Viterbi on raw probabilities (no logarithms) for the same sequence:")
    w(f"  all scores become 0.0 from position {first_zero}")
    w(f"  tags equal to the gold tags: {naive_correct} of {len(words)} ({naive_correct / len(words) * 100:.1f}%)")
    w(f"Viterbi in log space for the same sequence:")
    w(f"  tags equal to the gold tags: {log_correct} of {len(words)} ({log_correct / len(words) * 100:.1f}%)")
    w("")
    w("Conclusion: the sum of logarithms stays in a safe range, while the product of probabilities reaches 0.0 and")
    w("makes every candidate path look equally bad.")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------------------
# Tagged example sentences
# ----------------------------------------------------------------------------------------
def build_demo_sentences(tagger, validation):
    by_id = {r["sentence_id"]: r for r in validation}
    out = ["TAGGED EXAMPLE SENTENCES (validation subset; gold tags shown for comparison)", "=" * 70]
    for sentence_id in DEMO_SENTENCE_IDS:
        record = by_id[sentence_id]
        result = tagger.decode(record["words"])
        correct = sum(p == g for p, g in zip(result.tags, record["tags"]))
        n_unknown = sum(result.unknown)
        out.append("")
        out.append(f"Sentence {sentence_id} ({record['part']} of {record['article_id']}), {len(result.words)} words, "
                   f"{n_unknown} unknown, log P(W, T) = {result.score:.2f}")
        out.append(f"{'word':<22}{'predicted':<11}{'gold':<11}{'status'}")
        for word, predicted, gold, unknown in zip(result.words, result.tags, record["tags"], result.unknown):
            status = ("UNK, " if unknown else "") + ("correct" if predicted == gold else "differs")
            out.append(f"{word:<22}{predicted:<11}{gold:<11}{status}")
        out.append(f"{correct} of {len(result.words)} tags equal the gold tags")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Worked Viterbi example, underflow demo, tagged sentences.")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--train", default="data/processed/train.json")
    parser.add_argument("--validation", default="data/processed/validation.json")
    parser.add_argument("--doc", default="docs/viterbi_worked_example.md")
    parser.add_argument("--out-dir", default="results/evaluation")
    args = parser.parse_args()

    model = load_model(args.model_dir)
    tagger = Tagger(model)
    train, validation = load_records(args.train), load_records(args.validation)
    example = next(r for r in train if r["sentence_id"] == EXAMPLE_SENTENCE_ID)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.doc).parent.mkdir(parents=True, exist_ok=True)
    Path(args.doc).write_text(build_worked_example(tagger, example, {"k": model.k, "alpha": model.alpha}),
                              encoding="utf-8")
    underflow = build_underflow_demo(tagger, validation)
    (out_dir / "underflow_demo.txt").write_text(underflow, encoding="utf-8")
    sentences = build_demo_sentences(tagger, validation)
    (out_dir / "viterbi_demo_sentences.txt").write_text(sentences, encoding="utf-8")

    print(f"Wrote {args.doc}")
    print(f"Wrote {out_dir / 'underflow_demo.txt'} and {out_dir / 'viterbi_demo_sentences.txt'}\n")
    print(underflow)
    print(sentences)


if __name__ == "__main__":
    main()