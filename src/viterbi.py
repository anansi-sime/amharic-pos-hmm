"""Task 3: Viterbi decoding in log space, written from scratch (NumPy is used only for arrays).

Given the words w_1 ... w_n of a sentence, Viterbi finds the tag sequence with the highest joint
probability P(W, T). The four stages are separate functions:

    1. initialisation   V_1(t) = log pi(t) + log B(t, w_1)
    2. recursion        V_i(t) = max over t' of [V_{i-1}(t') + log A(t' -> t)] + log B(t, w_i)
                        and the maximising t' is stored as the backpointer bp_i(t)
    3. termination      t*_n = argmax over t of V_n(t)
    4. backtracking     t*_{i-1} = bp_i(t*_i)

Complexity: O(n * |T|^2) time (n words, |T| tags, every step compares |T| x |T| pairs) and
O(n * |T|) memory (the matrices V and bp have n rows of |T| values).

Ties are broken deterministically: numpy's argmax returns the FIRST maximum, that is the tag that
comes first in the (alphabetical) tag order.

Run from the project root, for example:
    python src/viterbi.py --k 1 --alpha 0.1
"""
import argparse
from dataclasses import dataclass

import numpy as np

from estimate_hmm import Model, train_model
from split_data import load_records


# ----------------------------------------------------------------------------------------
# The four stages
# ----------------------------------------------------------------------------------------
def initialization(log_pi, log_B, columns):
    """Stage 1: V_1(t) = log pi(t) + log B(t, w_1) for every tag t."""
    return log_pi + log_B[:, columns[0]]


def recursion(first_scores, log_A, log_B, columns):
    """Stage 2: fill the score matrix V and the backpointer matrix, one word after the other.

    V[i, t] is the log probability of the best tag sequence for words 0..i that ends in tag t.
    backpointers[i, t] is the previous tag on that best sequence (row 0 is unused).
    """
    n, n_tags = len(columns), len(first_scores)
    V = np.zeros((n, n_tags))
    backpointers = np.zeros((n, n_tags), dtype=int)
    V[0] = first_scores
    for i in range(1, n):
        # candidates[p, t] = V[i-1, p] + log A(p -> t): the score of arriving in t from p
        candidates = V[i - 1][:, None] + log_A
        backpointers[i] = candidates.argmax(axis=0)                 # best previous tag for every t
        V[i] = candidates.max(axis=0) + log_B[:, columns[i]]
    return V, backpointers


def termination(V):
    """Stage 3: the best last tag and the score of the best sequence."""
    last_tag = int(V[-1].argmax())
    return last_tag, float(V[-1, last_tag])


def backtracking(backpointers, last_tag):
    """Stage 4: follow the backpointers from the last tag to the first."""
    path = [last_tag]
    for i in range(len(backpointers) - 1, 0, -1):
        path.append(int(backpointers[i, path[-1]]))
    path.reverse()
    return path


def viterbi(columns, log_pi, log_A, log_B):
    """Run the four stages. `columns` are the column numbers of B for the words of the sentence.

    Returns (tag indices, log score, V, backpointers). An empty sentence gives an empty result.
    """
    if len(columns) == 0:
        return [], 0.0, np.zeros((0, len(log_pi))), np.zeros((0, len(log_pi)), dtype=int)
    first = initialization(log_pi, log_B, columns)
    V, backpointers = recursion(first, log_A, log_B, columns)
    last_tag, score = termination(V)
    return backtracking(backpointers, last_tag), score, V, backpointers


def joint_log_probability(path, columns, log_pi, log_A, log_B):
    """log P(W, T) of a given tag sequence: the quantity that Viterbi maximises."""
    score = log_pi[path[0]] + log_B[path[0], columns[0]]
    for i in range(1, len(path)):
        score += log_A[path[i - 1], path[i]] + log_B[path[i], columns[i]]
    return float(score)


# ----------------------------------------------------------------------------------------
# A tagger built on a trained model
# ----------------------------------------------------------------------------------------
@dataclass
class Result:
    words: list
    tags: list
    unknown: list      # True for a word that was mapped to <UNK>
    score: float       # log P(W, T) of the best tag sequence
    V: np.ndarray
    backpointers: np.ndarray
    columns: list


class Tagger:
    """Holds the logarithms of pi, A and B (computed once) and tags sentences with Viterbi."""

    def __init__(self, model):
        self.model = model
        self.tags = model.tags
        self.column = {word: i for i, word in enumerate(model.vocabulary)}
        self.unk_column = len(model.vocabulary)
        self.log_pi = np.log(model.pi)
        self.log_A = np.log(model.A)
        self.log_B = np.log(model.B)

    def columns(self, words):
        """Column of B for every word; a word outside the vocabulary gets the <UNK> column."""
        return [self.column.get(word, self.unk_column) for word in words]

    def decode(self, words):
        columns = self.columns(words)
        path, score, V, backpointers = viterbi(columns, self.log_pi, self.log_A, self.log_B)
        return Result(list(words), [self.tags[t] for t in path], [c == self.unk_column for c in columns],
                      score, V, backpointers, columns)

    def tag(self, words):
        """The predicted tags of a list of words."""
        return self.decode(words).tags


# ----------------------------------------------------------------------------------------
# Command line: a quick check on validation sentences
# ----------------------------------------------------------------------------------------
def accuracy_on(tagger, records):
    """Token accuracy overall, on known words and on words mapped to <UNK>."""
    correct = {"all": 0, "known": 0, "unknown": 0}
    total = {"all": 0, "known": 0, "unknown": 0}
    for record in records:
        result = tagger.decode(record["words"])
        for predicted, gold, is_unknown in zip(result.tags, record["tags"], result.unknown):
            for key in ("all", "unknown" if is_unknown else "known"):
                total[key] += 1
                correct[key] += predicted == gold
    return {key: correct[key] / total[key] * 100 for key in total}, total


def main():
    parser = argparse.ArgumentParser(description="Tag validation sentences with Viterbi.")
    parser.add_argument("--train", default="data/processed/train.json")
    parser.add_argument("--validation", default="data/processed/validation.json")
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--sentences", type=int, default=2, help="how many validation sentences to show")
    args = parser.parse_args()

    model, _ = train_model(load_records(args.train), args.k, args.alpha)
    tagger = Tagger(model)
    validation = load_records(args.validation)

    for record in validation[:args.sentences]:
        result = tagger.decode(record["words"])
        print(f"\nSentence {record['sentence_id']} ({len(result.words)} words), log P(W, T) = {result.score:.2f}")
        print(f"{'word':<18}{'predicted':<10}{'gold':<10}")
        for word, predicted, gold, unknown in zip(result.words, result.tags, record["tags"], result.unknown):
            mark = "" if predicted == gold else "   <-- differs"
            print(f"{word:<18}{predicted:<10}{gold:<10}{'(UNK)' if unknown else ''}{mark}")

    scores, total = accuracy_on(tagger, validation)
    print(f"\nValidation token accuracy with k = {args.k}, alpha = {args.alpha}: {scores['all']:.2f}% "
          f"({total['all']:,} tokens)")
    print(f"  known words:   {scores['known']:.2f}% ({total['known']:,} tokens)")
    print(f"  unknown words: {scores['unknown']:.2f}% ({total['unknown']:,} tokens)")


if __name__ == "__main__":
    main()