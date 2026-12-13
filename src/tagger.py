"""Task 4: the integrated POS tagger (command line).

The tool loads the saved model from disk (it never retrains), tokenises the text with the rules of
Task 1 (tokenizer.py), cuts it into sentences at "።", runs Viterbi on every sentence and prints each
word beside its predicted tag. Words that are not in the vocabulary (mapped to <UNK>) are marked.

Usage (from the project root):
    python src/tagger.py "ተማሪዎች በትምህርት ቤት ውስጥ መጽሐፍ ያነባሉ።"      one sentence given as an argument
    python src/tagger.py --file data/demo/demo_sentences.txt            every line of a UTF-8 text file
    python src/tagger.py --file in.txt --csv out.csv                    ... and save the result as CSV
    python src/tagger.py                                                interactive: type a sentence, press Enter
"""
import argparse
import csv
import sys
from pathlib import Path

from estimate_hmm import load_model
from tokenizer import tokenize_sentences
from viterbi import Tagger

DEFAULT_MODEL_DIR = "models"
UNK_MARK = "<UNK>"


def load_tagger(model_dir=DEFAULT_MODEL_DIR):
    """Load the saved model from disk and build the tagger. No training happens here."""
    return Tagger(load_model(model_dir))


def tag_text(tagger, text):
    """Tokenise the text, cut it into sentences and tag each one. Returns a list of results."""
    return [tagger.decode(tokens) for tokens in tokenize_sentences(text)]


def format_result(result, number):
    """A small table: each word beside its tag, with unknown words marked."""
    lines = [f"Sentence {number}: {len(result.words)} tokens, log P(W, T) = {result.score:.2f}",
             f"{'Word':<24}{'Tag':<9}Status"]
    for word, tag, unknown in zip(result.words, result.tags, result.unknown):
        lines.append(f"{word:<24}{tag:<9}{UNK_MARK + ' (not in the vocabulary)' if unknown else ''}")
    return "\n".join(lines)


def read_lines(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_csv(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sentence_id", "position", "word", "tag", "status"])
        writer.writerows(rows)


def tag_many(tagger, texts):
    """Tag several texts. Returns (printed blocks, csv rows); sentence ids run through all texts."""
    blocks, rows, number = [], [], 0
    for text in texts:
        for result in tag_text(tagger, text):
            number += 1
            blocks.append(format_result(result, number))
            for position, (word, tag, unknown) in enumerate(zip(result.words, result.tags, result.unknown), 1):
                rows.append([number, position, word, tag, UNK_MARK if unknown else "known"])
    return blocks, rows


def interactive(tagger):
    print("Type an Amharic sentence and press Enter (an empty line or Ctrl-D ends the program).")
    number = 0
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        if not line.strip():
            break
        results = tag_text(tagger, line)
        if not results:
            print("No words found.")
        for result in results:
            number += 1
            print(format_result(result, number))
            print()


def main():
    parser = argparse.ArgumentParser(description="Tag Amharic text with the trained HMM.")
    parser.add_argument("sentence", nargs="?", help="the text to tag (a sentence or a short paragraph)")
    parser.add_argument("--file", help="a UTF-8 text file; every non-empty line is tagged")
    parser.add_argument("--csv", help="also save the result to this CSV file")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    try:
        tagger = load_tagger(args.model_dir)
    except FileNotFoundError:
        sys.exit(f"No saved model in {args.model_dir}/. Create it first with: python src/tune.py --save-final")

    if not args.sentence and not args.file:
        interactive(tagger)
        return
    texts = ([args.sentence] if args.sentence else []) + (read_lines(args.file) if args.file else [])
    blocks, rows = tag_many(tagger, texts)
    if not blocks:
        print("No words found.")
    print("\n\n".join(blocks))
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nSaved {len(rows)} tagged tokens to {args.csv}")


if __name__ == "__main__":
    main()