"""Task 1b: preprocess the raw WIC corpus into sentence-level (word, tag) data.

This script implements the decisions in docs/preprocessing_decisions.md, step by step.
Raw files are only read, never changed.

Run from the project root:   python src/preprocess.py
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, namedtuple
from pathlib import Path

from inspect_data import (ATTACHABLE, DEFAULT_PATH, TAG_PATTERN, is_punct_only, parse_articles,
                          read_raw, split_lines)

# One word line of the corpus. `line` is its position in the raw file (used in the log).
Token = namedtuple("Token", ["line", "word", "tag"])


class DecisionLog:
    """Counts every change made to the corpus and remembers the first line numbers as examples."""

    def __init__(self):
        self.counts = Counter()
        self.examples = {}
        self.notes = {}

    def record(self, key, line=None, n=1):
        self.counts[key] += n
        if line is not None:
            found = self.examples.setdefault(key, [])
            if len(found) < 5 and line not in found:
                found.append(line)

    def declare(self, *keys):
        """Make sure these keys appear in the log even if their count stays 0."""
        for key in keys:
            self.counts[key] += 0

    def note(self, key, text):
        """Attach a short remark to a log entry (for example which article was dropped)."""
        self.notes.setdefault(key, []).append(text)


# ----------------------------------------------------------------------------------------
# D8: duplicate articles
# ----------------------------------------------------------------------------------------
def drop_duplicate_articles(articles, log):
    """D8: keep the first of two articles with identical bodies, drop the later one."""
    first_seen, kept = {}, []
    for article in articles:
        key = tuple(fields[0] for _, fields in article["body"])
        if key in first_seen:
            log.record("D8 drop duplicate article", article["line"])
            log.record("D8 tokens in dropped articles", n=len(article["title"]) + len(article["body"]))
            log.note("D8 drop duplicate article", f"{article['id']} has the same body as {first_seen[key]}")
            continue
        first_seen[key] = article["id"]
        kept.append(article)
    return kept


# ----------------------------------------------------------------------------------------
# D2-D5: token-level cleaning
# ----------------------------------------------------------------------------------------
def is_control_char(ch):
    return 0x80 <= ord(ch) <= 0x9F


def fix_control_characters(token, log):
    """D2: a lone U+0093 becomes a quotation mark; other control characters are deleted from the word."""
    if token.word == "\x93":
        log.record("D2 replace lone U+0093 with a quotation mark", token.line)
        return token._replace(word='"')
    if any(is_control_char(ch) for ch in token.word):
        log.record("D2 delete a control character inside a word", token.line)
        return token._replace(word="".join(ch for ch in token.word if not is_control_char(ch)))
    return token


def split_attached_marks(token, log, label="D5"):
    """D5: split punctuation marks glued to the start or end of a word into separate PUNC tokens.

    The word keeps its tag. Tokens tagged PUNC, tokens with spaces, empty tokens and
    punctuation-only tokens are returned unchanged.
    """
    word = token.word
    if token.tag == "PUNC" or " " in word or word == "" or is_punct_only(word):
        return [token]
    if word[0] not in ATTACHABLE and word[-1] not in ATTACHABLE:
        return [token]
    lead, trail = "", ""
    while word and word[0] in ATTACHABLE:
        lead += word[0]
        word = word[1:]
    while word and word[-1] in ATTACHABLE:
        trail = word[-1] + trail
        word = word[:-1]
    log.record(f"{label} split attached marks: tokens split", token.line)
    log.record(f"{label} split attached marks: PUNC tokens created", n=len(lead) + len(trail))
    if "።" in trail:
        log.record(f"{label} split attached marks: splits that expose a sentence-final stop")
    return ([Token(token.line, ch, "PUNC") for ch in lead]
            + [token._replace(word=word)]
            + [Token(token.line, ch, "PUNC") for ch in trail])


def clean_part(rows, log):
    """Apply D2, D3, D4 and D5 to the word lines of one title or one article body.

    `rows` is a list of (line_number, fields) as produced by parse_articles.
    Returns a list of Token.
    """
    tokens = []
    for line, fields in rows:
        if len(fields) not in (2, 3):
            raise ValueError(f"line {line}: unexpected number of columns ({len(fields)})")
        if len(fields) == 2:
            if is_punct_only(fields[0]):
                # e.g. "።" with its transliteration "::" in the tag column
                log.record("D4 retag a punctuation-only token as PUNC", line)
                tokens.append(Token(line, fields[0], "PUNC"))
            else:
                log.record("D3 drop a two-column numeric line", line)
            continue
        token = fix_control_characters(Token(line, fields[0], fields[1]), log)
        if is_punct_only(token.word) and token.tag != "PUNC":
            log.record("D4 retag a punctuation-only token as PUNC", line)
            token = token._replace(tag="PUNC")
        tokens.extend(split_attached_marks(token, log))
    return tokens


# ----------------------------------------------------------------------------------------
# Running the steps
# ----------------------------------------------------------------------------------------
def run_cleaning(articles, log):
    """D8, then D2-D5 on every title and body. Returns a list of dicts: article id, part, tokens."""
    articles = drop_duplicate_articles(articles, log)
    cleaned = []
    for article in articles:
        for part in ("title", "body"):
            cleaned.append({"article_id": article["id"], "part": part,
                            "tokens": clean_part(article[part], log)})
    return articles, cleaned

# ----------------------------------------------------------------------------------------
# D9, D6, D7: sentences, unusable tokens, multi-word tokens
# ----------------------------------------------------------------------------------------
def is_unusable(token):
    """D6: a token is unusable if its word is empty, or if it is tagged PUNC but contains text.

    Spaces are ignored when deciding whether a PUNC token contains text, so a token such as
    '" "' (two quotation marks) is not unusable.
    """
    if token.word == "":
        return True
    return token.tag == "PUNC" and not is_punct_only(token.word.replace(" ", ""))


def ends_sentence(token):
    """D9: a sentence ends at a standalone full stop. An unusable token that ends with a full
    stop (a headline or a last word fused with it) also ends its sentence."""
    return token.word == "።" or (is_unusable(token) and token.word.endswith("።"))


def segment(tokens):
    """D9: cut a list of tokens into sentences. The last piece may have no full stop."""
    sentences, current = [], []
    for token in tokens:
        current.append(token)
        if ends_sentence(token):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def split_multiword(token, log):
    """D7: split a multi-word token on whitespace and copy its tag to every piece.

    D4 and D5 are then applied to the pieces: a piece that is punctuation only receives PUNC,
    and a mark attached to a piece is split off as a PUNC token.
    """
    if " " not in token.word:
        return [token]
    pieces = [token._replace(word=word) for word in token.word.split()]
    log.record("D7 split multi-word tokens: tokens split", token.line)
    log.record("D7 split multi-word tokens: extra tokens created", n=len(pieces) - 1)
    result = []
    for piece in pieces:
        if is_punct_only(piece.word) and piece.tag != "PUNC":
            log.record("D7 piece that is punctuation only retagged PUNC (D4)", token.line)
            piece = piece._replace(tag="PUNC")
        result.extend(split_attached_marks(piece, log, label="D7"))
    return result


def run_sentences(cleaned, log):
    """D9 segmentation, D6 removal of sentences with unusable tokens, then D7 splitting.

    Returns a list of sentences: dicts with the article id, the part (title or body) and the tokens.
    """
    sentences = []
    for item in cleaned:
        for sentence in segment(item["tokens"]):
            log.record("D9 sentences found (before D6)")
            unusable = [t for t in sentence if is_unusable(t)]
            if unusable:
                log.record("D6 sentences removed", sentence[0].line)
                log.record("D6 tokens in removed sentences", n=len(sentence))
                log.record("D6 unusable tokens: empty word", n=sum(1 for t in unusable if t.word == ""))
                log.record("D6 unusable tokens: PUNC tag on text", n=sum(1 for t in unusable if t.word != ""))
                continue
            pieces = []
            for token in sentence:
                pieces.extend(split_multiword(token, log))
            if pieces[-1].word != "።":
                log.record("D9 kept sentences without a final full stop", sentence[0].line)
            sentences.append({"article_id": item["article_id"], "part": item["part"], "tokens": pieces})
    return sentences


def check_sentences(sentences):
    """Sanity checks on the final sentences. Raises AssertionError if a rule is violated."""
    for sentence in sentences:
        tokens = sentence["tokens"]
        assert tokens, sentence
        for token in tokens:
            assert token.word != "" and " " not in token.word, token
            assert TAG_PATTERN.match(token.tag), token
            assert not is_unusable(token), token
            assert not any(is_control_char(ch) for ch in token.word), token
            assert not (is_punct_only(token.word) and token.tag != "PUNC"), token
            if token.tag != "PUNC":
                assert token.word[0] not in ATTACHABLE and token.word[-1] not in ATTACHABLE, token
            if token.word == "።":
                assert token is tokens[-1], ("full stop inside a sentence", sentence["article_id"], token)


def print_log(log):
    print(f"{'Decision':<68}{'Count':>9}  First lines")
    for key in sorted(log.counts):
        lines = ", ".join(str(n) for n in log.examples.get(key, []))
        print(f"{key:<68}{log.counts[key]:>9,}  {lines}")
    for key in sorted(log.notes):
        for text in log.notes[key]:
            print(f"Note ({key}): {text}")


def check_cleaned(cleaned):
    """Sanity checks on the result of D2-D5. Raises AssertionError if a rule is violated."""
    for item in cleaned:
        for token in item["tokens"]:
            assert not any(is_control_char(ch) for ch in token.word), token
            assert not (is_punct_only(token.word) and token.tag != "PUNC"), token
            if token.tag != "PUNC" and " " not in token.word and token.word:
                assert token.word[0] not in ATTACHABLE and token.word[-1] not in ATTACHABLE, token


# ----------------------------------------------------------------------------------------
# Output files
# ----------------------------------------------------------------------------------------
def build_records(sentences):
    """Give every kept sentence an id and turn it into a plain record (words and tags as lists)."""
    records = []
    for number, sentence in enumerate(sentences, start=1):
        tokens = sentence["tokens"]
        records.append({"sentence_id": number, "article_id": sentence["article_id"],
                        "part": sentence["part"], "first_line": tokens[0].line,
                        "words": [t.word for t in tokens], "tags": [t.tag for t in tokens]})
    return records


def check_records(records):
    """Every sentence has as many words as tags, and sentence ids are unique."""
    assert len({r["sentence_id"] for r in records}) == len(records)
    for record in records:
        assert len(record["words"]) == len(record["tags"]) > 0, record["sentence_id"]


def write_sentences_json(records, path):
    """Write a JSON array with one sentence per line (valid JSON, and easy to compare line by line)."""
    body = ",\n".join(json.dumps(record, ensure_ascii=False) for record in records)
    Path(path).write_text("[\n" + body + "\n]\n", encoding="utf-8")


def write_log_csv(log, path):
    """One row per decision step: decision id, action, count, first example lines, note."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["decision", "action", "count", "example_lines", "note"])
        for key in sorted(log.counts):
            decision, action = key.split(" ", 1)
            examples = "; ".join(str(n) for n in log.examples.get(key, []))
            writer.writerow([decision, action, log.counts[key], examples, " | ".join(log.notes.get(key, []))])


def write_summary_csv(summary, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["measure", "value"])
        writer.writerows(summary)


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_pipeline(path):
    """Run every preprocessing step on the raw file. Returns (log, summary rows, sentence records)."""
    lines = split_lines(read_raw(path))
    articles, problems = parse_articles(lines)
    assert not problems, f"unexpected file structure: {problems[:3]}"
    raw_tokens = sum(len(a["title"]) + len(a["body"]) for a in articles)

    log = DecisionLog()
    log.declare("D9 kept sentences without a final full stop")
    kept, cleaned = run_cleaning(articles, log)
    check_cleaned(cleaned)
    after_cleaning = sum(len(item["tokens"]) for item in cleaned)
    sentences = run_sentences(cleaned, log)
    check_sentences(sentences)
    records = build_records(sentences)
    check_records(records)

    words = [w for r in records for w in r["words"]]
    tags = {t for r in records for t in r["tags"]}
    summary = [
        ("Articles read", len(articles)),
        ("Articles kept", len(kept)),
        ("Word lines in the raw file", raw_tokens),
        ("Tokens after D8 and D2-D5", after_cleaning),
        ("Sentences found (D9)", log.counts["D9 sentences found (before D6)"]),
        ("Sentences removed (D6)", log.counts["D6 sentences removed"]),
        ("Sentences kept", len(records)),
        ("Tokens kept", len(words)),
        ("Word types kept", len(set(words))),
        ("Tags used", len(tags)),
    ]
    return log, summary, records


def main():
    parser = argparse.ArgumentParser(description="Preprocess the raw WIC corpus.")
    parser.add_argument("path", nargs="?", default=DEFAULT_PATH, help="WIC file (.gz or plain)")
    parser.add_argument("--processed-dir", default="data/processed", help="where the sentence file is written")
    parser.add_argument("--stats-dir", default="results/statistics", help="where the log and summary are written")
    args = parser.parse_args()

    log, summary, records = run_pipeline(args.path)

    processed_dir, stats_dir = Path(args.processed_dir), Path(args.stats_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    sentences_path = processed_dir / "all_sentences.json"
    write_sentences_json(records, sentences_path)
    write_log_csv(log, stats_dir / "preprocessing_log.csv")
    write_summary_csv(summary, stats_dir / "preprocessing_summary.csv")

    for measure, value in summary:
        print(f"{measure:<30}{value:>10,}")
    print()
    print_log(log)
    print()
    print(f"Wrote {sentences_path}, {stats_dir / 'preprocessing_log.csv'} and {stats_dir / 'preprocessing_summary.csv'}")
    print("SHA-256 of all_sentences.json:", sha256_of(sentences_path))


if __name__ == "__main__":
    main()