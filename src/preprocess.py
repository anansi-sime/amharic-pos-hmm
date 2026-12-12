"""Task 1b: preprocess the raw WIC corpus into sentence-level (word, tag) data.

This script implements the decisions in docs/preprocessing_decisions.md, step by step.
Raw files are only read, never changed.

Run from the project root:   python src/preprocess.py
"""
import argparse
from collections import Counter, namedtuple

from inspect_data import (ATTACHABLE, DEFAULT_PATH, TAG_PATTERN, is_punct_only, parse_articles,
                          read_raw, split_lines)

# One word line of the corpus. `line` is its position in the raw file (used in the log).
Token = namedtuple("Token", ["line", "word", "tag"])


class DecisionLog:
    """Counts every change made to the corpus and remembers the first line numbers as examples."""

    def __init__(self):
        self.counts = Counter()
        self.examples = {}
        self.notes = []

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

    def note(self, text):
        self.notes.append(text)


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
            log.note(f"D8: {article['id']} has the same body as {first_seen[key]} and was dropped")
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
    for text in log.notes:
        print("Note:", text)


def check_cleaned(cleaned):
    """Sanity checks on the result of D2-D5. Raises AssertionError if a rule is violated."""
    for item in cleaned:
        for token in item["tokens"]:
            assert not any(is_control_char(ch) for ch in token.word), token
            assert not (is_punct_only(token.word) and token.tag != "PUNC"), token
            if token.tag != "PUNC" and " " not in token.word and token.word:
                assert token.word[0] not in ATTACHABLE and token.word[-1] not in ATTACHABLE, token


def main():
    parser = argparse.ArgumentParser(description="Preprocess the raw WIC corpus.")
    parser.add_argument("path", nargs="?", default=DEFAULT_PATH, help="WIC file (.gz or plain)")
    args = parser.parse_args()

    lines = split_lines(read_raw(args.path))
    articles, problems = parse_articles(lines)
    assert not problems, f"unexpected file structure: {problems[:3]}"
    raw_tokens = sum(len(a["title"]) + len(a["body"]) for a in articles)

    log = DecisionLog()
    log.declare("D9 kept sentences without a final full stop")
    kept, cleaned = run_cleaning(articles, log)
    check_cleaned(cleaned)
    after_cleaning = sum(len(i["tokens"]) for i in cleaned)
    sentences = run_sentences(cleaned, log)
    check_sentences(sentences)

    print(f"Articles read: {len(articles):,} | kept: {len(kept):,}")
    print(f"Word lines in the raw file: {raw_tokens:,}")
    print(f"Tokens after D8 and D2-D5: {after_cleaning:,}")
    n_tokens = sum(len(s["tokens"]) for s in sentences)
    tags = Counter(t.tag for s in sentences for t in s["tokens"])
    print(f"Sentences kept: {len(sentences):,} | tokens kept: {n_tokens:,} | tags used: {len(tags)}")
    print(f"Articles with at least one sentence: {len({s['article_id'] for s in sentences}):,}")
    print()
    print_log(log)


if __name__ == "__main__":
    main()