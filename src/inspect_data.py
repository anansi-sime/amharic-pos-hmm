import argparse
import gzip
import re
import statistics
import numpy as np
from collections import Counter
from pathlib import Path

DEFAULT_PATH = "data/raw/wic.vert.gz"

MARKUP = re.compile(r"^<(/?)([A-Za-z]+)")


def read_raw(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return f.read()


def count_invalid_utf8(raw):
    count, pos = 0, 0
    while True:
        try:
            raw[pos:].decode("utf-8")
            return count
        except UnicodeDecodeError as err:
            count += 1
            pos += err.start + 1


def split_lines(raw):
    text = raw.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  
    return lines


def classify(line):
    if line == "":
        return "blank"
    match = MARKUP.match(line)
    if match:
        return "markup: <" + match.group(1) + match.group(2) + ">"
    return "word"


def find_control_characters(lines):
    found = []
    for number, line in enumerate(lines, start=1):
        for column, field in enumerate(line.split("\t"), start=1):
            bad = field.count("\ufffd")
            c1 = [hex(ord(ch)) for ch in field if 0x80 <= ord(ch) <= 0x9F]
            if bad or c1:
                found.append((number, column, bad, c1))
    return found


# The standard dateline looks like: <dateline place="..." month="..." date="..." />
STANDARD_DATELINE = re.compile(r'^<dateline place="[^"]*" month="[^"]*" date="[^"]*" />$')
# A real WIC tag is made of capital letters only (N, NP, VREL, ...).
TAG_PATTERN = re.compile(r"^[A-Z]+$")


def parse_articles(lines):
    """
    Expected order inside every article:
    <doc> -> <title> -> title tokens -> </title> -> <dateline> -> body tokens
    Returns (articles, problems).
    """
    articles, problems = [], []
    current, state = None, "start"
    for number, line in enumerate(lines, start=1):
        kind = classify(line)
        if kind == "markup: <doc>":
            if current is not None and state != "body":
                problems.append((number, "previous article ended in state " + state))
            id_match = re.search(r'id="([^"]*)"', line)
            current = {"id": id_match.group(1) if id_match else None, "line": number,
                       "dateline": None, "title": [], "body": []}
            articles.append(current)
            state = "after_doc"
        elif kind == "markup: <title>":
            if state != "after_doc":
                problems.append((number, "<title> found in state " + state))
            state = "title"
        elif kind == "markup: </title>":
            if state != "title":
                problems.append((number, "</title> found in state " + state))
            state = "after_title"
        elif kind == "markup: <dateline>":
            if state != "after_title":
                problems.append((number, "<dateline> found in state " + state))
            if current is not None:
                current["dateline"] = line
            state = "body"
        elif kind == "word" and state in ("title", "body"):
            current[state].append((number, line.split("\t")))
        else:
            problems.append((number, "unexpected " + kind + " in state " + state))
    if state != "body":
        problems.append((len(lines), "file ended in state " + state))
    return articles, problems


def all_tokens(articles):
    for article in articles:
        yield from article["title"]
        yield from article["body"]


PUNCT_CHARS = set("፡።፣፤፥፦፧፨\"/-!.$:?,;'()[]")

ATTACHABLE = set("፡።፣፤፥፦፧፨\"!?")


def is_punct_only(word):
    return word != "" and all(ch in PUNCT_CHARS for ch in word)


def parts(articles):
    for article in articles:
        yield article, "title", article["title"]
        yield article, "body", article["body"]


def split_sentences(tokens):
    sentences, current = [], []
    for fields in tokens:
        current.append(fields)
        if fields[0] == "።":
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def show_examples(title, items, limit=5):
    print(f"{title}: {len(items):,}")
    for number, fields in items[:limit]:
        print(f"    line {number}: {fields}")


def main():
    parser = argparse.ArgumentParser(description="Inspect the raw WIC corpus.")
    parser.add_argument("path", nargs="?", default=DEFAULT_PATH, help="WIC file (.gz or plain)")
    args = parser.parse_args()

    raw = read_raw(args.path)
    lines = split_lines(raw)

    print("File:", args.path)
    print("Size in bytes:", len(raw))
    print("Invalid UTF-8 bytes:", count_invalid_utf8(raw))
    print("Carriage returns (\\r):", raw.count(b"\r"))
    print("Total lines:", len(lines))

    print("\nLine types:")
    kinds = Counter(classify(line) for line in lines)
    for kind, count in sorted(kinds.items()):
        print(f"  {kind:<20} {count:>8,}")

    print("\nColumns per word line (tab-separated):")
    columns = Counter(len(line.split("\t")) for line in lines if classify(line) == "word")
    for n_columns, count in sorted(columns.items()):
        print(f"  {n_columns} columns: {count:>8,} lines")

    print("\nLines with invalid bytes (U+FFFD) or control characters (U+0080-U+009F):")

    for number, column, bad, c1 in find_control_characters(lines):
        print(f"  line {number:>7}, column {column}: invalid bytes={bad}, control chars={c1}")


    # Piece 2: articles and tags
    articles, problems = parse_articles(lines)

    print("\nArticles:", len(articles), "| unique ids:", len({a["id"] for a in articles}))
    print("Structure problems found:", len(problems))
    for number, message in problems[:10]:
        print("  line", number, message)

    n_title = sum(len(a["title"]) for a in articles)
    n_body = sum(len(a["body"]) for a in articles)
    print(f"Tokens in titles: {n_title:,} | in bodies: {n_body:,} | total: {n_title + n_body:,}")

    irregular = [a for a in articles if not STANDARD_DATELINE.match(a["dateline"])]
    print(f"\nDatelines in the standard format: {len(articles) - len(irregular):,} of {len(articles):,}")
    print("Irregular datelines (first 5 shown, text cut at 90 characters):")
    for article in irregular[:5]:
        print("  article", article["id"], "->", repr(article["dateline"][:90]))

    sizes = sorted(len(a["title"]) + len(a["body"]) for a in articles)
    print("\nArticle length in tokens: min", sizes[0], "| median", statistics.median(sizes),
          "| mean", round(statistics.mean(sizes), 1), "| max", sizes[-1])

    prefixes = Counter(re.match(r"[A-Za-z]+", a["id"]).group(0) for a in articles)
    print("Article id prefixes (articles):", dict(prefixes.most_common()))

    tag_counts = Counter(f[1] for _, f in all_tokens(articles) if len(f) >= 2)
    real = {t: c for t, c in tag_counts.items() if TAG_PATTERN.match(t)}
    junk = {t: c for t, c in tag_counts.items() if not TAG_PATTERN.match(t)}
    total = n_title + n_body
    print(f"\nTag labels: {len(tag_counts)} in the raw file = {len(real)} real tags + {len(junk)} junk labels")
    print("Junk labels (not tags, they come from the 2-column lines):", junk)
    print(f"{'Tag':<8}{'Count':>9}{'Share':>9}")
    for tag, count in sorted(real.items(), key=lambda item: -item[1]):
        print(f"{tag:<8}{count:>9,}{count / total * 100:>8.2f}%")

    #Piece 3: punctuation, sentence boundaries, anomalies
    tokens = list(all_tokens(articles))

    print("\n== Punctuation and sentence boundaries ==")
    punc_words = Counter(f[0] for _, f in tokens if len(f) >= 2 and f[1] == "PUNC")
    print("Most common tokens tagged PUNC:", punc_words.most_common(10))
    stops = [f for _, f in tokens if f[0] == "።"]
    print(f"Standalone '።' tokens: {len(stops):,} | their tags:", dict(Counter(f[1] for f in stops)))
    print("Question marks ('?' or '፧'):", sum(1 for _, f in tokens if f[0] in ("?", "፧")))
    print("'!' tokens:", sum(1 for _, f in tokens if f[0] == "!"))
    for article, name, toks in parts(articles):
        words = [f[0] for _, f in toks]
        for i, word in enumerate(words):
            if word == "!":
                print("   '!' in", article["id"], name, "->", " ".join(words[max(0, i - 2):i + 3]))

    title_ends = [(a["id"], a["title"][-1][1]) for a in articles]
    print(f"\nTitles ending in a standalone '።': {sum(1 for _, f in title_ends if f[0] == '።'):,} of {len(articles):,}")
    other_titles = [(i, f) for i, f in title_ends if f[0] != "።"]
    print(f"Other titles: {len(other_titles)}; of these the last token ends with '።': "
          f"{sum(1 for _, f in other_titles if f[0].endswith('።'))}")
    print("   words in each of those last tokens:", [len(f[0].split()) for _, f in other_titles])
    print("   example:", other_titles[0][0], other_titles[0][1])
    body_ends = [(a["id"], a["body"][-1][1]) for a in articles]
    print(f"Bodies ending in a standalone '።': {sum(1 for _, f in body_ends if f[0] == '።'):,} of {len(articles):,}")
    print("Last tokens of the other bodies:", Counter(tuple(f) for _, f in body_ends if f[0] != "።").most_common(4))

    print("\n== Anomalies (line numbers refer to the raw file) ==")
    two_col = [(n, f) for n, f in tokens if len(f) == 2]
    empty = [(n, f) for n, f in tokens if f[0] == ""]
    multiword = [(n, f) for n, f in tokens if " " in f[0]]
    punc_text = [(n, f) for n, f in tokens if len(f) >= 2 and f[1] == "PUNC" and f[0] != ""
                 and not is_punct_only(f[0])]
    punct_not_punc = [(n, f) for n, f in tokens if len(f) >= 2 and f[1] != "PUNC" and is_punct_only(f[0])]
    attached = [(n, f) for n, f in tokens if len(f) >= 2 and f[1] != "PUNC" and " " not in f[0]
                and f[0] != "" and not is_punct_only(f[0])
                and (f[0][0] in ATTACHABLE or f[0][-1] in ATTACHABLE)]
    show_examples("Lines with only 2 columns", two_col, limit=3)
    print("   line numbers:", [n for n, _ in two_col])
    show_examples("Empty word tokens", empty, limit=3)
    print("   tags of empty tokens:", dict(Counter(f[1] for _, f in empty)))
    show_examples("Punctuation-only tokens whose tag is not PUNC", punct_not_punc, limit=4)
    show_examples("Tokens tagged PUNC that contain text", punc_text, limit=3)
    print("   of these, with spaces:", sum(1 for _, f in punc_text if " " in f[0]),
          "| single words:", sum(1 for _, f in punc_text if " " not in f[0]))
    show_examples("Word tokens (not PUNC) with a mark glued to the start or end", attached, limit=4)
    show_examples("Tokens that contain spaces (multi-word units)", multiword, limit=3)
    print("   tags of multi-word tokens:", Counter(f[1] for _, f in multiword).most_common(8))
    print("   containing '።':", sum(1 for _, f in multiword if "።" in f[0]),
          "| most words in one token:", max(len(f[0].split()) for _, f in multiword))

    seen = {}
    for article in articles:
        seen.setdefault(tuple(f[0] for _, f in article["body"]), []).append(article["id"])
    print("Articles with an identical body:", [ids for ids in seen.values() if len(ids) > 1])

    print("\n== Preview: sentences if we split after every standalone '።' ==")
    print("(rough: junk 2-column lines and empty tokens skipped, nothing else cleaned yet)")
    lengths = []
    for article, name, toks in parts(articles):
        clean = [f for _, f in toks if len(f) == 3 and f[0] != ""]
        lengths.extend(len(sentence) for sentence in split_sentences(clean))
    low, high, top = np.percentile(lengths, [5, 95, 99])
    print(f"Sentences: {len(lengths):,} | mean length {statistics.mean(lengths):.1f} | median "
          f"{statistics.median(lengths)} | 5th/95th/99th percentile {low:.0f}/{high:.0f}/{top:.0f} | "
          f"max {max(lengths)}")
    print("Sentences with 3 tokens or fewer:", sum(1 for x in lengths if x <= 3),
          "| with more than 60 tokens:", sum(1 for x in lengths if x > 60))

    print("\n== Vocabulary preview (raw words, nothing cleaned yet) ==")
    word_counts = Counter(f[0] for _, f in tokens if f[0] != "")
    hapax = sum(1 for c in word_counts.values() if c == 1)
    tags_of_word = {}
    for _, f in tokens:
        if len(f) >= 2 and f[0] != "":
            tags_of_word.setdefault(f[0], set()).add(f[1])
    ambiguous = sum(1 for t in tags_of_word.values() if len(t) > 1)
    print(f"Word types: {len(word_counts):,} | seen only once: {hapax:,} ({hapax / len(word_counts) * 100:.1f}%)")
    print(f"Types that occur with more than one tag: {ambiguous:,} ({ambiguous / len(word_counts) * 100:.1f}%)")

if __name__ == "__main__":
    main()