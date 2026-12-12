import argparse
import gzip
import re
import statistics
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

if __name__ == "__main__":
    main()