"""Task 1a: inspect the raw WIC corpus.

This script only READS the raw file; it never changes it. It prints its findings and writes
three files to data/inspected/:
    wic_structure_report.md    how WIC marks tokens, tags, sentences, articles and punctuation
    wic_format_examples.txt    real excerpts from the raw file for each finding
    malformed_lines.csv        one row per malformed or anomalous token, with its line number

Run from the project root:   python src/inspect_data.py
"""
import argparse
import csv
import gzip
import hashlib
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_PATH = "data/raw/wic.vert.gz"
DEFAULT_OUT_DIR = "data/inspected"

# A markup line starts with "<" followed by an optional "/" and a letter,
# for example <doc ...>, <title>, </title>, <dateline ... />.
MARKUP = re.compile(r"^<(/?)([A-Za-z]+)")
# The standard dateline looks like: <dateline place="..." month="..." date="..." />
STANDARD_DATELINE = re.compile(r'^<dateline place="[^"]*" month="[^"]*" date="[^"]*" />$')
# A real WIC tag is made of capital letters only (N, NP, VREL, ...).
TAG_PATTERN = re.compile(r"^[A-Z]+$")
# Characters we treat as punctuation when we ask "is this token punctuation only?".
PUNCT_CHARS = set("፡።፣፤፥፦፧፨\"/-!.$:?,;'()[]")
# Marks that can be glued to the start or end of a word (as in "ወሎ፣").
ATTACHABLE = set("፡።፣፤፥፦፧፨\"!?")


# ----------------------------------------------------------------------------------------
# Reading and classifying lines
# ----------------------------------------------------------------------------------------
def read_raw(path):
    """Return the file's bytes. Works for .gz files and plain text files."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return f.read()


def count_invalid_utf8(raw):
    """Count the bytes that are not valid UTF-8 (strict decoding stops at each one)."""
    count, pos = 0, 0
    while True:
        try:
            raw[pos:].decode("utf-8")
            return count
        except UnicodeDecodeError as err:
            count += 1
            pos += err.start + 1


def split_lines(raw):
    """Decode the bytes and split into lines.

    errors="replace" turns every invalid byte into the character U+FFFD,
    so nothing is silently lost and we can find those places afterwards.
    """
    text = raw.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()  # the empty string after the final newline is not a line
    return lines


def classify(line):
    """Say what kind of line this is: blank, a markup tag, or a word line."""
    if line == "":
        return "blank"
    match = MARKUP.match(line)
    if match:
        return "markup: <" + match.group(1) + match.group(2) + ">"
    return "word"


def find_control_characters(lines):
    """Find lines with U+FFFD (an invalid byte) or a C1 control character U+0080-U+009F."""
    found = []
    for number, line in enumerate(lines, start=1):
        for column, field in enumerate(line.split("\t"), start=1):
            bad = field.count("\ufffd")
            c1 = [hex(ord(ch)) for ch in field if 0x80 <= ord(ch) <= 0x9F]
            if bad or c1:
                found.append((number, column, bad, c1))
    return found


# ----------------------------------------------------------------------------------------
# Articles and tokens
# ----------------------------------------------------------------------------------------
def parse_articles(lines):
    """Group the lines into articles and check that every article has the same shape.

    Expected order inside every article:
    <doc> -> <title> -> title tokens -> </title> -> <dateline> -> body tokens
    Returns (articles, problems). Each article is a dict with its id, the line numbers of its
    <doc> and <dateline> lines, and two lists of (line_number, fields): "title" and "body".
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
                       "dateline": None, "dateline_line": None, "title": [], "body": []}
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
                current["dateline_line"] = number
            state = "body"
        elif kind == "word" and state in ("title", "body"):
            current[state].append((number, line.split("\t")))
        else:
            problems.append((number, "unexpected " + kind + " in state " + state))
    if state != "body":
        problems.append((len(lines), "file ended in state " + state))
    return articles, problems


def all_tokens(articles):
    """Yield (line_number, fields) for every word line, titles first then body, article by article."""
    for article in articles:
        yield from article["title"]
        yield from article["body"]


def located_tokens(articles):
    """Like all_tokens, but each item also says which article and which part (title/body) it is in."""
    for article in articles:
        for part in ("title", "body"):
            for number, fields in article[part]:
                yield number, fields, article["id"], part


def is_punct_only(word):
    """True if the token is not empty and every character in it is punctuation."""
    return word != "" and all(ch in PUNCT_CHARS for ch in word)


def parts(articles):
    """Yield (article, "title" or "body", tokens) for every title and every body."""
    for article in articles:
        yield article, "title", article["title"]
        yield article, "body", article["body"]


def split_sentences(tokens):
    """Cut a list of word lines after every standalone "።". The last piece may have no full stop."""
    sentences, current = [], []
    for fields in tokens:
        current.append(fields)
        if fields[0] == "።":
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def visible(text):
    """Make tabs and control characters readable: tab -> <TAB>, U+0093 -> \\x93."""
    text = text.replace("\t", "<TAB>")
    return "".join(f"\\x{ord(ch):02x}" if 0x80 <= ord(ch) <= 0x9F else ch for ch in text)


def has_control_char(text):
    return any(0x80 <= ord(ch) <= 0x9F for ch in text)


# ----------------------------------------------------------------------------------------
# Collecting every finding in one dictionary
# ----------------------------------------------------------------------------------------
def collect_facts(path):
    """Read the corpus and compute every number that the console output and the files use."""
    raw = read_raw(path)
    lines = split_lines(raw)
    facts = {"path": str(path), "lines": lines, "size": len(raw),
             "sha256": hashlib.sha256(raw).hexdigest(),
             "invalid_bytes": count_invalid_utf8(raw),
             "carriage_returns": raw.count(b"\r"), "n_lines": len(lines)}
    facts["kinds"] = Counter(classify(line) for line in lines)
    facts["columns"] = Counter(len(line.split("\t")) for line in lines if classify(line) == "word")
    facts["control"] = find_control_characters(lines)

    articles, problems = parse_articles(lines)
    facts["articles"], facts["problems"] = articles, problems
    facts["n_title"] = sum(len(a["title"]) for a in articles)
    facts["n_body"] = sum(len(a["body"]) for a in articles)
    facts["total"] = facts["n_title"] + facts["n_body"]
    facts["irregular"] = [a for a in articles if not STANDARD_DATELINE.match(a["dateline"])]
    facts["sizes"] = sorted(len(a["title"]) + len(a["body"]) for a in articles)
    facts["prefixes"] = Counter(re.match(r"[A-Za-z]+", a["id"]).group(0) for a in articles)

    tag_counts = Counter(f[1] for _, f in all_tokens(articles) if len(f) >= 2)
    facts["tag_counts"] = tag_counts
    facts["real_tags"] = {t: c for t, c in tag_counts.items() if TAG_PATTERN.match(t)}
    facts["junk_tags"] = {t: c for t, c in tag_counts.items() if not TAG_PATTERN.match(t)}

    tokens = list(all_tokens(articles))
    facts["tokens"] = tokens
    facts["located"] = list(located_tokens(articles))
    facts["punc_words"] = Counter(f[0] for _, f in tokens if len(f) >= 2 and f[1] == "PUNC")
    stops = [f for _, f in tokens if f[0] == "።"]
    facts["stops"] = stops
    facts["question_marks"] = sum(1 for _, f in tokens if f[0] in ("?", "፧"))
    facts["exclamations"] = sum(1 for _, f in tokens if f[0] == "!")
    contexts = []
    for article, name, toks in parts(articles):
        words = [f[0] for _, f in toks]
        for i, word in enumerate(words):
            if word == "!":
                contexts.append((article["id"], name, toks[i][0], " ".join(words[max(0, i - 2):i + 3])))
    facts["exclamation_contexts"] = contexts

    facts["title_ends"] = [(a["id"], a["title"][-1][0], a["title"][-1][1]) for a in articles]
    facts["body_ends"] = [(a["id"], a["body"][-1][0], a["body"][-1][1]) for a in articles]

    facts["two_col"] = [(n, f) for n, f in tokens if len(f) == 2]
    facts["empty"] = [(n, f) for n, f in tokens if f[0] == ""]
    facts["multiword"] = [(n, f) for n, f in tokens if " " in f[0]]
    facts["punc_text"] = [(n, f) for n, f in tokens if len(f) >= 2 and f[1] == "PUNC"
                          and f[0] != "" and not is_punct_only(f[0])]
    facts["punct_not_punc"] = [(n, f) for n, f in tokens if len(f) >= 2 and f[1] != "PUNC"
                               and is_punct_only(f[0])]
    facts["attached"] = [(n, f) for n, f in tokens if len(f) >= 2 and f[1] != "PUNC" and " " not in f[0]
                         and f[0] != "" and not is_punct_only(f[0])
                         and (f[0][0] in ATTACHABLE or f[0][-1] in ATTACHABLE)]
    seen = {}
    for article in articles:
        seen.setdefault(tuple(f[0] for _, f in article["body"]), []).append(article["id"])
    facts["duplicates"] = [ids for ids in seen.values() if len(ids) > 1]

    lengths = []
    for article, name, toks in parts(articles):
        clean = [f for _, f in toks if len(f) == 3 and f[0] != ""]
        lengths.extend(len(sentence) for sentence in split_sentences(clean))
    low, high, top = np.percentile(lengths, [5, 95, 99])
    facts["sentences"] = {"n": len(lengths), "mean": statistics.mean(lengths),
                          "median": statistics.median(lengths), "p5": low, "p95": high, "p99": top,
                          "max": max(lengths), "short": sum(1 for x in lengths if x <= 3),
                          "long": sum(1 for x in lengths if x > 60)}

    word_counts = Counter(f[0] for _, f in tokens if f[0] != "")
    tags_of_word = {}
    for _, f in tokens:
        if len(f) >= 2 and f[0] != "":
            tags_of_word.setdefault(f[0], set()).add(f[1])
    facts["types"] = len(word_counts)
    facts["hapax"] = sum(1 for c in word_counts.values() if c == 1)
    facts["ambiguous"] = sum(1 for t in tags_of_word.values() if len(t) > 1)
    facts["anomaly_rows"] = build_anomaly_rows(facts["located"])
    return facts


def build_anomaly_rows(located):
    """One row per (token, category) for every malformed or anomalous token (multi-word tokens excluded)."""
    rows = []
    for number, f, article_id, part in located:
        word = f[0]
        tag = f[1] if len(f) > 1 else ""
        translit = f[2] if len(f) > 2 else ""

        def add(category, decision, handling):
            rows.append({"line_number": number, "article_id": article_id, "part": part,
                         "category": category, "word": visible(word), "tag": visible(tag),
                         "transliteration": visible(translit), "decision": decision,
                         "proposed_handling": handling})

        if len(f) == 2:
            if is_punct_only(word):
                add("two_column_stop", "D4", "retag as PUNC")
            else:
                add("two_column_junk", "D3", "drop line")
        if word == "":
            add("empty_token", "D6", "remove the sentence that contains it")
        if len(f) >= 2 and tag != "PUNC" and is_punct_only(word):
            add("punct_only_wrong_tag", "D4", "retag as PUNC")
        if len(f) >= 2 and tag == "PUNC" and word != "" and not is_punct_only(word):
            if word == "\x93":
                add("punc_tag_with_text", "D2", "replace U+0093 with a quotation mark")
            else:
                add("punc_tag_with_text", "D6", "remove the sentence that contains it")
        if (len(f) >= 2 and tag != "PUNC" and " " not in word and word != "" and not is_punct_only(word)
                and (word[0] in ATTACHABLE or word[-1] in ATTACHABLE)):
            add("glued_mark", "D5", "split the mark into a separate PUNC token")
        if has_control_char(word):
            add("control_character", "D2",
                "replace U+0093 with a quotation mark" if word == "\x93" else "delete the control character")
    rows.sort(key=lambda r: (r["line_number"], r["category"]))
    return rows


# ----------------------------------------------------------------------------------------
# Console output
# ----------------------------------------------------------------------------------------
def show_examples(title, items, limit=5):
    """Print a count and a few examples, each with its line number in the raw file."""
    print(f"{title}: {len(items):,}")
    for number, fields in items[:limit]:
        print(f"    line {number}: {fields}")


def print_console(facts):
    print("File:", facts["path"])
    print("Size in bytes:", facts["size"])
    print("Invalid UTF-8 bytes:", facts["invalid_bytes"])
    print("Carriage returns (\\r):", facts["carriage_returns"])
    print("Total lines:", facts["n_lines"])

    print("\nLine types:")
    for kind, count in sorted(facts["kinds"].items()):
        print(f"  {kind:<20} {count:>8,}")

    print("\nColumns per word line (tab-separated):")
    for n_columns, count in sorted(facts["columns"].items()):
        print(f"  {n_columns} columns: {count:>8,} lines")

    print("\nLines with invalid bytes (U+FFFD) or control characters (U+0080-U+009F):")
    for number, column, bad, c1 in facts["control"]:
        print(f"  line {number:>7}, column {column}: invalid bytes={bad}, control chars={c1}")

    # ---- articles and tags ----
    articles = facts["articles"]
    print("\nArticles:", len(articles), "| unique ids:", len({a["id"] for a in articles}))
    print("Structure problems found:", len(facts["problems"]))
    for number, message in facts["problems"][:10]:
        print("  line", number, message)
    print(f"Tokens in titles: {facts['n_title']:,} | in bodies: {facts['n_body']:,} | total: {facts['total']:,}")

    irregular = facts["irregular"]
    print(f"\nDatelines in the standard format: {len(articles) - len(irregular):,} of {len(articles):,}")
    print("Irregular datelines (first 5 shown, text cut at 90 characters):")
    for article in irregular[:5]:
        print("  article", article["id"], "->", repr(article["dateline"][:90]))

    sizes = facts["sizes"]
    print("\nArticle length in tokens: min", sizes[0], "| median", statistics.median(sizes),
          "| mean", round(statistics.mean(sizes), 1), "| max", sizes[-1])
    print("Article id prefixes (articles):", dict(facts["prefixes"].most_common()))

    real, junk = facts["real_tags"], facts["junk_tags"]
    print(f"\nTag labels: {len(facts['tag_counts'])} in the raw file = {len(real)} real tags + {len(junk)} junk labels")
    print("Junk labels (not tags, they come from the 2-column lines):", junk)
    print(f"{'Tag':<8}{'Count':>9}{'Share':>9}")
    for tag, count in sorted(real.items(), key=lambda item: -item[1]):
        print(f"{tag:<8}{count:>9,}{count / facts['total'] * 100:>8.2f}%")

    # ---- punctuation, sentence boundaries, anomalies ----
    print("\n== Punctuation and sentence boundaries ==")
    print("Most common tokens tagged PUNC:", facts["punc_words"].most_common(10))
    stops = facts["stops"]
    print(f"Standalone '።' tokens: {len(stops):,} | their tags:", dict(Counter(f[1] for f in stops)))
    print("Question marks ('?' or '፧'):", facts["question_marks"])
    print("'!' tokens:", facts["exclamations"])
    for article_id, name, _, text in facts["exclamation_contexts"]:
        print("   '!' in", article_id, name, "->", text)

    title_ends = facts["title_ends"]
    standalone = sum(1 for _, _, f in title_ends if f[0] == "።")
    print(f"\nTitles ending in a standalone '።': {standalone:,} of {len(articles):,}")
    other_titles = [(i, n, f) for i, n, f in title_ends if f[0] != "።"]
    print(f"Other titles: {len(other_titles)}; of these the last token ends with '።': "
          f"{sum(1 for _, _, f in other_titles if f[0].endswith('።'))}")
    print("   words in each of those last tokens:", [len(f[0].split()) for _, _, f in other_titles])
    print("   example:", other_titles[0][0], other_titles[0][2])
    body_ends = facts["body_ends"]
    print(f"Bodies ending in a standalone '።': {sum(1 for _, _, f in body_ends if f[0] == '።'):,} of {len(articles):,}")
    print("Last tokens of the other bodies:",
          Counter(tuple(f) for _, _, f in body_ends if f[0] != "።").most_common(4))

    print("\n== Anomalies (line numbers refer to the raw file) ==")
    show_examples("Lines with only 2 columns", facts["two_col"], limit=3)
    print("   line numbers:", [n for n, _ in facts["two_col"]])
    show_examples("Empty word tokens", facts["empty"], limit=3)
    print("   tags of empty tokens:", dict(Counter(f[1] for _, f in facts["empty"])))
    show_examples("Punctuation-only tokens whose tag is not PUNC", facts["punct_not_punc"], limit=4)
    show_examples("Tokens tagged PUNC that contain text", facts["punc_text"], limit=3)
    punc_text = facts["punc_text"]
    print("   of these, with spaces:", sum(1 for _, f in punc_text if " " in f[0]),
          "| single words:", sum(1 for _, f in punc_text if " " not in f[0]))
    show_examples("Word tokens (not PUNC) with a mark glued to the start or end", facts["attached"], limit=4)
    multiword = facts["multiword"]
    show_examples("Tokens that contain spaces (multi-word units)", multiword, limit=3)
    print("   tags of multi-word tokens:", Counter(f[1] for _, f in multiword).most_common(8))
    print("   containing '።':", sum(1 for _, f in multiword if "።" in f[0]),
          "| most words in one token:", max(len(f[0].split()) for _, f in multiword))
    print("Articles with an identical body:", facts["duplicates"])

    s = facts["sentences"]
    print("\n== Preview: sentences if we split after every standalone '።' ==")
    print("(rough: junk 2-column lines and empty tokens skipped, nothing else cleaned yet)")
    print(f"Sentences: {s['n']:,} | mean length {s['mean']:.1f} | median {s['median']} | "
          f"5th/95th/99th percentile {s['p5']:.0f}/{s['p95']:.0f}/{s['p99']:.0f} | max {s['max']}")
    print("Sentences with 3 tokens or fewer:", s["short"], "| with more than 60 tokens:", s["long"])

    print("\n== Vocabulary preview (raw words, nothing cleaned yet) ==")
    print(f"Word types: {facts['types']:,} | seen only once: {facts['hapax']:,} "
          f"({facts['hapax'] / facts['types'] * 100:.1f}%)")
    print(f"Types that occur with more than one tag: {facts['ambiguous']:,} "
          f"({facts['ambiguous'] / facts['types'] * 100:.1f}%)")


# ----------------------------------------------------------------------------------------
# Output files
# ----------------------------------------------------------------------------------------
def write_malformed_csv(facts, path):
    """Write one row per malformed or anomalous token. A token can appear under more than one category."""
    fields = ["line_number", "article_id", "part", "category", "word", "tag",
              "transliteration", "decision", "proposed_handling"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(facts["anomaly_rows"])


def excerpt(lines, first, last, marked=None):
    """Return raw lines first..last (1-based) with line numbers; the line `marked` gets '>>'."""
    out = []
    for n in range(max(1, first), min(len(lines), last) + 1):
        flag = ">>" if n == marked else "  "
        out.append(f"{flag} L{n:>6}: {visible(lines[n - 1])}")
    return "\n".join(out)


def write_examples(facts, path):
    """Write real excerpts from the raw file, one block per finding. Tabs are shown as <TAB>."""
    lines, articles = facts["lines"], facts["articles"]
    blocks = []

    def block(title, note, text):
        blocks.append(f"{'=' * 90}\n{title}\n{note}\n{'-' * 90}\n{text}\n")

    block("1. The start of the file (first article)",
          "Markup lines start with '<'. Word lines have three tab-separated columns: word, tag, transliteration.",
          excerpt(lines, 1, 26))
    second = articles[1]["line"]
    block("2. An article boundary",
          "No closing </doc> tag exists: an article ends where the next <doc ...> line starts.",
          excerpt(lines, second - 4, second + 4))
    irregular = facts["irregular"][:3]
    block("3. Irregular <dateline> lines",
          f"{len(facts['irregular'])} of {len(articles)} datelines differ from the standard format "
          "(missing spaces between attributes, spaces around '=', or Latin-script place names).",
          "\n\n".join(excerpt(lines, a["dateline_line"], a["dateline_line"], a["dateline_line"]) for a in irregular))
    others = [(i, n, f) for i, n, f in facts["title_ends"] if f[0] != "።"][:4]
    block("4. Titles whose last token fuses words with the sentence-final stop",
          "The last token of the title is tagged PUNC but contains words and '።' separated by spaces.",
          "\n\n".join(excerpt(lines, n - 2, n + 1, n) for _, n, _ in others))
    block("5. Lines with only two columns",
          "Most are numbers at the end of an article; one is '።' with its transliteration in the tag column.",
          "\n\n".join(excerpt(lines, n - 1, n + 1, n) for n, _ in facts["two_col"][:3]))
    block("6. Lines with control characters",
          "Invalid UTF-8 bytes (shown as U+FFFD) sit in column 3; column 1 holds a control character on the same line.",
          "\n".join(f"   L{n:>6}: {visible(lines[n - 1])}" for n in sorted({c[0] for c in facts["control"]})))
    block("7. Empty word tokens",
          "The word and transliteration are empty; only the tag is present.",
          "\n\n".join(excerpt(lines, n - 1, n + 1, n) for n, _ in facts["empty"][:3]))
    block("8. Punctuation-only tokens that carry a word tag",
          "The token text is punctuation, the tag is not PUNC.",
          "\n\n".join(excerpt(lines, n - 1, n + 1, n) for n, _ in facts["punct_not_punc"][:4]))
    single = [(n, f) for n, f in facts["punc_text"] if " " not in f[0]][:3]
    spaced = [(n, f) for n, f in facts["punc_text"] if " " in f[0]][:3]
    block("9. Tokens tagged PUNC that contain text",
          "Single words first, then tokens that contain spaces.",
          "\n\n".join(excerpt(lines, n - 1, n + 1, n) for n, _ in single + spaced))
    block("10. Punctuation marks glued to a word",
          "The word carries its own tag; the mark is part of the same token.",
          "\n\n".join(excerpt(lines, n - 1, n + 1, n) for n, _ in facts["attached"][:4]))
    block("11. Multi-word tokens",
          "One line holds several words separated by spaces and a single tag.",
          "\n\n".join(excerpt(lines, n - 1, n + 1, n) for n, _ in facts["multiword"][:4]))
    block("12. The '!' token",
          "Every occurrence, with its neighbours.",
          "\n\n".join(excerpt(lines, n - 2, n + 2, n) for _, _, n, _ in facts["exclamation_contexts"]))
    Path(path).write_text("\n".join(blocks), encoding="utf-8")


def counts_text(pairs):
    """Format (label, count) pairs as: `label` (count), `label` (count)."""
    return ", ".join(f"`{label}` ({count:,})" for label, count in pairs)


def line_list(items, limit=5):
    """Format the first few line numbers of a list of (line, fields) items."""
    shown = ", ".join(str(n) for n, _ in items[:limit])
    return shown + (", ..." if len(items) > limit else "")


def write_report(facts, path):
    """Write the structure report in Markdown. Every number comes from `facts`."""
    kinds, columns, articles = facts["kinds"], facts["columns"], facts["articles"]
    real, junk, total = facts["real_tags"], facts["junk_tags"], facts["total"]
    s = facts["sentences"]
    out = []
    w = out.append

    w("# WIC Corpus Structure Report\n")
    w(f"Generated by `src/inspect_data.py` from `{facts['path']}`. "
      "All figures in this report are computed by the script; line numbers are 1-based positions "
      "in the decompressed file.\n")
    w(f"SHA-256 of the decompressed text: `{facts['sha256']}`\n")

    w("## 1. File and encoding\n")
    invalid_cols = Counter(col for _, col, bad, _ in facts["control"] if bad)
    c1_codes = Counter(code for _, col, _, codes in facts["control"] for code in codes)
    w("| Property | Value |")
    w("|---|---|")
    w(f"| Size (decompressed) | {facts['size']:,} bytes |")
    w(f"| Lines | {facts['n_lines']:,} |")
    w(f"| Line terminator | LF only (carriage returns: {facts['carriage_returns']}) |")
    invalid_text = ", ".join(f"column {c}: {n}" for c, n in sorted(invalid_cols.items()))
    c1_text = ", ".join(f"U+{int(code, 16):04X} x{n}" for code, n in sorted(c1_codes.items()))
    w(f"| Invalid UTF-8 bytes | {facts['invalid_bytes']} ({invalid_text}) |")
    w(f"| Control characters U+0080-U+009F | {sum(c1_codes.values())} ({c1_text}), "
      f"on {len({n for n, _, _, codes in facts['control'] if codes})} lines |")
    w("")
    w("The file is not strictly valid UTF-8. Decoding with replacement characters loses no usable "
      "information, because every invalid byte lies in column 3 (the transliteration), which is not used.\n")

    w("## 2. Line types\n")
    meanings = {"markup: <doc>": "article start, `<doc id=\"...\">`",
                "markup: <title>": "start of the headline tokens",
                "markup: </title>": "end of the headline tokens",
                "markup: <dateline>": "article metadata (place, month, date)",
                "markup: </doc>": "article end",
                "word": "one token per line", "blank": "empty line"}
    w("| Line type | Count | Meaning |")
    w("|---|---|---|")
    for kind in ["markup: <doc>", "markup: <title>", "markup: </title>", "markup: <dateline>",
                 "markup: </doc>", "word", "blank"]:
        w(f"| `{kind.replace('markup: ', '')}` | {kinds.get(kind, 0):,} | {meanings[kind]} |")
    w("")
    if kinds.get("markup: </doc>", 0) == 0:
        w("No closing `</doc>` tag exists. An article ends where the next `<doc>` line begins.\n")
    w("A line is markup when it starts with `<` followed by a letter or `/`. "
      "Every other non-empty line is a word line.\n")

    w("## 3. Article structure\n")
    shape = "all" if not facts["problems"] else "not all"
    w(f"- Articles: {len(articles):,} (unique ids: {len({a['id'] for a in articles}):,}).")
    w(f"- Structure: {shape} articles follow the order `<doc>`, `<title>`, title tokens, `</title>`, "
      f"`<dateline/>`, body tokens (deviations found: {len(facts['problems'])}).")
    w(f"- Tokens: {facts['n_title']:,} in titles, {facts['n_body']:,} in bodies, {total:,} in total.")
    w(f"- Datelines in the standard format: {len(articles) - len(facts['irregular']):,}; "
      f"irregular: {len(facts['irregular']):,}. The dateline content is not used.")
    sizes = facts["sizes"]
    w(f"- Article length in tokens: minimum {sizes[0]}, median {statistics.median(sizes)}, "
      f"mean {statistics.mean(sizes):.1f}, maximum {sizes[-1]}.")
    w("- Article id prefixes (number of articles): "
      + ", ".join(f"{p} {c}" for p, c in facts["prefixes"].most_common()) + ".\n")

    w("## 4. Word lines\n")
    w("| Columns | Lines | Content |")
    w("|---|---|---|")
    w(f"| 3 | {columns.get(3, 0):,} | word (Ge'ez script), POS tag, transliteration (Latin script, not used) |")
    w(f"| 2 | {columns.get(2, 0):,} | malformed (see section 8) |")
    other = sum(c for n, c in columns.items() if n not in (2, 3))
    w(f"| other | {other:,} | none |\n")

    w("## 5. Tag inventory\n")
    w(f"The raw file contains {len(facts['tag_counts'])} labels: {len(real)} tags and {len(junk)} junk labels. "
      f"Junk labels originate from malformed two-column lines: {counts_text(junk.items())}. "
      "Shares are relative to all word lines.\n")
    w("| Tag | Count | Share |")
    w("|---|---|---|")
    for tag, count in sorted(real.items(), key=lambda item: -item[1]):
        w(f"| {tag} | {count:,} | {count / total * 100:.2f}% |")
    w("")

    w("## 6. Sentence boundaries\n")
    stops = facts["stops"]
    standalone = sum(1 for _, _, f in facts["title_ends"] if f[0] == "።")
    other_titles = [(i, n, f) for i, n, f in facts["title_ends"] if f[0] != "።"]
    bodies = Counter(tuple(f) for _, _, f in facts["body_ends"] if f[0] != "።")
    w("The file contains no sentence markup. Sentence boundaries must be derived from the text.\n")
    w(f"- Standalone `።` tokens: {len(stops):,}; tags: {counts_text(Counter(f[1] for f in stops).most_common())}.")
    w(f"- Question marks (`?`, `፧`): {facts['question_marks']}.")
    w(f"- `!`: {facts['exclamations']} occurrences. Manual observation: each is followed by a continuation of the "
      "same sentence (a further clause, `፣`, `እና`, `ና` or a closing quotation mark); contexts are listed in "
      "`wic_format_examples.txt`. `!` is therefore not treated as a boundary.")
    w(f"- Titles ending in a standalone `።`: {standalone:,} of {len(articles):,}. The remaining {len(other_titles)} "
      "titles end with one token that fuses words and `።` (tagged PUNC).")
    w(f"- Bodies ending in a standalone `።`: {sum(1 for _, _, f in facts['body_ends'] if f[0] == '።'):,} of "
      f"{len(articles):,}. The other {sum(bodies.values())} end with a numeric junk line: "
      f"{counts_text((k[0], c) for k, c in bodies.most_common())}.")
    w("- Rule used: a sentence ends after each standalone `።` token. Title and body are segmented separately.\n")

    w("## 7. Punctuation\n")
    punc_total = facts["tag_counts"].get("PUNC", 0)
    w(f"The tag PUNC covers {punc_total:,} tokens ({punc_total / total * 100:.2f}%). "
      "Punctuation is normally a separate token with its own PUNC tag. Most frequent tokens tagged PUNC:\n")
    w("| Token | Count |")
    w("|---|---|")
    for word, count in facts["punc_words"].most_common(10):
        w(f"| `{word if word else '(empty)'}` | {count:,} |")
    w("")

    w("## 8. Malformed and anomalous tokens\n")
    rows = Counter(r["category"] for r in facts["anomaly_rows"])
    punc_text = facts["punc_text"]
    w("The complete list, with line numbers, is `malformed_lines.csv`. A token can appear under more than "
      "one category. The decision ids refer to `docs/preprocessing_decisions.md`.\n")
    w("| Category | Count | First line numbers | Decision |")
    w("|---|---|---|---|")
    junk_lines = [(n, f) for n, f in facts["two_col"] if not is_punct_only(f[0])]
    stop_lines = [(n, f) for n, f in facts["two_col"] if is_punct_only(f[0])]
    ctrl_lines = sorted({c[0] for c in facts["control"] if c[3]})
    w(f"| Two-column line, numeric junk | {len(junk_lines)} | {line_list(junk_lines)} | D3 |")
    w(f"| Two-column line, `።` with transliteration in the tag column | {len(stop_lines)} | {line_list(stop_lines)} | D4 |")
    w(f"| Empty word token | {len(facts['empty'])} | {line_list(facts['empty'])} | D6 |")
    w(f"| Punctuation-only token with a word tag | {len(facts['punct_not_punc'])} | "
      f"{line_list(facts['punct_not_punc'])} | D4 |")
    w(f"| Token tagged PUNC that contains text | {len(punc_text)} "
      f"({sum(1 for _, f in punc_text if ' ' in f[0])} with spaces, "
      f"{sum(1 for _, f in punc_text if ' ' not in f[0])} single words) | {line_list(punc_text)} | D2, D6 |")
    w(f"| Mark glued to a word (word tag) | {len(facts['attached'])} | {line_list(facts['attached'])} | D5 |")
    w(f"| Control character in the word column | {len(ctrl_lines)} lines | "
      f"{', '.join(map(str, ctrl_lines[:5]))}, ... | D2 |")
    w(f"| Multi-word token (not malformed; tokenisation policy) | {len(facts['multiword']):,} | "
      f"{line_list(facts['multiword'])} | D7 |")
    w(f"| Article with an identical body | {sum(len(ids) - 1 for ids in facts['duplicates'])} "
      f"({', '.join(' = '.join(ids) for ids in facts['duplicates'])}) | n/a | D8 |\n")

    w("## 9. Sentence and vocabulary preview\n")
    w("The figures below are computed on the raw tokens, before any cleaning, by cutting after every "
      "standalone `።` and skipping empty tokens and two-column lines.\n")
    w(f"- Sentences: {s['n']:,}; mean length {s['mean']:.1f} tokens, median {s['median']}, "
      f"5th/95th/99th percentile {s['p5']:.0f}/{s['p95']:.0f}/{s['p99']:.0f}, maximum {s['max']}.")
    w(f"- Sentences of at most 3 tokens: {s['short']}; of more than 60 tokens: {s['long']}.")
    w(f"- Word types: {facts['types']:,}; types seen once: {facts['hapax']:,} "
      f"({facts['hapax'] / facts['types'] * 100:.1f}%).")
    w(f"- Types that occur with more than one tag: {facts['ambiguous']:,} "
      f"({facts['ambiguous'] / facts['types'] * 100:.1f}%).\n")

    w("## 10. Reproduction\n")
    w("`python src/inspect_data.py` regenerates this report, `wic_format_examples.txt` and "
      "`malformed_lines.csv` from the raw file.")
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Inspect the raw WIC corpus.")
    parser.add_argument("path", nargs="?", default=DEFAULT_PATH, help="WIC file (.gz or plain)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="where to write the three output files")
    args = parser.parse_args()

    facts = collect_facts(args.path)
    print_console(facts)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(facts, out_dir / "wic_structure_report.md")
    write_examples(facts, out_dir / "wic_format_examples.txt")
    write_malformed_csv(facts, out_dir / "malformed_lines.csv")
    print(f"\nWrote 3 files to {out_dir}/ (report, examples, malformed lines).")


if __name__ == "__main__":
    main()
