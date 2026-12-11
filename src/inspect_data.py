import argparse
import gzip
import re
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


if __name__ == "__main__":
    main()