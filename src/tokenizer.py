"""Tokenisation of plain Amharic text with the rules that were used to build the WIC training data.

The rules are those of docs/preprocessing_decisions.md, so that the tagger sees new text in the same
form as the model saw its training data (assignment Task 4):

    D2  control characters (U+0080-U+009F) are removed
    D7  tokens are separated by whitespace
    D5  punctuation marks attached to the start or end of a word become separate tokens
    D9  a sentence ends at the full stop "።"

preprocess.py uses split_marks() from this module, so there is one implementation of the rule.
"""
from inspect_data import ATTACHABLE, is_punct_only

SENTENCE_END = "።"


def is_control_char(ch):
    return 0x80 <= ord(ch) <= 0x9F


def remove_control_characters(text):
    return "".join(ch for ch in text if not is_control_char(ch))


def split_marks(word):
    """Split a word into (leading marks, core, trailing marks) (rule D5).

    Only the marks in ATTACHABLE are split off, and only at the two ends. Empty words, words with
    spaces and punctuation-only words are returned unchanged as ("", word, "").
    """
    if word == "" or " " in word or is_punct_only(word):
        return "", word, ""
    start, end = 0, len(word)
    while start < end and word[start] in ATTACHABLE:
        start += 1
    while end > start and word[end - 1] in ATTACHABLE:
        end -= 1
    return word[:start], word[start:end], word[end:]


def tokenize(text):
    """Split text into tokens: whitespace first (D7), then attached marks (D5)."""
    tokens = []
    for piece in remove_control_characters(text).split():
        lead, core, trail = split_marks(piece)
        tokens.extend(lead)
        if core:
            tokens.append(core)
        tokens.extend(trail)
    return tokens


def split_into_sentences(tokens):
    """Cut a token list after every "።" (rule D9). The last sentence may have no full stop."""
    sentences, current = [], []
    for token in tokens:
        current.append(token)
        if token == SENTENCE_END:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def tokenize_sentences(text):
    """Tokenise text and cut it into sentences: a list of token lists."""
    return split_into_sentences(tokenize(text))