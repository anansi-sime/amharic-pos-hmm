# WIC Corpus Preprocessing Decisions

## 1. Purpose and scope

This document records every operation that modifies the WIC corpus between the raw file
(data/raw/wic.vert.gz) and the processed sentence-level files. It satisfies rules 3 and 5 of
section 3.1 of the assignment specification: malformed tokens are fixed or dropped and counted,
and each decision that changes the corpus is logged with its count.

## 2. Governing rules

- Rule 1: sentences are kept as ordered sequences; word-tag pairs are not treated as independent examples.
- Rule 2: the original word order and sentence boundaries are preserved.
- Rule 3: every token has exactly one tag; malformed tokens are fixed or dropped and counted.
- Rule 4: the original WIC tagset is kept; no tag is renamed or merged.
- Rule 5: every decision that changes the corpus is logged with its count.
- Technical rule 4: no decision depends on test-set results.
- Correction criterion: a tag is corrected only when the token text alone determines the correct tag.
  A token whose correct tag could be established only by inference is removed.

## 3. Decisions

| ID | Decision | Rationale | Affected (preliminary) |
|----|----------|-----------|------------------------|
| D1 | Decode the raw file as UTF-8, replacing invalid bytes with U+FFFD. | The 8 invalid bytes occur only in column 3 (transliteration), which is not used; corpus content is unaffected. | 8 bytes on 8 lines |
| D2 | Replace each token consisting only of U+0093 with the quotation mark (").  Delete the control character (U+0091 or U+0097) inside affected words. | Control characters are encoding artefacts and not part of the orthography. | 2 tokens replaced; 6 words corrected |
| D3 | Drop two-column lines consisting of numeric text (for example "1", "75", "1 298") at the end of articles. | They are not tokens and carry no valid tag. | 15 lines |
| D4 | Retag as PUNC every punctuation-only token that carries another tag, including the two-column line "።" / "::". | The token text alone determines the tag. | 19 tokens |
| D5 | Split punctuation marks attached to the start or end of a word. The word keeps its tag; each mark becomes a separate PUNC token. | The tag belongs to the word; the mark is punctuation. Three of the splits expose a sentence-final "።". | 67 tokens split into 73 PUNC tokens |
| D6 | Remove every sentence that contains an unusable token. A token is unusable when its word is empty or when it is tagged PUNC but contains text. | The correct tag of such a token cannot be determined from the token. Removing only the token would merge adjacent sentences (14 such tokens contain the sentence-final "።") or create a transition between tags that were not adjacent in the source. | 90 tokens (31 empty, 59 PUNC-tagged text); 83 sentences; 2,616 tokens (1.3%) |
| D7 | Split multi-word tokens on whitespace and assign the original tag to every piece. Then apply D4 and D5 to the pieces: a piece that is punctuation only receives PUNC, and a mark attached to a piece is split off as a PUNC token. | Training and inference use one whitespace tokenisation (assignment Task 4: same tokenisation rules as Task 1). The tagset is unchanged. A word tag on a punctuation mark would contradict D4; 27 multi-word tokens contain quotation marks or commas. | 5,358 tokens; +6,035 tokens (before the piece-level D4 and D5 corrections) |
| D8 | Remove the second of two articles with identical bodies (meg25a05.htm; meg23a04.htm is kept). | An article present twice could be assigned to both training and test data. | 1 article; 30 tokens |
| D9 | A sentence ends at a standalone "።" token. "!" is not a sentence boundary. Titles are separate sentences. Punctuation tokens are kept with the tag PUNC. | "።" is the only reliable terminator: "?" does not occur and every "!" occurs inside a sentence. | not applicable |
| D10 | Keep all 31 tags unchanged. | Rule 4. The four junk labels found in the raw file ("1", "1 298", "75", "::") are removed by D3 and D4 and are not tags. | 31 tags retained |
| D11 | Apply no letter normalisation and no lower-casing. Ignore column 3 (transliteration). | The corpus is already normalised (the letters ሐ ኀ ሠ ዐ ፀ do not occur); Ge'ez script has no case. | not applicable |

Resulting corpus (preliminary): 1,064 articles; 7,985 sentences; 204,008 tokens; every sentence ends with "።".

## 4. Order of operations

1. Read and decode the file (D1). Remove the duplicate article (D8).
2. For each title and each article body separately: correct control characters (D2), drop numeric
   lines (D3), retag punctuation-only tokens (D4), split attached punctuation (D5).
3. Segment into sentences at "።" (D9). An unusable token that ends with "።" also ends its sentence.
4. Remove every sentence that contains an unusable token (D6).
5. Split multi-word tokens (D7), then apply D4 and D5 to the resulting pieces.
6. Assign sentence identifiers. After the article-level split, write the train, validation and test files.

## 5. Known limitations

- D7 introduces label noise. About 1,900 of the 5,358 multi-word tokens carry a tag with a clitic
  suffix (NP, NUMP, NC and similar). Assigning that tag to every piece gives the tag to words to which
  it may not apply. The split also raises the frequency of N to N and NP to NP transitions.
- D6 removes 1.3% of the tokens. The removed sentences are longer than average (preliminary: 31.5
  tokens against a corpus mean of 24.9).
- D2: in five words the deleted U+0097 character may have replaced a letter, so the resulting forms may
  be misspelled. Deleting U+0091 restores the regular form ተገለጸ.
- The meaning of the tag suffixes P (attached preposition) and C (attached conjunction) is inferred from
  tag names and examples and has not been verified against official WIC documentation.
- The measured raw corpus size (200,561 tokens) differs from the approximate figure in the assignment
  (about 210,000). Measured values are used throughout.

## 6. Open items

- Obtain the official WIC tagset description for the report and for the GPAC annotation guidelines.
- Replace the preliminary counts with the values in results/statistics/preprocessing_log.csv.
- Obtain group confirmation of D6 and D7.