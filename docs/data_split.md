# Data Split and Corpus Statistics

Document status: split parameters approved by Anansi on 2026-12-12; group confirmation pending.
Counts: produced by `src/split_data.py` and stored in `results/statistics/corpus_summary.csv` and
`results/statistics/tag_inventory.csv`.

## 1. Method

The preprocessed corpus (`data/processed/all_sentences.json`) is split by article, as required by
section 3.2 of the assignment specification. A whole article, with its title and body, belongs to exactly
one subset, so no article contributes to more than one subset.

1. The article identifiers are sorted, so that the result does not depend on the order of the file.
2. The sorted list is shuffled once with `random.Random(42)`.
3. The first 80% of the list is the training subset, the next 10% the validation subset, and the remaining
   articles the test subset.

## 2. Parameters

| Parameter | Value |
|---|---|
| Random seed | 42 |
| Articles | 1,064 |
| Training articles | 851 (round of 0.8 x 1,064) |
| Validation articles | 106 (round of 0.1 x 1,064) |
| Test articles | 107 (the remaining articles) |

## 3. Rules observed

- The seed is fixed before any model is built and is not changed afterwards. The split is never repeated
  with another seed, whatever its consequences, because that would let the test set influence a design
  decision (technical rule 4).
- The test subset is used once, for the final evaluation (Task 5).
- The validation subset is used to choose the smoothing value alpha and the rare-word threshold k.
- The split is not stratified by source prefix.
- Sentence identifiers are not renumbered; they are unique across all subsets.

## 3a. Resulting split

| Measure | Overall | Train | Validation | Test |
|---|---|---|---|---|
| Articles | 1,064 | 851 | 106 | 107 |
| Sentences | 7,986 | 6,392 | 780 | 814 |
| Tokens | 204,045 | 163,359 | 20,197 | 20,489 |
| Word types | 32,280 | 28,222 | 6,935 | 7,255 |
| Tags | 31 | 31 | 28 | 30 |
| Share of tokens (%) | 100.0 | 80.1 | 9.9 | 10.0 |
| Mean sentence length | 25.6 | 25.6 | 25.9 | 25.2 |
| Tokens unseen in train (%) | - | - | 11.1 | 12.1 |

The share of tokens unseen in training is measured before any rare-word threshold. Replacing training words
of frequency k or less by `<UNK>` (Task 2) removes those words from the vocabulary and raises the rate.

## 4. Tag coverage

All 31 tags occur in the training subset. Three tags are absent from the validation subset (INT, NUMC,
PREPC) and one from the test subset (INT).

| Tag | Overall | Train | Validation | Test |
|---|---|---|---|---|
| INT | 2 | 2 | 0 | 0 |
| PREPC | 5 | 4 | 0 | 1 |
| NUMC | 28 | 26 | 0 | 2 |

Consequences for the evaluation (Task 5): per-tag precision, recall and F1 are computed with an explicit
list of tags so that absent tags do not break the report, and averages over tags (macro F1) must state which
tags are included. Scores for the rarest tags rest on very few tokens and are noisy.

## 5. Source mix (observation)

Number of articles per source prefix (train / validation / test): tah 154/22/15; tik 140/16/18; hed 134/16/14;
meg 121/14/25; tir 97/15/14; mes 101/11/12; yeka 90/12/6; mia 14/0/3. The prefix mia has no validation article.
The assignment of every article is listed in `data/processed/article_split.csv`.

## 6. Files

- `data/processed/train.json`, `validation.json`, `test.json`: sentences with article id, part (title or body),
  words and tags.
- `data/processed/train.tsv`, `validation.tsv`, `test.tsv`: the same tokens as `sentence_id`, `word`, `tag`.
- `data/processed/article_split.csv` and `data/processed/split_info.json`: the assignment and the parameters.
- `results/statistics/corpus_summary.csv`, `results/statistics/tag_inventory.csv` and
  `results/figures/tag_distribution.png`.

## 7. Reproduction

`python src/split_data.py` regenerates all of these files. Two runs produce identical files.
SHA-256 of the sentence files:

- `train.json`: `ece7ec796541002f8547bbc4b4cbc2ef09b89730642d6366a6b72ec62d300ca6`
- `validation.json`: `09f75733c27e7f4bd62c11291fe589033e2566d44e1826eb48a13928837a6cea`
- `test.json`: `17ab80a7f48b3c8cc918c571b960cf2aff7228b647db4b7b8cfa4d3cfb4ea29f`