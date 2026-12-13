# HMM Model Decisions
The values of alpha and k are chosen on the validation subset (Task 2c) and recorded in section 4.

## 1. Model

The tagger is a supervised first-order hidden Markov model. The states are the 31 WIC tags, the observations
are words, and the parameters are the initial probabilities pi, the transition matrix A and the emission
matrix B. All counts come from the training subset only (`data/processed/train.json`).

## 2. Decisions

| ID | Topic | Decision | Rationale |
|----|-------|----------|-----------|
| M1 | Vocabulary V | V contains the training words that occur more than k times (k is 1 or 2). `<UNK>` is not an element of V; the term +1 in \|V\|+1 stands for it. The tokens of removed words are counted as `<UNK>` and keep their tags. | Every emission row sums to 1, and the model learns which tags unknown words take. |
| M2 | Smoothing of pi | pi(t) = (C_start(t) + alpha) / (N_sentences + alpha * \|T\|) | The assignment requires smoothing of pi but gives no formula. This is the add-alpha form used for A (our interpretation). |
| M3 | Transitions | Counted inside sentences only. C(t', .) counts t' only where it has a successor. There is no end-of-sentence state. | Assignment section 4, Task 2B and Task 3 (Viterbi terminates at the best final tag). |
| M4 | Tag order | Alphabetical. The order is saved once and used by every matrix. | One order prevents index errors between files. |
| M5 | Model files | `tagset.json`, `vocabulary.json`, `pi.npy`, `A.npy`, `B.npy`, `model_config.json` in `models/`; readable tables in `results/parameters/`. | The tagger loads the model without retraining (Task 4). `.npy` files contain no timestamp, so identical parameters give identical files. |
| M6 | Choice of alpha and k | Grid: alpha in {1, 0.1, 0.01, 0.001} and k in {1, 2}. The combination with the highest validation token accuracy wins; ties go to the smaller k, then the larger alpha. The rule was fixed before any result was seen. | Technical rule 4: settings are chosen on validation data only. |
| M7 | Unknown-word classes | Not part of the baseline model. A possible extension (digits, suffixes), to be chosen on validation. | Optional in the assignment (Task 2E). |

## 3. Formulas

```
pi(t)       = (C_start(t) + alpha) / (N_sentences + alpha * |T|)
A(t' -> t)  = (C(t', t) + alpha) / (C(t', .) + alpha * |T|)
B(t, w)     = (C(t, w) + alpha) / (C(t) + alpha * (|V| + 1))
```

C(t) counts every token with tag t, including the tokens whose word was replaced by `<UNK>`.

## 4. Settings chosen on the validation subset

Validation token accuracy of the eight combinations of the grid (Viterbi decoding of the 20,197 tokens of the
validation subset):

| k | alpha | Vocabulary size | Accuracy (%) | Known words (%) | Unknown words (%) |
|---|-------|-----------------|--------------|-----------------|-------------------|
| 1 | 1     | 12,213 | 76.65 | 85.03 | 32.38 |
| 1 | 0.1   | 12,213 | 79.57 | 88.40 | 32.91 |
| 1 | 0.01  | 12,213 | 79.77 | 88.68 | 32.75 |
| 1 | 0.001 | 12,213 | **79.78** | 88.65 | 32.94 |
| 2 | 1     | 7,996  | 75.84 | 86.52 | 31.49 |
| 2 | 0.1   | 7,996  | 78.01 | 88.89 | 32.84 |
| 2 | 0.01  | 7,996  | 78.18 | 88.99 | 33.30 |
| 2 | 0.001 | 7,996  | 78.15 | 88.99 | 33.12 |

Selected by rule M6: k = 1 and alpha = 0.001 (16,114 of 20,197 tokens correct). The final model in `models/`
is trained with these values. The test subset was not used.

Observations:

- alpha = 1 gives the lowest accuracy for both values of k.
- From alpha = 0.1 to alpha = 0.001 the accuracy changes by at most 0.21 percentage points. The selected
  value exceeds alpha = 0.01 by two tokens (16,114 against 16,112).
- k = 1 gives a higher accuracy than k = 2 for every alpha.
- The accuracy on words mapped to `<UNK>` lies between 31.5% and 33.3% in all combinations.
- The selected alpha is the smallest value of the grid. The grid was not extended.

The table is stored in `results/parameters/smoothing_experiments.csv` and plotted in
`results/figures/smoothing_validation.png`.

## 5. Checks

`src/estimate_hmm.py` verifies that the counts add up to the training set (starts = sentences, transitions =
tokens - sentences, emissions = tokens) and that pi and every row of A and B sum to 1 with all probabilities
positive. `tests/test_estimation.py` compares the estimates with values computed by hand on a two-sentence corpus.