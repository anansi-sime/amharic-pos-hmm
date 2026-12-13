# Viterbi Worked Example

This document traces the Viterbi algorithm on one real sentence of the WIC corpus. It is produced by `src/viterbi_demo.py` from the saved model in `models/` and contains no hand-typed numbers.

## 1. Sentence and model

- Sentence 1136, body of article `tik06a1.htm` (training subset): የተሾሙት የሚከተሉት ናቸው ።
- Gold tags (for reference): VREL VREL AUX PUNC
- Word(s) not in the vocabulary, mapped to `<UNK>`: የሚከተሉት
- Model: 31 tags, k = 1, alpha = 0.001.
- All logarithms are natural logarithms. Numbers are rounded to 3 decimals (probabilities to 4 significant digits); the program computes with full precision, so a recomputation from the rounded values can differ by 0.001.

## 2. Tags shown

The model has 31 tags. At every position the tables show the 3 tags with the highest score V and, in addition, every tag to which a shown tag points back. Consequently the best predecessor of every shown tag is itself shown, and every number below is exactly the value computed with all 31 tags.

| Position | Word | Shown tags |
|---|---|---|
| 1 | የተሾሙት | PRONPC, VP, VREL |
| 2 | የሚከተሉት (UNK) | N, NP, V, VP |
| 3 | ናቸው | AUX, N, V |
| 4 | ። | AUX, NUMOR, PUNC |

## 3. Initialisation

V_1(t) = log pi(t) + log B(t, w_1)

Word w_1 = የተሾሙት.

| Tag t | pi(t) | log pi(t) | B(t, w_1) | log B(t, w_1) | V_1(t) |
|---|---|---|---|---|---|
| PRONPC | 0.004537 | -5.395 | 1.385e-05 | -11.187 | -16.583 |
| VP | 0.01971 | -3.927 | 8.246e-05 | -9.403 | -13.330 |
| VREL | 0.004224 | -5.467 | 0.0006763 | -7.299 | -12.766 |

## 4. Recursion

V_i(t) = max over t' of [ V_(i-1)(t') + log A(t' -> t) ] + log B(t, w_i). The table of each step lists the candidates V_(i-1)(t') + log A(t' -> t) (rows t', columns t); the largest candidate of every column is in bold and its row is the backpointer.

### Step 2: word w_2 = `<UNK>`

| t' \ t | N | NP | V | VP |
|---|---|---|---|---|
| PRONPC (V = -16.583) | -17.459 | -17.682 | -20.677 | -19.984 |
| VP (V = -13.330) | -14.494 | -15.054 | **-15.405** | -15.958 |
| VREL (V = -12.766) | **-13.631** | **-14.298** | -16.029 | **-15.869** |
| max | -13.631 | -14.298 | -15.405 | -15.869 |
| backpointer | VREL | VREL | VP | VREL |
| log B(t, w_2) | -2.740 | -2.159 | -2.286 | -1.604 |
| **V_2(t)** | **-16.371** | **-16.457** | **-17.691** | **-17.473** |

Values of A used (probability, then log):

| t' \ t | N | NP | V | VP |
|---|---|---|---|---|
| PRONPC | 0.4165 (-0.876) | 0.3332 (-1.099) | 0.01667 (-4.094) | 0.03333 (-3.401) |
| VP | 0.3123 (-1.164) | 0.1784 (-1.724) | 0.1255 (-2.075) | 0.07224 (-2.628) |
| VREL | 0.4209 (-0.865) | 0.2161 (-1.532) | 0.03828 (-3.263) | 0.04488 (-3.104) |

Values of B used: B(N, `<UNK>`) = 0.06457 (log -2.740), B(NP, `<UNK>`) = 0.1154 (log -2.159), B(V, `<UNK>`) = 0.1017 (log -2.286), B(VP, `<UNK>`) = 0.2012 (log -1.604).

### Step 3: word w_3 = ናቸው

| t' \ t | AUX | N | V |
|---|---|---|---|
| N (V = -16.371) | -22.116 | -17.523 | **-18.820** |
| NP (V = -16.457) | -22.405 | **-17.113** | -20.042 |
| V (V = -17.691) | **-21.805** | -20.732 | -20.865 |
| VP (V = -17.473) | -22.001 | -18.637 | -19.549 |
| max | -21.805 | -17.113 | -18.820 |
| backpointer | V | NP | N |
| log B(t, w_3) | -2.604 | -10.975 | -5.738 |
| **V_3(t)** | **-24.410** | **-28.089** | **-24.558** |

Values of A used (probability, then log):

| t' \ t | AUX | N | V |
|---|---|---|---|
| N | 0.003199 (-5.745) | 0.3161 (-1.152) | 0.08636 (-2.449) |
| NP | 0.002609 (-5.949) | 0.5186 (-0.657) | 0.02772 (-3.586) |
| V | 0.01633 (-4.115) | 0.04779 (-3.041) | 0.04184 (-3.174) |
| VP | 0.0108 (-4.528) | 0.3123 (-1.164) | 0.1255 (-2.075) |

Values of B used: B(AUX, ናቸው) = 0.07396 (log -2.604), B(N, ናቸው) = 1.712e-05 (log -10.975), B(V, ናቸው) = 0.003222 (log -5.738).

### Step 4: word w_4 = ።

| t' \ t | AUX | NUMOR | PUNC |
|---|---|---|---|
| AUX (V = -24.410) | -29.706 | **-30.399** | **-24.886** |
| N (V = -28.089) | -33.834 | -34.831 | -31.227 |
| V (V = -24.558) | **-28.673** | -33.759 | -24.988 |
| max | -28.673 | -30.399 | -24.886 |
| backpointer | V | AUX | AUX |
| log B(t, w_4) | -13.606 | -12.293 | -0.556 |
| **V_4(t)** | **-42.279** | **-42.693** | **-25.443** |

Values of A used (probability, then log):

| t' \ t | AUX | NUMOR | PUNC |
|---|---|---|---|
| AUX | 0.005007 (-5.297) | 0.002504 (-5.990) | 0.6208 (-0.477) |
| N | 0.003199 (-5.745) | 0.00118 (-6.742) | 0.04336 (-3.138) |
| V | 0.01633 (-4.115) | 0.0001009 (-9.201) | 0.6505 (-0.430) |

Values of B used: B(AUX, ።) = 1.233e-06 (log -13.606), B(NUMOR, ።) = 4.583e-06 (log -12.293), B(PUNC, ።) = 0.5734 (log -0.556).

## 5. Backpointer matrix

| Position (word) | AUX | N | NP | NUMOR | PUNC | V | VP |
|---|---|---|---|---|---|---|---|
| 2 (የሚከተሉት) | - | VREL | VREL | - | - | VP | VREL |
| 3 (ናቸው) | V | NP | - | - | - | N | - |
| 4 (።) | V | - | - | AUX | AUX | - | - |

## 6. Termination and backtracking

Termination: t*_4 = argmax over t of V_4(t) = **PUNC**, with V_4 = -25.443.

Backtracking: t*_4 = PUNC; t*_3 = bp_4(PUNC) = AUX; t*_2 = bp_3(AUX) = V; t*_1 = bp_2(V) = VP.

Output tag sequence:

| Position | Word | Predicted tag | Gold tag |
|---|---|---|---|
| 1 | የተሾሙት | **VP** | VREL |
| 2 | የሚከተሉት | **V** | VREL |
| 3 | ናቸው | **AUX** | AUX |
| 4 | ። | **PUNC** | PUNC |

2 of the 4 predicted tags differ from the gold tags. The trace shows how the algorithm reaches its answer; it does not depend on whether the answer is correct.

Joint log probability of the sequence: log P(W, T) = -25.443, that is P(W, T) = 8.920e-12.

## 7. Check against the program

Decoding the sentence with all 31 tags (`Tagger.tag` in `src/viterbi.py`) gives VP V AUX PUNC, identical to the sequence traced above. The program's score (-25.442689) equals V_4(PUNC).

## 8. Recomputing cells by hand

Two cells of the tables, recomputed with a calculator from the rounded values above (the results can differ from the tables by 0.001):

- V_2(V) = V_1(VP) + log A(VP -> V) + log B(V, <UNK>) = -13.330 + (-2.075) + (-2.286) = -17.691
- V_4(PUNC) = V_3(AUX) + log A(AUX -> PUNC) + log B(PUNC, ።) = -24.410 + (-0.477) + (-0.556) = -25.443

## 9. Cost

This sentence has n = 4 words and the model has |T| = 31 tags. Each of the n - 1 recursion steps compares |T| x |T| = 961 pairs, so the time is O(n * |T|^2) (about 2,883 comparisons here). The matrices V and the backpointers store n x |T| values, so the memory is O(n * |T|).
