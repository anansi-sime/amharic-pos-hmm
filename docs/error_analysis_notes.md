# Error Analysis Notes (working file for Task 7)

Observations collected during development, each with its source.

- Smoothing (cause 7): alpha = 1 lowers validation accuracy by about 3 points against alpha = 0.1
  (`results/parameters/smoothing_experiments.csv`).
- Unknown words (cause 2): accuracy on words mapped to `<UNK>` is 31.5% to 33.3% for every alpha and k.
  Unknown nouns before verbs are often tagged VP (`results/evaluation/inference_examples.csv`, sentences 2 to 4).
- Annotation inconsistency (cause 1): the word ተጠቃሚ is ADJ in the title and N in the body of the first article.
- Tokenisation (cause 6): multi-word tokens were split and their tag copied to every piece
  (`docs/preprocessing_decisions.md`, D7; 1,935 of 5,360 tokens carry a clitic-suffix tag).
- Rare tags (cause 4): INT (2 tokens), PREPC (5) and NUMC (28) are absent from validation or test
  (`docs/data_split.md`, section 4).
- Orthography (causes 3 and 6): WIC spells "book" with the letter ሀ and "thousand" as ሺ; text written with
  ሐ or ሺህ gives unknown words (`results/evaluation/inference_examples.csv`, sentences 2 and 6).
- First-order limit (cause 5): to be illustrated with a sentence from the test errors.