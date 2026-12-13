# Amharic POS Tagger with HMM and Viterbi

NLP Assignment-2 

A supervised first-order HMM part-of-speech tagger for Amharic,
trained on the annotated WIC corpus, decoded with a Viterbi algorithm written from scratch,
and applied to the unannotated GPAC corpus.

## Status
Task 0 (setup) and Task 1 (preprocessing and split) are complete. Task 2 is next.

## Requirements
Python 3.12 recommended (the version the project was built and tested with).

## Setup
Create and activate a virtual environment.

Linux / macOS:

    python3 -m venv .venv
    source .venv/bin/activate

Windows (PowerShell):

    py -m venv .venv
    .venv\Scripts\Activate.ps1

Windows (cmd):

    py -m venv .venv
    .venv\Scripts\activate.bat

Then, on every system:

    pip install -r requirements.txt
    python -c "import numpy, pandas, matplotlib, seaborn, sklearn; print('ok')"

Windows notes:
- If PowerShell refuses to run the activation script, run this once:
  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
- To show Amharic text correctly in the terminal, use Windows Terminal and run
  $env:PYTHONUTF8=1 before running Python.

## Data
- data/raw/wic.vert.gz is included in the repository.
- data/raw/gpac/GPAC.txt is about 1 GB and is NOT in the repository. See docs/data_sources.md
  for how to download it and verify it.

## Project layout
- src/       source code
- tests/     automated checks
- data/      raw, inspected, processed and annotated data
- models/    saved HMM parameters
- results/   statistics, parameters, evaluation, GPAC output, figures
- docs/      notes, worked example, report

## How to run
    python src/preprocess.py      # clean the raw corpus -> data/processed/all_sentences.json
    python src/split_data.py      # article-level split -> train, validation and test files
    python -m unittest discover -s tests -v
    python src/tune.py --save-final    # choose alpha and k on validation, train and save the model in models/
    python src/tagger.py "ተማሪዎች በትምህርት ቤት ውስጥ ያነባሉ።"      # tag a sentence with the saved model
    python src/tagger.py --file data/demo/demo_sentences.txt --csv results/evaluation/inference_examples.csv
    python src/tagger.py                # interactive mode

## Team
To be filled in.