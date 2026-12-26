# Collocation Distance Analysis

Computes word-pair collocation distance statistics on Jack London's *The Call of the Wild* and tests significance against a random word-pair baseline.

## Features

- Downloads *The Call of the Wild* from Project Gutenberg at runtime
- Removes Gutenberg header/footer
- POS-tags, tokenizes, and lemmatizes text
- Extracts noun-noun and adjective-noun pairs
- Computes mean absolute distance between occurrences and p-values using Welch's t-test
- Reports top-20 overall collocations and top-20 collocations involving `dog`

## Run

```bash
pip install -r requirements.txt
python collocation_analysis.py