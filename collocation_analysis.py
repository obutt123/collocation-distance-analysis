"""Collocation distance analysis and significance testing on The Call of the Wild."""

import random
import re
from collections import defaultdict

import nltk
import numpy as np
import requests
from nltk import pos_tag, sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from scipy.stats import ttest_ind

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


def strip_header_footer(text):
    start_patterns = [
        "*** START OF THIS PROJECT GUTENBERG EBOOK",
        "***START OF THIS PROJECT GUTENBERG EBOOK",
        "The Project Gutenberg eBook",
    ]
    end_patterns = [
        "*** END OF THIS PROJECT GUTENBERG EBOOK",
        "***END OF THIS PROJECT GUTENBERG EBOOK",
        "End of the Project Gutenberg eBook",
    ]
    start_idx = -1
    for pattern in start_patterns:
        start_idx = text.find(pattern)
        if start_idx != -1:
            start_idx = text.find("\n", start_idx)
            break
    end_idx = -1
    for pattern in end_patterns:
        end_idx = text.find(pattern)
        if end_idx != -1:
            break
    if start_idx != -1:
        text = text[start_idx:]
    if end_idx != -1:
        text = text[:end_idx]
    return text.strip()


def wn_pos(tag):
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("N"):
        return "n"
    if tag.startswith("R"):
        return "r"
    return None


def tokenize_lemmatize(text):
    lem = WordNetLemmatizer()
    tokens, tags = [], []
    for sent in sent_tokenize(text):
        words = [w for w in word_tokenize(sent) if re.search(r"[A-Za-z]", w)]
        if words:
            for w, t in pos_tag(words):
                p = wn_pos(t)
                lemma = lem.lemmatize(w.lower(), p) if p else lem.lemmatize(w.lower())
                tokens.append(lemma)
                tags.append(t)
    return tokens, tags


def download_call_of_wild():
    urls = [
        "https://www.gutenberg.org/files/215/215-0.txt",
        "https://www.gutenberg.org/files/215/215.txt",
    ]
    for u in urls:
        try:
            r = requests.get(u, timeout=15)
            if r.status_code == 200 and len(r.text) > 5000:
                return strip_header_footer(r.text)
        except Exception:
            continue
    raise RuntimeError("Could not download text.")


def collocations(tokens, tags):
    positions = defaultdict(list)
    for i in range(len(tokens) - 1):
        t1, t2 = tags[i], tags[i + 1]
        if (t1.startswith("NN") and t2.startswith("NN")) or (
            t1.startswith("JJ") and t2.startswith("NN")
        ):
            positions[(tokens[i], tokens[i + 1])].append(i)

    dists = {}
    for pair, poslist in positions.items():
        if len(poslist) > 1:
            gaps = [abs(poslist[j + 1] - poslist[j]) for j in range(len(poslist) - 1)]
            if gaps:
                dists[pair] = float(np.mean(gaps))
    return dists


def random_pair_dist(tokens, n=5000):
    dists = []
    for _ in range(n):
        i, j = random.sample(range(len(tokens)), 2)
        dists.append(abs(i - j))
    return dists


def analyze_collocations(tokens, tags, target_word=None, top_k=20):
    distmap = collocations(tokens, tags)
    rand_dists = random_pair_dist(tokens)
    results = []
    for pair, md in distmap.items():
        if target_word and target_word not in pair:
            continue
        _, p = ttest_ind([md], rand_dists, equal_var=False)
        results.append((pair, md, p))
    return sorted(results, key=lambda x: x[1])[:top_k]


if __name__ == "__main__":
    print("Downloading The Call of the Wild...")
    text = download_call_of_wild()
    tokens, tags = tokenize_lemmatize(text)
    print(f"Tokens: {len(tokens)}")

    print("\nTop 20 overall collocations (smallest mean distance):")
    for i, (pair, md, p) in enumerate(analyze_collocations(tokens, tags), 1):
        print(f"{i:2d}. {pair[0]:15} {pair[1]:15} mean_dist={md:6.1f} p={p:.4f}")

    print("\nTop 20 collocations for 'dog':")
    for i, (pair, md, p) in enumerate(analyze_collocations(tokens, tags, "dog"), 1):
        print(f"{i:2d}. {pair[0]:15} {pair[1]:15} mean_dist={md:6.1f} p={p:.4f}")