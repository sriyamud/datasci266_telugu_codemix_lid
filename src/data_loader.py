"""Load CMTET-LID corpus files into sentence lists."""

import os
from pathlib import Path

DATA_ROOT = Path(__file__).parent.parent / "data"

SPLITS = {
    "twitter_train": DATA_ROOT / "Twitter Dataset" / "train_data.txt",
    "twitter_test":  DATA_ROOT / "Twitter Dataset" / "test_data.txt",
    "blog_train":    DATA_ROOT / "Blog Dataset"    / "train_data.txt",
    "blog_test":     DATA_ROOT / "Blog Dataset"    / "test_data.txt",
}


def load_file(path):
    """Return list of sentences; each sentence is a list of (word, tag) tuples.
    Tags are normalised to uppercase (EN, TE, NE, UNIV).
    """
    sentences, current = [], []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip():
                if current:
                    sentences.append(current)
                    current = []
            else:
                parts = line.split()
                if len(parts) >= 2:
                    word, tag = parts[0], parts[1].upper()
                    current.append((word, tag))
                elif len(parts) == 1:
                    # bare token with no tag — skip
                    pass
    if current:
        sentences.append(current)
    return sentences


def load_split(name):
    """Load a named split: 'twitter_train', 'twitter_test', 'blog_train', 'blog_test'."""
    return load_file(SPLITS[name])


def load_corpus(subcorpus="twitter", splits=("train", "test")):
    """Return combined sentences for a sub-corpus across requested splits."""
    sents = []
    for split in splits:
        sents.extend(load_split(f"{subcorpus}_{split}"))
    return sents


def load_all():
    """Return dict mapping split name -> sentences."""
    return {name: load_file(path) for name, path in SPLITS.items()}


def flat_tokens(sentences):
    """Flatten sentences to (word, tag) list."""
    return [tok for sent in sentences for tok in sent]
