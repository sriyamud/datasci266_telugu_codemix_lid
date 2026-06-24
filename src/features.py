"""Feature extraction for word-level LID."""

import re
from typing import List, Tuple, Optional
from matrix_lang import compute_frame, get_switch_depth_at_position

# Telugu phonotactic suffixes confirmed by EDA Section 5
TE_SUFFIXES = [
    "undi", "adu", "indi", "avadu", "unte", "anu", "ante",
    "ki", "lo", "ga", "ku", "ni", "tho", "vadu", "oka",
    "undi", "unna", "anna", "enti", "ela", "ayi", "undi",
]

TE_PREFIXES = ["aa", "ee", "ii", "oo", "uu", "ae"]


def char_ngrams(word: str, sizes=(1, 2, 3)):
    """Character n-gram feature dict for a single word."""
    feats = {}
    w = f"^{word.lower()}$"
    for n in sizes:
        for i in range(len(w) - n + 1):
            gram = w[i : i + n]
            feats[f"cng_{n}_{gram}"] = feats.get(f"cng_{n}_{gram}", 0) + 1
    return feats


def phonotactic_features(word: str):
    """Binary Telugu phonotactic pattern features."""
    w = word.lower()
    feats = {}
    for suf in TE_SUFFIXES:
        feats[f"suf_{suf}"] = int(w.endswith(suf))
    for pre in TE_PREFIXES:
        feats[f"pre_{pre}"] = int(w.startswith(pre))
    feats["has_double_vowel"] = int(bool(re.search(r"[aeiou]{2}", w)))
    feats["has_garu_form"] = int(w.endswith("garu") or w.endswith("ru"))
    feats["vowel_ratio"] = sum(1 for c in w if c in "aeiouAEIOU") / max(len(w), 1)
    return feats


def word_shape(word: str):
    """Coarse word shape features."""
    feats = {}
    feats["is_upper"] = int(word.isupper())
    feats["is_title"] = int(word.istitle())
    feats["has_digit"] = int(any(c.isdigit() for c in word))
    feats["has_at"] = int(word.startswith("@"))
    feats["has_hash"] = int(word.startswith("#"))
    feats["is_url"] = int(word.startswith("http"))
    feats["is_emoji"] = int(_is_emoji(word))
    feats["is_punct"] = int(all(not c.isalnum() for c in word) and not _is_emoji(word))
    feats["word_len"] = len(word)
    feats["word_len_bucket"] = min(len(word) // 3, 5)
    return feats


def _is_emoji(word: str) -> bool:
    return any(ord(c) > 127 for c in word) and not any(c.isalpha() for c in word)


def context_features(sentence: List[Tuple[str, str]], idx: int):
    """Neighbouring word features at position idx."""
    feats = {}
    words = [w for w, _ in sentence]
    n = len(words)

    for offset, name in [(-1, "prev"), (1, "next")]:
        j = idx + offset
        if 0 <= j < n:
            nw = words[j].lower()
            feats[f"{name}_word"] = nw
            feats[f"{name}_len"] = len(nw)
            feats[f"{name}_is_upper"] = int(words[j].isupper())
        else:
            feats[f"{name}_word"] = "<BOS>" if offset == -1 else "<EOS>"
            feats[f"{name}_len"] = 0
            feats[f"{name}_is_upper"] = 0

    feats["position"] = idx
    feats["rel_position"] = idx / max(n - 1, 1)
    feats["position_third"] = idx * 3 // max(n, 1)
    feats["is_first"] = int(idx == 0)
    feats["is_last"] = int(idx == n - 1)
    return feats


def matrix_lang_features(frame):
    """Sentence-level matrix language frame features (same for all tokens in sentence)."""
    feats = {}
    feats["en_ratio"] = frame.en_ratio
    feats["te_ratio"] = frame.te_ratio
    feats["switch_count"] = frame.switch_count
    feats["is_mixed"] = int(frame.is_mixed)
    feats["matrix_EN"] = int(frame.matrix_lang == "EN-dominant")
    feats["matrix_TE"] = int(frame.matrix_lang == "TE-dominant")
    feats["matrix_balanced"] = int(frame.matrix_lang == "balanced")
    return feats


def extract_word_features(
    sentence: List[Tuple[str, str]],
    idx: int,
    ngram_sizes=(1, 2, 3),
    use_phonotactic=True,
    use_matrix=True,
    use_context=True,
):
    """Full feature dict for token at position idx in sentence."""
    word = sentence[idx][0]
    feats = {}
    feats.update(char_ngrams(word, sizes=ngram_sizes))
    feats.update(word_shape(word))
    if use_phonotactic:
        feats.update(phonotactic_features(word))
    if use_context:
        feats.update(context_features(sentence, idx))
    if use_matrix:
        frame = compute_frame(sentence)
        feats.update(matrix_lang_features(frame))
        feats["switch_depth"] = get_switch_depth_at_position(frame, idx)
    return feats


def extract_nb_features(sentence: List[Tuple[str, str]], idx: int):
    """Minimal feature set for Naive Bayes — char n-grams only."""
    word = sentence[idx][0]
    return char_ngrams(word, sizes=(1, 2, 3))


def sentences_to_feature_matrix(sentences, extractor_fn):
    """Return (X_dicts, y_labels) for sklearn DictVectorizer."""
    X, y = [], []
    for sent in sentences:
        for i, (word, tag) in enumerate(sent):
            X.append(extractor_fn(sent, i))
            y.append(tag)
    return X, y
