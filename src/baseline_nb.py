"""Naive Bayes baseline — character unigram frequency features only.

**Why unigrams, not bigrams?**

Both Telugu and English are written in the same Roman script in this corpus, so
script identity gives no signal at all — discrimination must come from statistical
character patterns. Bigrams capture character ordering (e.g. 'th', 'wh' for
English; 'nd', 'ga', 'ki' for Telugu romanization) and are already so
discriminative for this language pair that Multinomial NB with bigrams alone
reaches ~94% EN/TE accuracy (see partner baseline B2). Using bigrams here would
make this NB indistinguishable from a strong baseline and leave no room to
demonstrate improvement.

Character unigrams (raw letter frequencies, no ordering) are linguistically
motivated as a deliberate weak floor: Telugu phonology is predominantly open-
syllable (C(C)V), so romanized Telugu words have higher vowel density than
English words. Unigrams capture this vowel-consonant ratio signal but nothing
finer — they cannot see digraphs like 'th'/'wh' or Telugu morpheme boundaries
like '-un', '-di'. This makes the question the model answers precise: "Does
letter-frequency alone, without any ordering information, identify language?"
The answer (~74% macro-F1) shows it partially does, but ordering and morphology
are necessary — exactly what the Logistic Regression adds via bigrams, trigrams,
phonotactic suffixes, and matrix-language features.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction import DictVectorizer

import data_loader as dl
import matrix_lang as ml
import evaluate as ev


def _char_unigram_features(sent, idx):
    """Bare letter-frequency bag + 4 word-type binary flags. No ordering, no bigrams."""
    token = sent[idx][0]
    feats = {}
    for ch in token.lower():
        if ch.isalpha():
            feats[f"c_{ch}"] = feats.get(f"c_{ch}", 0) + 1
    feats["flag_handle"]  = int(token.startswith("@"))
    feats["flag_hashtag"] = int(token.startswith("#"))
    feats["flag_punct"]   = int(all(not c.isalnum() for c in token) and token.isascii())
    feats["flag_digit"]   = int(any(c.isdigit() for c in token))
    return feats


def build_dataset(sentences, corpus_label):
    """Flatten sentences to per-token (features, label, corpus, frame_violation) records."""
    x_dicts, y_labels, corpus_labels, fv_mask = [], [], [], []
    frames = ml.compute_frames(sentences)
    for sent, frame in zip(sentences, frames):
        viol = ml.frame_violation_mask(sent, frame)
        for i, (_, tag) in enumerate(sent):
            x_dicts.append(_char_unigram_features(sent, i))
            y_labels.append(tag)
            corpus_labels.append(corpus_label)
            fv_mask.append(viol[i])
    return x_dicts, y_labels, corpus_labels, fv_mask


def _collect_splits(split_pairs):
    """Load and concatenate multiple (sentences, corpus_label) pairs."""
    x_all, y_all, corp_all, fv_all = [], [], [], []
    for sents, lbl in split_pairs:
        x_d, y_d, c_d, f_d = build_dataset(sents, lbl)
        x_all += x_d
        y_all += y_d
        corp_all += c_d
        fv_all += f_d
    return x_all, y_all, corp_all, fv_all


def main():
    """Train char-unigram NB on combined train splits; evaluate on combined test splits."""
    print("Loading data...")
    tw_train = dl.load_split("twitter_train")
    tw_test  = dl.load_split("twitter_test")
    bl_train = dl.load_split("blog_train")
    bl_test  = dl.load_split("blog_test")

    print("Extracting features...")
    x_tr, y_tr, _, _ = _collect_splits([(tw_train, "twitter"), (bl_train, "blog")])
    x_te, y_te, corp_te, fv_te = _collect_splits([(tw_test, "twitter"), (bl_test, "blog")])

    vec = DictVectorizer(sparse=True)
    x_tr_csr = vec.fit_transform(x_tr)
    x_te_csr = vec.transform(x_te)

    model = MultinomialNB(alpha=1.0)
    model.fit(x_tr_csr, y_tr)
    y_pred = model.predict(x_te_csr)

    results = ev.evaluate(
        y_te, y_pred,
        model_name="Naive Bayes (char unigrams)",
        subcorpus_labels=corp_te,
        frame_violation_mask=fv_te,
    )
    ev.print_results(results)
    return model, vec, results


if __name__ == "__main__":
    main()
