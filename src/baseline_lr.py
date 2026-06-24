"""Logistic Regression with full feature set including matrix-language features."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer

import data_loader as dl
import matrix_lang as ml
import features as fe
import evaluate as ev


def build_dataset(sentences, corpus_label):
    X_dicts, y, corpus_labels, fv_mask = [], [], [], []
    frames = ml.compute_frames(sentences)
    for sent, frame in zip(sentences, frames):
        viol = ml.frame_violation_mask(sent, frame)
        for i, (word, tag) in enumerate(sent):
            X_dicts.append(
                fe.extract_word_features(
                    sent, i,
                    ngram_sizes=(1, 2, 3),
                    use_phonotactic=True,
                    use_matrix=True,
                    use_context=True,
                )
            )
            y.append(tag)
            corpus_labels.append(corpus_label)
            fv_mask.append(viol[i])
    return X_dicts, y, corpus_labels, fv_mask


def main():
    print("Loading data...")
    tw_train = dl.load_split("twitter_train")
    tw_test  = dl.load_split("twitter_test")
    bl_train = dl.load_split("blog_train")
    bl_test  = dl.load_split("blog_test")

    print("Extracting features (this may take ~2 min for full feature set)...")
    X_tr_d, y_tr, corp_tr, fv_tr = [], [], [], []
    for sents, lbl in [(tw_train, "twitter"), (bl_train, "blog")]:
        Xd, yl, cl, fv = build_dataset(sents, lbl)
        X_tr_d += Xd; y_tr += yl; corp_tr += cl; fv_tr += fv

    X_te_d, y_te, corp_te, fv_te = [], [], [], []
    for sents, lbl in [(tw_test, "twitter"), (bl_test, "blog")]:
        Xd, yl, cl, fv = build_dataset(sents, lbl)
        X_te_d += Xd; y_te += yl; corp_te += cl; fv_te += fv

    vec = DictVectorizer(sparse=True)
    X_tr = vec.fit_transform(X_tr_d)
    X_te = vec.transform(X_te_d)

    print(f"Feature matrix: {X_tr.shape[0]} train tokens, {X_tr.shape[1]} features")

    model = LogisticRegression(
        C=1.0,
        max_iter=1000,
        solver="saga",
        class_weight="balanced",
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X_tr, y_tr)

    y_pred = model.predict(X_te)

    results = ev.evaluate(
        y_te, y_pred,
        model_name="Logistic Regression (full features)",
        subcorpus_labels=corp_te,
        frame_violation_mask=fv_te,
    )
    ev.print_results(results)
    return model, vec, results


if __name__ == "__main__":
    main()
