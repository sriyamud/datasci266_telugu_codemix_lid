"""Standardized evaluation module for all LID models."""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)

LABELS = ["EN", "TE", "NE", "UNIV"]
RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def _ensure_dirs():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


def per_class_metrics(y_true, y_pred, labels=LABELS):
    report = {}
    for label in labels:
        yt = [1 if y == label else 0 for y in y_true]
        yp = [1 if y == label else 0 for y in y_pred]
        report[label] = {
            "precision": round(precision_score(yt, yp, zero_division=0), 4),
            "recall":    round(recall_score(yt, yp, zero_division=0), 4),
            "f1":        round(f1_score(yt, yp, zero_division=0), 4),
            "support":   int(sum(yt)),
        }
    return report


def plot_confusion_matrix(y_true, y_pred, title, save_path, labels=LABELS):
    _ensure_dirs()
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate(
    y_true: List[str],
    y_pred: List[str],
    model_name: str,
    subcorpus_labels: Optional[List[str]] = None,
    frame_violation_mask: Optional[List[bool]] = None,
    save_json: bool = True,
    plot: bool = True,
) -> Dict:
    """Full evaluation returning a results dict and optionally saving to disk."""
    _ensure_dirs()

    results = {
        "model": model_name,
        "overall": {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0), 4),
        },
        "per_class": per_class_metrics(y_true, y_pred),
    }

    # Stratified by sub-corpus
    if subcorpus_labels is not None:
        for corpus in ("twitter", "blog"):
            mask = [l == corpus for l in subcorpus_labels]
            yt = [y for y, m in zip(y_true, mask) if m]
            yp = [y for y, m in zip(y_pred, mask) if m]
            if yt:
                results[f"{corpus}_accuracy"] = round(accuracy_score(yt, yp), 4)
                results[f"{corpus}_macro_f1"] = round(
                    f1_score(yt, yp, average="macro", labels=LABELS, zero_division=0), 4
                )

    # Frame-violation breakdown
    if frame_violation_mask is not None:
        viol_yt = [y for y, v in zip(y_true, frame_violation_mask) if v]
        viol_yp = [y for y, v in zip(y_pred, frame_violation_mask) if v]
        conf_yt = [y for y, v in zip(y_true, frame_violation_mask) if not v]
        conf_yp = [y for y, v in zip(y_pred, frame_violation_mask) if not v]
        results["frame_violation"] = {
            "n_violations": int(sum(frame_violation_mask)),
            "violation_accuracy": round(accuracy_score(viol_yt, viol_yp), 4) if viol_yt else None,
            "violation_macro_f1": round(
                f1_score(viol_yt, viol_yp, average="macro", labels=LABELS, zero_division=0), 4
            ) if viol_yt else None,
            "conforming_accuracy": round(accuracy_score(conf_yt, conf_yp), 4) if conf_yt else None,
            "conforming_macro_f1": round(
                f1_score(conf_yt, conf_yp, average="macro", labels=LABELS, zero_division=0), 4
            ) if conf_yt else None,
        }

    if plot:
        safe_name = model_name.lower().replace(" ", "_")
        plot_confusion_matrix(
            y_true, y_pred,
            title=f"Confusion Matrix — {model_name}",
            save_path=FIGURES_DIR / f"cm_{safe_name}.png",
        )

    if save_json:
        out_path = RESULTS_DIR / "baseline_results.json"
        existing = {}
        if out_path.exists():
            with open(out_path) as f:
                existing = json.load(f)
        existing[model_name] = results
        with open(out_path, "w") as f:
            json.dump(existing, f, indent=2)

    return results


def print_results(results: Dict):
    print(f"\n{'='*55}")
    print(f"  Model: {results['model']}")
    print(f"{'='*55}")
    o = results["overall"]
    print(f"  Accuracy : {o['accuracy']:.4f}")
    print(f"  Macro-F1 : {o['macro_f1']:.4f}")
    print(f"\n  Per-class F1:")
    for label, m in results["per_class"].items():
        print(f"    {label:6s}  P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  (n={m['support']})")
    for corpus in ("twitter", "blog"):
        k = f"{corpus}_macro_f1"
        if k in results:
            print(f"\n  {corpus.title()} macro-F1 : {results[k]:.4f}  acc={results[f'{corpus}_accuracy']:.4f}")
    if "frame_violation" in results:
        fv = results["frame_violation"]
        print(f"\n  Frame violations ({fv['n_violations']} tokens):")
        print(f"    Violating   acc={fv['violation_accuracy']}  F1={fv['violation_macro_f1']}")
        print(f"    Conforming  acc={fv['conforming_accuracy']}  F1={fv['conforming_macro_f1']}")
    print()
