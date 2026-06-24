# Phase 1 intro: `src/` and `baseline.ipynb`

**Read this file only.** It covers the project aim, every file in `src/`, dependency charts, notebook baselines **B0–B5**, the compare-tier model between baselines and BERT (`baseline_lr.py`), your notebook (`baseline.ipynb`), and a cell-by-cell walkthrough.

**Prerequisites:** Open `[baseline.ipynb](../src/baseline.ipynb)`. Select the **`telugu-codemix-lid`** kernel (project `.venv`). Setup cell raises a `RuntimeError` if the wrong Python is active.

**Related files:**

- `[data_loader.py](../src/data_loader.py)` — corpus parsing
- `[matrix_lang.py](../src/matrix_lang.py)` — sentence frame + violation mask
- `[../notebooks/eda.ipynb](../notebooks/eda.ipynb)` — full EDA (notebook fills two placeholders)
- `[../results/baseline_notebook.json](../results/baseline_notebook.json)` — saved metrics after a full run

---

## 0. Project aim

**Title:** *Matrix Language and Typing Mode in Code-Mixed Telugu-English: When Sentence Framing Predicts Keyboard Intent*

Roman-keyboard Telugu-English code-mixing has no script boundary: IMEs must infer language from linguistic structure, not alphabet. Myers-Scotton's Matrix Language Frame (MLF) says each sentence has a dominant matrix language; we test whether that frame acts like a default **typing mode** and whether prediction errors concentrate on **frame violations** (words whose EN/TE label disagrees with the inferred matrix).

Telugu-English bilinguals type both languages on one Roman keyboard with no script cue — IMEs that classify words in isolation miss the sentence-level matrix language. We ask: **does inferred matrix language predict a default typing mode, and do EN/TE errors cluster on frame-violating words?**


| Piece                                                       | What we do                                                                                                                                                                                                                                                                                                                        |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Data**                                                    | CMTET-LID — word-level EN/TE/NE/UNIV tags on code-mixed Twitter + Blog text                                                                                                                                                                                                                                                       |
| **Matrix frame**                                            | Infer dominant EN or TE per sentence from tag ratios; a **frame violation** = gold EN/TE label disagrees with that frame                                                                                                                                                                                                          |
| **Shared target**                                           | Predict **English vs Telugu** for each word                                                                                                                                                                                                                                                                                       |
| **Notebook baselines (B0–B5)**                              | **B0** — deterministic keyboard rule (no training) · **B1** — word unigram NB · **B2** — char n-gram Multinomial NB · **B3** — char n-gram Linear SVM · **B4** — HMM (word vocab) · **B5** — FastText supervised — all in `baseline.ipynb`                                                                                    |
| **Teammate baseline 4**                                     | **Naive Bayes** (`DictVectorizer` + `ComplementNB(alpha=0.5)`, 4-class EN/TE/NE/UNIV) in `baseline_nb.py` — distinct from notebook B2 (2-class MultinomialNB)                                                                                                                                                                  |
| **Compare-tier (between baseline and BERT)**                | `baseline_lr.py` — logistic regression with matrix + context features (not a baseline floor). Role: Can a real sklearn model beat those floors, especially on violations?                                                                                                                                                       |
| **Phase 2 (neural and not done yet, discussion needed !!)** | RF, k-NN, MLP, CRF, fine-tuned DistilBERT / MuRIL vs mBERT                                                                                                                                                                                                                                                                      |
| **Key metric**                                              | **Frame-violation error rate (= violation_accuracy)** — primary hypothesis test, stratified Twitter vs Blog                                                                                                                                                                                                                       |


On **CMTET-LID**, we infer matrix language from EN/TE ratios, classify switches by content vs function word (MLF morpheme distinction), and predict EN vs TE per word. **Notebook baselines B0–B5** bracket simple strategies: keyboard-stuck (B0), word identity (B1), char sklearn (B2–B3), sequence (B4), and word-level FastText (B5). `baseline_lr.py` sits between baselines and BERT — a stronger interpretable sklearn model with odds ratios, not counted as a baseline floor. The main hypothesis test is **accuracy on frame-violating tokens**, with Twitter vs Blog sub-corpora stratification. A Streamlit demo will visualize inferred matrix language and violations for typed input.

- Purpose of Primary hypothesis test: Does the model handle words that disagree with the sentence matrix?
- Purpose of Stratification (robustness check of above hypothesis): Do results hold on both sources, or only in aggregate?

Your `baseline.ipynb` establishes **B0–B5** (seven reported variants: B0-EN, B0-TE, B1, B2, B3, B4, B5). Teammate `baseline_nb.py` remains the official **fourth project baseline** for 4-class LID reporting.

---

## 1. Overview

### Model ladder: notebook B0–B5 → compare-tier → BERT

Phase 1 notebook floors, then one **compare-tier** sklearn model, then neural models:


| Tier             | Model                          | Type                                                                                                                                                                   | Source           | Role                                                                                                                                                                      |
| ---------------- | ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **B0**           | Monolingual keyboard-mode      | **Deterministic rule** (no training); `predict_keyboard_mode(records, mode='EN'` or `'TE')`. **Not ML.**                                                               | `baseline.ipynb` | Stuck EN or TE keyboard (~45–55% EN/TE acc). Every EN/TE token gets the same label for the whole sentence.                                                              |
| **B1**           | Word unigram NB                | **Naive Bayes** — sklearn `Pipeline`: `CountVectorizer` (word unigrams) + `ComplementNB()`                                                                           | `baseline.ipynb` | Word-identity floor (~91% EN/TE). Trained on train split; each word judged alone — no sentence context or matrix frame.                                                   |
| **B2**           | Multinomial NB (char)          | **Naive Bayes** — `DictVectorizer` + `MultinomialNB()` on char bigrams                                                                                                 | `baseline.ipynb` | Char n-gram trained baseline (~94% EN/TE). Same feature family as B3; different sklearn classifier.                                                                       |
| **B3**           | Linear SVM (char)              | **Linear SVM** — `DictVectorizer` + `SGDClassifier(loss='hinge')` on char bigrams                                                                                      | `baseline.ipynb` | Char n-gram trained baseline (~97% EN/TE).                                                                                                                                |
| **B4**           | HMM (word vocab)               | **Sequence model** — `hmmlearn.MultinomialHMM` on fixed `SEQ_WINDOW=5` word-ID chunks                                                                                  | `baseline.ipynb` | Sequence baseline (currently fails — collapses to all-TE, ~55% EN/TE).                                                                                                  |
| **B5**           | FastText supervised            | **FastText** — `train_supervised` on word-level `__label__EN` / `__label__TE` lines                                                                                   | `baseline.ipynb` | Word-level trained baseline (~97% EN/TE).                                                                                                                                 |
| **Baseline 4**   | Char n-gram NB (4-class)       | **Naive Bayes** — sklearn `DictVectorizer` + `ComplementNB(alpha=0.5)` (4-class)                                                                                     | `baseline_nb.py` | Teammate baseline: char n-grams 1–3; predicts EN / TE / NE / UNIV. Same NB family as B1 but char-level features and four tags.                                          |
| **Compare-tier** | Logistic regression            | **sklearn** `LogisticRegression(class_weight='balanced')` + full features                                                                                              | `baseline_lr.py` | Between baseline and BERT — **not** a baseline. Char n-grams + phonotactic + context + matrix features.                                                                   |
| **Phase 2**      | RF / k-NN / MLP / CRF / BERT   | **sklearn + Hugging Face** (pending)                                                                                                                                   | (teammate)       | Compare-tier and neural models — not Phase 1 notebook floors.                                                                                                             |


`baseline.ipynb` implements **B0–B5**. `baseline_nb.py` is the **fourth project baseline** — Naive Bayes (`DictVectorizer` + `ComplementNB(alpha=0.5)`, 4-class). `baseline_lr.py` is the interpretable model that should beat the baselines before BERT is justified.

### Files in `src/`


| File                 | Role                                                                                                                       | Your notebook?      |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| **`baseline.ipynb`** | **B0–B5** Phase 1 floors; imports `features` for `char_ngrams` only                                                      | **Yes — your file** |
| `data_loader.py`     | Load CMTET-LID train/test splits                                                                                           | Imported directly   |
| `matrix_lang.py`     | Sentence matrix frame + violation mask                                                                                     | Imported directly   |
| `features.py`        | Char n-grams, phonotactic, context, matrix features                                                                        | Partial — `char_ngrams` via `word_char_ngrams` wrapper |
| `evaluate.py`        | 4-class eval + confusion matrices                                                                                          | Teammate only       |
| **`baseline_nb.py`** | **Baseline 4** — Naive Bayes: `DictVectorizer` + `ComplementNB(alpha=0.5)` (4-class)                                       | Teammate baseline   |
| **`baseline_lr.py`** | **Compare-tier** — LR between baseline and BERT                                                                            | Not a baseline      |


### Suggested reading order

1. This file (Sections 0–2) — context and dependencies
2. Sections 4–5 — your two direct imports (`data_loader`, `matrix_lang`)
3. Section 6 — your notebook in detail
4. Section 7 — teammate modules (brief; you don't import them)
5. Section 8 — run `baseline.ipynb` cell-by-cell
6. Section 9 — Phase 2 handoff numbers

---

## 2. Dependency charts

### Full `src/` import graph

```mermaid
flowchart TB
  subgraph data [DataLayer]
    DL["data_loader.py"]
    DATA["data/Twitter + Blog/*.txt"]
    DATA --> DL
  end

  subgraph core [CoreLogic]
    ML["matrix_lang.py"]
    FE["features.py"]
    FE --> ML
  end

  subgraph evalMod [Evaluation]
    EV["evaluate.py"]
  end

  subgraph runners [Runners]
    NB["baseline_nb.py"]
    LR["baseline_lr.py"]
    NBIPYNB["baseline.ipynb\nYOUR FILE"]
  end

  DL --> NB
  DL --> LR
  DL --> NBIPYNB
  ML --> NB
  ML --> LR
  ML --> NBIPYNB
  FE --> NB
  FE --> LR
  FE --> NBIPYNB
  EV --> NB
  EV --> LR

  SKL["sklearn / pandas / matplotlib / hmmlearn / fasttext"]
  SKL --> NBIPYNB
  SKL --> NB
  SKL --> LR
```



**Legend:** Solid arrows = Python `import`. `baseline.ipynb` imports `data_loader`, `matrix_lang`, and `features.char_ngrams` (via inline `word_char_ngrams`); other helpers are stdlib/third-party or defined inline.

### Your file only

```mermaid
flowchart LR
  DATA["data/*.txt"]
  DL["data_loader.py"]
  ML["matrix_lang.py"]
  FE["features.char_ngrams"]
  NBIPYNB["baseline.ipynb"]

  subgraph inline [Defined in notebook]
    PROP["compute_frame_proposal"]
    REC["build_token_records"]
    EVAL["eval_baseline"]
    B0["predict_keyboard_mode"]
    B1["CountVectorizer + ComplementNB"]
    B23["DictVectorizer + NB/SVM"]
    B4["HMM SEQ_WINDOW chunks"]
    B5["FastText train_supervised"]
  end

  DATA --> DL
  DL --> NBIPYNB
  ML --> NBIPYNB
  FE --> NBIPYNB
  NBIPYNB --> PROP
  ML --> PROP
  PROP --> REC
  ML --> REC
  REC --> EVAL
  REC --> B0
  REC --> B1
  REC --> B23
  REC --> B4
  REC --> B5
  EVAL --> OUT["../results/baseline_notebook.json\n../results/figures/baseline_violating_vs_conforming.png"]
```



### How models fit the wider project

```mermaid
flowchart LR
  EDA["eda.ipynb"]
  NBIPYNB["baseline.ipynb\nB0-B5"]
  NB["baseline_nb.py\nBaseline 4 char NB"]
  LR["baseline_lr.py\nCompare-tier LR"]
  P2["Phase 2\nRF kNN MLP CRF BERT"]
  EDA --> NBIPYNB
  EDA --> NB
  NBIPYNB --> LR
  NB --> LR
  LR --> P2
```



---

## 3. Your file vs teammate files


|                  | **Your file: `baseline.ipynb`**                                                                                                                                                                               | **`baseline_nb.py`**                                                | **`baseline_lr.py`**                            |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------------------- |
| **Tier**         | Phase 1 floors B0–B5                                                                                                                                                                                          | **Baseline 4** (4-class)                                            | **Compare-tier** (not a baseline)               |
| **Model**        | **B0:** keyboard rule · **B1:** word unigram NB · **B2–B3:** char sklearn · **B4:** HMM · **B5:** FastText                                                                                                   | Naive Bayes (`DictVectorizer` + `ComplementNB(alpha=0.5)`, 4-class) | Logistic regression (full features)             |
| **Purpose**      | Six interpretable Phase 1 floors (EN/TE focus)                                                                                                                                                                | Char n-gram NB, 4-class LID                                         | LR with matrix + context + phonotactic features |
| **Imports**      | `data_loader`, `matrix_lang`, `features.char_ngrams`                                                                                                                                                          | + `features`, `evaluate`                                            | + `features`, `evaluate`                        |
| **Evaluation**   | Inline `eval_baseline()` — EN/TE, violation split                                                                                                                                                             | `evaluate.evaluate()` — 4-class macro-F1                            | Same as NB runner                               |
| **Matrix frame** | Proposal v1 (+0.15 margin)                                                                                                                                                                                    | Default `compute_frame()`                                           | Default `compute_frame()`                       |
| **Outputs**      | `baseline_notebook.json` (7 models)                                                                                                                                                                           | `baseline_results.json`                                             | `baseline_results.json`                         |


---

## 4. `data_loader.py`

**Purpose:** Parse CMTET-LID `train_data.txt` / `test_data.txt` into Python structures.

**When to use:** Always — your notebook, `baseline_nb.py`, and `baseline_lr.py` all start here.

**Key API:**


| Function                         | Returns                                         |
| -------------------------------- | ----------------------------------------------- |
| `load_split('twitter_train'      | 'twitter_test'                                  |
| `flat_tokens(sentences)`         | Flat `(word, tag)` list (used in your EDA cell) |
| `load_corpus(subcorpus, splits)` | Combined sentences for one sub-corpus           |
| `load_all()`                     | Dict of all split names → sentences             |


**Data format:** Blank line separates sentences; each line is `word TAG`. Tags are normalized to uppercase (`EN`, `TE`, `NE`, `UNIV`).

**Data root:** `data/` relative to project root (`DATA_ROOT = Path(__file__).parent.parent / "data"`).

**Imports:** `os`, `pathlib` only — no other project modules.

**Imported by:** `baseline.ipynb`, `baseline_nb.py`, `baseline_lr.py`.

**Outputs:** None (read-only I/O).

**Gotchas:** Bare tokens with no tag are skipped. Always use named splits — paths are hard-coded in `SPLITS`.

---

## 5. `matrix_lang.py`

**Purpose:** Sentence-level EN/TE dominance, code-switch detection, and frame-violation mask.

**When to use:** Your notebook imports this directly; you wrap `compute_frame` with proposal thresholds in `compute_frame_proposal`.

**Key types:**

`SentenceFrame` dataclass fields: `words`, `tags`, `en_count`, `te_count`, `ne_count`, `univ_count`, `en_ratio`, `te_ratio`, `matrix_lang`, `is_mixed`, `switch_count`, `switch_positions`, `switch_depths`.

**Key functions:**


| Function                                                | Role                                                  |
| ------------------------------------------------------- | ----------------------------------------------------- |
| `compute_frame(sentence, en_thresh=0.6, te_thresh=0.6)` | One sentence → `SentenceFrame`                        |
| `compute_frames(sentences)`                             | Batch wrapper                                         |
| `frame_violation_mask(sentence, frame)`                 | `True` where EN/TE tag disagrees with dominant matrix |
| `get_switch_depth_at_position(frame, pos)`              | Cumulative switch depth (used by `features.py`)       |


**Matrix language logic (default):**

- `en_ratio > 0.6` → `EN-dominant`
- `te_ratio > 0.6` → `TE-dominant`
- else → `balanced`
- Ratios computed over EN+TE content tokens only (NE/UNIV excluded)

**Frame violation:** For `EN-dominant` or `TE-dominant`, a token is violating if its EN/TE tag differs from the dominant side. For `balanced`, no violations are flagged.

**Imports:** `dataclasses`, `typing` only.

**Imported by:** `baseline.ipynb`, `features.py`, `baseline_nb.py`, `baseline_lr.py`.

**Outputs:** None.

**Gotchas:** Your notebook uses **proposal v1** — same 0.6 ratio but adds a **+0.15 margin** between EN and TE before assigning dominant matrix. This is stricter than default `compute_frame` alone. Teammate `.py` runners use default thresholds.

---

## 6. `baseline.ipynb` — your file

**Purpose:** Runnable experiment notebook: **B0** (keyboard rule), **B1** (word unigram NB), **B2–B3** (char sklearn), **B4** (HMM), **B5** (FastText). `frame_violation_mask` powers violation metrics for all models — it is eval-only, not a separate predictor.

**Cell 1** contains a **mermaid architecture diagram** (data flow → `eval_baseline`).

### Project imports

```python
import data_loader as dl   # load splits, flat_tokens
import matrix_lang as ml     # compute_frame, frame_violation_mask, SentenceFrame
import features as fe       # char_ngrams only — wrapped by word_char_ngrams(sizes=(2,))
```

### Defined inline (not imported from other `src/` modules)


| Symbol                               | Model / role                                                                              |
| ------------------------------------ | ----------------------------------------------------------------------------------------- |
| `compute_frame_proposal`             | Proposal v1 frame — **eval only** (`frame_violation` mask)                                |
| `build_token_records`                | Flatten test sentences to per-token dicts                                                 |
| `eval_baseline`, `print_results`     | EN/TE evaluation with violation/conforming split                                          |
| `predict_keyboard_mode`              | **B0** — deterministic rule (no training)                                                 |
| B1 pipeline                          | **B1** — Naive Bayes: `CountVectorizer` + `ComplementNB()`                                 |
| `build_char_train`, `char_vec`, …    | **B2–B3** shared char n-gram prep + sklearn runners                                       |
| HMM helpers + `SEQ_WINDOW=5`         | **B4** — sequence model on word-ID chunks                                                   |
| FastText train/predict               | **B5** — word-level supervised baseline                                                   |


### Third-party imports

`numpy`, `pandas`, `matplotlib`, `sklearn`, `hmmlearn`, `fasttext`.

### Does not import

`evaluate`, `baseline_nb`, `baseline_lr` (teammate runners).

### Data split (notebook convention)

Official CMTET **test** is held out for all metrics. Official **train** is split 75/25 (seed 42) into train and val:

| Split | Sentences | Share of all |
| ----- | --------- | ------------ |
| Train | 17,721    | 52.0%        |
| Val   | 5,908     | 17.3%        |
| Test  | 10,432    | 30.6%        |

Models train on the **train** split only (138,732 EN/TE tokens). Val is held out but not used for early stopping in Phase 1 baselines.

### Outputs


| File                                                      | Content                                              |
| --------------------------------------------------------- | ---------------------------------------------------- |
| `../results/baseline_notebook.json`                       | Metrics for **7 models** (B0-EN, B0-TE, B1, B2–B5)   |
| `../results/figures/baseline_violating_vs_conforming.png` | Bar chart: violating vs conforming accuracy          |


### Notebook baselines at a glance (B0–B5)


| ID      | Name                      | Model                                                                                | Role                                         |
| ------- | ------------------------- | ------------------------------------------------------------------------------------ | -------------------------------------------- |
| **B0**  | Monolingual keyboard-mode | Deterministic rule — `predict_keyboard_mode`                                       | **Primary low floor** (~45–55%)              |
| **B1**  | Word unigram Naive Bayes  | `CountVectorizer` + `ComplementNB()`                                                 | **Word-identity ceiling** (~91%)             |
| **B2**  | Multinomial NB (char)     | `DictVectorizer` + `MultinomialNB()` on char bigrams                                 | Char n-gram trained baseline (~94%)          |
| **B3**  | Linear SVM (char)         | `DictVectorizer` + `SGDClassifier(loss='hinge')` on char bigrams                     | Char n-gram trained baseline (~97%)          |
| **B4**  | HMM (word vocab)          | `hmmlearn.MultinomialHMM`, `SEQ_WINDOW=5`                                          | Sequence baseline (currently fails → all-TE)   |
| **B5**  | FastText (word)           | `fasttext.train_supervised`                                                        | Word-level trained baseline (~97%)           |


**Gotchas:**

- Primary metric is **EN/TE only** — NE/UNIV are passed through unchanged but excluded from accuracy/F1.
- Char features use **bigrams only** (`word_char_ngrams` → `fe.char_ngrams(..., sizes=(2,))`), not the full 1–3 range in `features.extract_nb_features`.
- B2 uses **MultinomialNB**; teammate `baseline_nb.py` uses **ComplementNB** with char n-grams 1–3 and 4-class output — same family, different variant and scope.
- B4 HMM currently maps both hidden states to TE (identical metrics to B0-TE) — a known Phase 1 failure mode.
- Large sparse matrices use **CSR int32** indices for sklearn SGD compatibility.

---

## 7. Teammate modules (brief)

You do **not** import these. The teammate contributes **baseline 4** (`baseline_nb.py`) and the **compare-tier** model (`baseline_lr.py`) that sits between baselines and BERT.

### `features.py`

**Purpose:** Build per-token feature dicts for sklearn `DictVectorizer`.

**Feature groups:** char n-grams (1–3), phonotactic suffixes/prefixes, word shape, neighbor context, matrix-lang frame features.

**Key entry points:** `extract_nb_features()` (minimal, for NB), `extract_word_features()` (full set for LR).

**Imports:** `matrix_lang.compute_frame`, `get_switch_depth_at_position`.

### `evaluate.py`

**Purpose:** Standardized 4-class evaluation for all `.py` models.

**Reports:** macro-F1, per-class P/R/F1, Twitter/Blog split, frame-violation breakdown, confusion matrix PNG.

**Writes:** Appends to `../results/baseline_results.json`, saves `../results/figures/cm_*.png`.

### `baseline_nb.py` — baseline 4

**Tier:** Baseline (fourth of four project baselines).

**Model:** **Naive Bayes** — sklearn `DictVectorizer` + `ComplementNB(alpha=0.5)` (4-class EN/TE/NE/UNIV). `ComplementNB` is a Naive Bayes classifier suited to imbalanced counts; `alpha=0.5` is Laplace smoothing.

**Pipeline:** `data_loader` → `features.extract_nb_features` → `DictVectorizer` → `ComplementNB` → `evaluate.evaluate`.

**Differs from your B1/B2:** B1 is word-unigram `ComplementNB` (EN/TE only). Notebook B2 is char-bigram `MultinomialNB` (EN/TE only). Baseline 4 uses **char n-grams 1–3** via `DictVectorizer`, predicts **4 classes**, and uses default `compute_frame`.

**Run:** `cd src && python baseline_nb.py`

### `baseline_lr.py` — compare-tier (not a baseline)

**Tier:** Between baselines and BERT — **not** counted as a fifth baseline.

**Pipeline:** `data_loader` → `features.extract_word_features` (full feature set) → `LogisticRegression(class_weight='balanced')` → `evaluate.evaluate`.

**Role:** Interpretable sklearn model with odds ratios. Should beat all four project baselines (especially on frame-violating tokens) before neural models are justified.

**Run:** `cd src && python baseline_lr.py`

---

## 8. Notebook walkthrough (cell-by-cell)

Run cells top-to-bottom. Pause at the checkpoints listed at the end.

### Cell 0 — Title

Baseline table: **B0–B5** (keyboard rule, word NB, char NB/SVM, HMM, FastText). Compare-tier LR, RF, k-NN, MLP, CRF, and BERT come in Phase 2.

### Cell 1 — Architecture diagram

Mermaid flowchart: B0/B1 floors → shared char prep → B2–B3 sklearn → B4 HMM → B5 FastText → `eval_baseline`, with `frame_violation_mask` for eval only.

### Cell 2 — Setup

1. Confirm kernel prints `Setup complete` (not a `RuntimeError`).
2. Imports `data_loader`, `matrix_lang`, **`features`**, plus sklearn / hmmlearn / FastText.
3. Defines `word_char_ngrams` (char bigrams), `VAL_FRAC_OF_OFFICIAL_TRAIN=0.25`, `SEQ_WINDOW=5`.
4. Creates `../results/` and `../results/figures/`.

### Cell 3 — Load data

- Loads four splits: Twitter train/test + Blog train/test
- **Train:** 17,721 sentences (52.0% of all) — 75% of official train
- **Val:** 5,908 sentences (17.3%) — 25% of official train
- **Test:** 10,432 sentences (30.6%; 7,322 Twitter + 3,110 Blog) — official CMTET test
- Each sentence: `List[Tuple[word, tag]]` with tags `EN | TE | NE | UNIV`
- `test_corpus` tracks `'twitter'` vs `'blog'` per sentence for stratified metrics

**Checkpoint:** Inspect `train_sents[0]` — one sentence's structure.

### Cells 4–5 — EDA gap summary

Two checks motivating B1 and matrix-frame evaluation (full EDA in `notebooks/eda.ipynb`).

**Check 1 — Telugu suffix heuristic (B1 motivation):**

- TE tokens ending in common romanized suffixes (`undi`, `ki`, `lo`, etc.)
- **Result:** ~27.4% of TE tokens hit a suffix — morphology is a usable TE signal

**Check 2 — Matrix-tag agreement (frame eval motivation):**

- EN-dominant: 87.5% of content tokens are EN
- TE-dominant: 78.0% are TE
- Balanced: higher-ratio side covers ~51.6%

**Takeaway:** Frame is a strong prior for conforming tokens; violation slice is the primary hypothesis test.

**Checkpoint:** Connect ~88% conforming potential and ~52% balanced ambiguity to later results.

### Cells 6–7 — Proposal matrix language + test records

**Proposal v1 thresholds:**

```python
# 0.6 ratio + 0.15 margin between EN and TE
compute_frame_proposal(sentence)  # wraps ml.compute_frame + margin rule
```

`build_token_records` creates per-token dicts with: `word`, `y_true`, `corpus`, `frame`, `frame_violation`, `sent`, `idx`.

**Anchor numbers:**

- **81,890** EN/TE test tokens
- **12,719** frame-violating (~15.5%)
- **69,171** conforming (~84.5%)

```mermaid
flowchart TB
  Sent["Test sentence"]
  Frame["compute_frame_proposal"]
  Viol["frame_violation_mask"]
  Rec["Per-token record"]
  Sent --> Frame
  Frame --> Viol
  Sent --> Rec
  Viol --> Rec
```



**Checkpoint:** `[r for r in en_te_records if r['frame_violation']][:3]` — inspect violation examples.

### Cells 8–9 — Shared evaluation

`eval_baseline(name, y_true, y_pred, corpus_labels, fv_mask)`:


| Metric                                 | Meaning                                |
| -------------------------------------- | -------------------------------------- |
| `en_te_accuracy` / `en_te_f1`          | Macro-F1 on EN/TE tokens only          |
| `violation_accuracy`                   | Accuracy where `frame_violation=True`  |
| `conforming_accuracy`                  | Accuracy where `frame_violation=False` |
| `twitter_en_te_acc` / `blog_en_te_acc` | Sub-corpus breakdown                   |


This violation/conforming split is the project's **primary hypothesis test slice**.

### Cells 10–11 — B0: Monolingual keyboard-mode

Models IME failure — keyboard stuck in English or Telugu for the whole sentence.

```python
predict_keyboard_mode(records, mode='EN')  # every EN/TE token → EN (or TE)
```


| Variant | EN/TE acc | Violating | Conforming |
| ------- | --------- | --------- | ---------- |
| B0-EN   | 44.7%     | **77.2%** | 38.8%      |
| B0-TE   | 55.3%     | 22.8%     | **61.3%**  |


**How to read the paradox:** B0-EN looks "good" on violations but terrible on conforming — **corpus/frame skew**, not skill. B0-TE wins overall because the corpus has more TE. Report **both** as bounds.

**Checkpoint:** Discuss why violation/conforming split inverts between EN and TE modes.

### Cells 12–13 — B1: Word unigram Naive Bayes

"Have I seen this word labeled EN or TE before?"

- `CountVectorizer` (word unigrams, lowercased)
- `ComplementNB()` (default alpha)
- Trained on **138,732** EN/TE train tokens
- No matrix frame, no neighbor context


| Metric              | Value         |
| ------------------- | ------------- |
| EN/TE accuracy      | **90.8%**     |
| Violation accuracy  | **96.4%**     |
| Conforming accuracy | 89.8%         |
| Twitter / Blog      | 91.2% / 90.5% |


Violations are often lexically obvious (Telugu morphology in an English-dominant sentence).

### Cells 14–17 — B2–B3: Char sklearn baselines

- **Shared prep:** `build_char_train`, `char_vec`, `dicts_to_csr`, `predict_sklearn_records`
- **Features:** char bigrams via `word_char_ngrams` → 954-dim sparse matrix on train
- **B2:** `MultinomialNB()`
- **B3:** `SGDClassifier(loss='hinge')` (Linear SVM)


| Model | EN/TE acc | Violation acc | Conforming acc |
| ----- | --------- | ------------- | -------------- |
| B2    | 94.5%     | 93.4%         | 94.7%          |
| B3    | 96.6%     | 95.3%         | 96.8%          |

### Cells 18–19 — B4: HMM

- Word-ID vocabulary from train split; observations in **SEQ_WINDOW=5** chunks
- 2 hidden states mapped to EN/TE by train majority vote
- **Current result:** both states map to TE → identical to B0-TE (55.3% EN/TE)

### Cells 20–21 — B5: FastText

- One line per EN/TE token: `__label__EN word`
- Default `fasttext.train_supervised` hyperparameters


| Metric              | Value         |
| ------------------- | ------------- |
| EN/TE accuracy      | **96.6%**     |
| Violation accuracy  | **94.2%**     |
| Conforming accuracy | 97.0%         |
| Twitter / Blog      | 96.4% / 96.8% |

### Cells 22–23 — Comparison table and plot

1. Pandas table: B0-EN, B0-TE, B1, B2, B3, B4, B5 (**7 models**)
2. Bar chart saved to `../results/figures/baseline_violating_vs_conforming.png`
3. JSON saved to `../results/baseline_notebook.json`

**Checkpoint:** Confirm 7 entries in JSON.

### Cells 24–25 — Summary and interpretation

See notebook markdown cells for Phase 1 handoff notes. Phase 2 compare-tier models (LR, RF, k-NN, MLP, CRF, BERT) should beat these floors on **frame-violating** tokens.

### Interactive checkpoint list

1. **After Cell 3** — Verify train/val/test sizes; peek at `train_sents[0]`
2. **After Cell 5** — Connect EDA to conforming (~88%) and balanced ambiguity (~52%)
3. **After Cell 7** — Inspect violation examples
4. **After Cell 11** — Discuss B0 EN vs TE inversion
5. **After Cell 21** — Review B2–B5 violation_accuracy vs B1
6. **After Cell 23** — Open JSON and PNG

**Optional deep dives:**

- Compare `compute_frame` vs `compute_frame_proposal` on a balanced sentence
- Filter B1 errors among violations only
- Compare notebook B2 (MultinomialNB, bigrams) vs teammate `baseline_nb.py` (ComplementNB, ngrams 1–3, 4-class)
- Debug B4 HMM state collapse (both states → TE)

---

## 9. Phase 2 handoff

### Notebook baseline numbers to cite


| Model       | Type                                                                                                 | Source           | EN/TE acc | Violation acc | Role                             |
| ----------- | ---------------------------------------------------------------------------------------------------- | ---------------- | --------- | ------------- | -------------------------------- |
| **B0-EN/TE**| **Deterministic rule** — `predict_keyboard_mode`; no training. Not ML.                             | `baseline.ipynb` | ~45–55%   | 77% / 23%     | Primary low bar — stuck keyboard |
| **B1**      | **Naive Bayes** — `CountVectorizer` + `ComplementNB()` (word unigrams)                              | `baseline.ipynb` | ~91%      | ~96%          | Word-unigram identity ceiling    |
| **B2**      | **Naive Bayes** — `DictVectorizer` + `MultinomialNB()` (char bigrams)                               | `baseline.ipynb` | ~94%      | ~93%          | Char sklearn floor               |
| **B3**      | **Linear SVM** — `DictVectorizer` + `SGDClassifier` (char bigrams)                                 | `baseline.ipynb` | ~97%      | ~95%          | Char sklearn ceiling             |
| **B4**      | **HMM** — word vocab, window-5 chunks                                                               | `baseline.ipynb` | ~55%      | ~23%          | Sequence floor (failed)          |
| **B5**      | **FastText** — supervised word-level                                                                | `baseline.ipynb` | ~97%      | ~94%          | Word-level trained ceiling       |


**Teammate baseline 4:** `baseline_nb.py` — `DictVectorizer` + `ComplementNB(alpha=0.5)` (4-class); cite 4-class macro-F1 from `baseline_results.json`.

**Compare-tier (not a baseline):** `baseline_lr.py` — logistic regression with full features; cite separately.

**Practical handoff:** cite **B0 ≈ 45–55%** as the low floor, **B1 ≈ 91%** as the word-identity bar, **B3/B5 ≈ 97%** as char/word trained ceilings, and **`baseline_nb.py`** for 4-class reporting. LR and BERT should beat these on **frame-violating** tokens.

### Success criteria for compare-tier and neural models

- `baseline_lr.py` should beat notebook floors and baseline 4 on frame-violating tokens (and overall 4-class macro-F1)
- Phase 2 sklearn models (RF, k-NN, MLP, CRF) and **BERT / MuRIL** should beat LR where richer features or Telugu-specific pretraining matters
- Beating B0 on violations is necessary but not sufficient — B0's high violation acc on EN mode is corpus skew, not skill

### Which baseline to pick as the single primary low bar

**Recommended: B0** (report both B0-EN and B0-TE as bounds). B0 is the only deliberately trivial baseline (~45–55%).

Use the other baselines as **diagnostic bars:**

- **B1** — word-unigram ceiling in the notebook
- **B2–B3** — char sklearn floor/ceiling
- **B4** — sequence model failure mode (all-TE collapse)
- **B5** — word-level FastText ceiling
- **`baseline_nb.py`** — Naive Bayes baseline for full 4-class LID

Notebook floor numbers: `[../results/baseline_notebook.json](../results/baseline_notebook.json)`. Teammate baseline + LR: `[../results/baseline_results.json](../results/baseline_results.json)`.

---

## 10. References

- Ahmed, U. Z., et al. (2011). Challenges in Designing Input Method Editors for Indian Languages. *WTIM 2011*.
- Gundapu, S., & Mamidi, R. (2018). Word Level Language Identification in English Telugu Code Mixed Data. *arXiv:2010.04482*.
- Kusampudi, S. S. V., Chaluvadi, A., & Mamidi, R. (2021). Corpus Creation and Language Identification in Low-Resource Code-Mixed Telugu-English Text. *RANLP 2021*.
- Myers-Scotton, C. (1993). *Duelling Languages*. Oxford University Press.
- Myers-Scotton, C., & Jake, J. L. (1995). Matching lemmas in a bilingual language competence and production model. *Linguistics*, 33(4).
- Srivastava, P., & Singh, A. (2020). GLUECoS: An Evaluation Benchmark for Code-Switched NLP. *ACL 2020*.
