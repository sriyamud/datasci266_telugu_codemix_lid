# Telugu-English Code-Mixed Language Identification

Word-level language identification (LID) for Telugu-English code-mixed social media text.  
Graduate NLP course project — UC Berkeley MIDS.

## Research Question

Do matrix-language frame features (sentence-level Telugu/English dominance) improve word-level language identity prediction, and do they explain where neural models fail?

## Dataset: CMTET-LID

- **Source:** [ksubbu199/cmtet-lid](https://github.com/ksubbu199/cmtet-lid)
- 34,061 sentences · ~347,000 tokens · ~84,000 switch points
- Two sub-corpora: **Twitter** (48% truly mixed) and **Blog** (89% truly mixed)
- Tags: `EN` (English) · `TE` (Telugu romanized) · `NE` (named entity) · `UNIV` (punctuation/emoji)
- All Telugu is in Roman script — zero native Unicode Telugu

## Models

| # | Model | Owner | Features |
|---|-------|-------|----------|
| 1 | Naive Bayes baseline | Person 1 | Char n-grams (1-3) |
| 2 | Logistic Regression | Person 1 | Char n-grams + matrix-language + phonotactic + context |
| 3 | DistilBERT (en) fine-tuned | Person 2 | Subword embeddings |
| 4 | MuRIL vs mBERT | Person 2 | Multilingual subword embeddings |

## Structure

```
telugu-codemix-lid/
├── data/
│   ├── Twitter Dataset/    # train_data.txt, test_data.txt
│   └── Blog Dataset/       # train_data.txt, test_data.txt
├── src/
│   ├── data_loader.py      # Parse CMTET-LID format
│   ├── matrix_lang.py      # Per-sentence matrix language frame features
│   ├── features.py         # Feature extraction for NB and LR
│   ├── baseline_nb.py      # Naive Bayes runner
│   ├── baseline_lr.py      # Logistic Regression runner
│   └── evaluate.py         # Standardized evaluation + JSON output
├── notebooks/
│   └── eda.ipynb           # Full EDA (7 sections, all plots)
└── results/
    └── baseline_results.json
```

## Quick Start

```bash
pip install scikit-learn numpy pandas matplotlib seaborn editdistance
cd src
python baseline_nb.py    # Naive Bayes
python baseline_lr.py    # Logistic Regression
```

## Key Metrics

- **Primary:** Macro-F1 (equal weight to all 4 classes)
- **Per-class:** F1 for EN, TE, NE, UNIV
- **Research metric:** Accuracy on frame-violating words (tokens whose tag contradicts the sentence's matrix language)
- **Stratified:** Twitter vs Blog breakdown

## EDA Highlights

See `notebooks/eda.ipynb` for full analysis. Key findings:
- NE class is small (4-17%) — class imbalance requires macro-F1 and class weights
- Matrix language frame violation rate is low (~5-15%) — matrix label is a strong sentence-level prior
- Telugu phonotactic suffixes (-undi, -ki, -lo, -ga) cover a large fraction of TE tokens
- Switch points cluster in the middle third of sentences (not random)
- Spelling variation in romanized Telugu is high — char n-grams absorb this via shared substrings
