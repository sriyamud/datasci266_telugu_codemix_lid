# Phase 1 Baseline Results

Generated from [`src/baseline.ipynb`](../src/baseline.ipynb) on CMTET-LID test split (Twitter + Blog).

**Task:** Predict EN vs TE on content tokens only (81,890 test tokens).  
**Primary slice:** frame-violating words (12,719 tokens) vs conforming (69,171 tokens).

## Summary

| Model | EN/TE acc | Violating acc | Conforming acc | Twitter acc | Blog acc |
|-------|-----------|---------------|----------------|-------------|----------|
| B0-EN (keyboard EN mode) | 0.447 | 0.772 | 0.388 | 0.496 | 0.396 |
| B0-TE (keyboard TE mode) | 0.553 | 0.228 | 0.613 | 0.504 | 0.604 |
| B1 Word unigram NB | **0.917** | **0.968** | 0.908 | 0.920 | 0.914 |
| B2 Matrix heuristic | 0.747 | 0.000 | 0.885 | 0.790 | 0.702 |

**Notes**

- **B2** always predicts the sentence matrix language, so violation accuracy is 0% by construction — use this slice in Phase 2 to show compare models (LR, BERT) add value beyond the frame-only floor.
- **B1** is word unigram NB (proposal floor), not char n-gram NB in `baseline_nb.py`.
- **B0** models monolingual keyboard mode (whole sentence assumed EN or TE).

## Files

| File | Description |
|------|-------------|
| [`baseline_notebook.json`](baseline_notebook.json) | Full metrics (machine-readable) |
| [`figures/baseline_violating_vs_conforming.png`](figures/baseline_violating_vs_conforming.png) | Violating vs conforming bar chart |
| [`../src/baseline.ipynb`](../src/baseline.ipynb) | Notebook with executed outputs |

Phase 2 compare models should beat **B1 on overall EN/TE** and **B2 on frame-violating words**.
