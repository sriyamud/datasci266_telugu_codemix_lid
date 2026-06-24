---
name: Baseline Architecture Diagram
overview: Document the Phase 1 baseline pipeline from baseline.ipynb (Architecture cell) as a render-safe Mermaid diagram in a Cursor plan file for review.
todos: []
isProject: false
---

# Baseline Architecture Diagram Plan

Source: [baseline.ipynb](../src/baseline.ipynb) — Cell 1 (Architecture, lines 1–43).

## Pipeline (3 stages)

```mermaid
flowchart TB
  subgraph step1 [Step 1 - Data]
    direction LR
    TrainSplit["Train split - fit models"]
    TestSplit["Test split - score models"]
  end

  subgraph step2 [Step 2 - Baselines]
    direction TB

    B0["B0 Keyboard rule\nNo training\nSame label for every word"]

    B1["B1 Word unigram NB\nCountVectorizer + ComplementNB"]

    subgraph charShared [Char bigrams shared prep]
      direction LR
      B2["B2 Multinomial NB\nDictVectorizer"]
      B3["B3 Linear SVM\nDictVectorizer"]
    end

    B4["B4 HMM\nWord IDs in 5-token windows"]

    B5["B5 FastText\nSupervised word classifier"]
  end

  subgraph step3 [Step 3 - Shared evaluation]
    direction TB
    Preds["Model predictions\none label per test token"]
    FV["frame_violation_mask\ntoken tag vs sentence matrix\neval labels only"]
    EvalFn["eval_baseline"]
    Metrics["Overall EN/TE accuracy\nViolating accuracy\nConforming accuracy\nTwitter vs Blog"]
  end

  TrainSplit -.->|fit| B1
  TrainSplit -.->|fit| B2
  TrainSplit -.->|fit| B3
  TrainSplit -.->|fit| B4
  TrainSplit -.->|fit| B5

  TestSplit --> B0
  TestSplit --> B1
  TestSplit --> B2
  TestSplit --> B3
  TestSplit --> B4
  TestSplit --> B5

  B0 --> Preds
  B1 --> Preds
  B2 --> Preds
  B3 --> Preds
  B4 --> Preds
  B5 --> Preds

  TestSplit --> FV
  Preds --> EvalFn
  FV --> EvalFn
  EvalFn --> Metrics
```

## Baseline reference

| ID  | Model                    | Trained? | Features                           |
| --- | ------------------------ | -------- | ---------------------------------- |
| B0  | Keyboard stuck EN/TE     | No       | Fixed rule                         |
| B1  | Word unigram Naive Bayes | Yes      | Whole word                         |
| B2  | Multinomial NB           | Yes      | Char bigrams                       |
| B3  | Linear SVM               | Yes      | Char bigrams (shared prep with B2) |
| B4  | HMM                      | Yes      | Word IDs, 5-token windows          |
| B5  | FastText                 | Yes      | Raw word text                      |

## Data split (from notebook Cell 3)

- **Train:** 17,721 sentences (52%) — models fit here
- **Val:** 5,908 sentences (17.3%) — held out, unused in Phase 1 baselines
- **Test:** 10,432 sentences (30.6%) — all metrics reported here
- **Test EN/TE tokens:** 81,890 (12,719 violating, 69,171 conforming)

## Evaluation flow

```mermaid
flowchart LR
  TestSent["Test sentence"]
  Frame["compute_frame_proposal"]
  ViolMask["frame_violation_mask"]
  Record["Per-token record"]
  ModelPred["Baseline prediction EN or TE"]
  Eval["eval_baseline"]

  TestSent --> Frame
  Frame --> ViolMask
  TestSent --> Record
  ViolMask --> Record
  Record --> ModelPred
  ModelPred --> Eval
  ViolMask --> Eval
```
