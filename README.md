# Fact-Sift

**An evidence-based claim verification system built with Python, scikit-learn, Hugging Face Transformers, and Streamlit.**

Fact-Sift takes a factual claim and classifies it as **`SUPPORTS`**, **`REFUTES`**, or **`NOT_ENOUGH_INFO`**. Depending on the selected mode in the Streamlit UI (`app.py`), it either runs a fast deterministic demo heuristic, a trained TF-IDF + Logistic Regression baseline, or a two-stage Retrieval + Natural Language Inference (NLI) pipeline over a provided evidence corpus.

> **Project scope & honesty note:** This repository is a lightweight learning/portfolio implementation. No pre-trained `fact_sift_ml.joblib` or fine-tuned `distilbert_fact_sift/` weights are committed to git, and the data preprocessing script uses only a subset of the FEVER dataset (`paper_dev` split) rather than the full 185k-claim training corpus.

---

## Verification Modes & Models

Fact-Sift separates **claim-only classification** from **evidence-based NLI verification**:

| Mode | Implementation | Max / Approx. Parameters | Uses Evidence Passages? | Status |
|---|---|---|---|---|
| **Demo (Heuristic)** | `src/verification/service.py` (`analyze_claim`) | 0 (rule-based + MD5 fallback) | Static template passages | Works out of the box |
| **ML Baseline** | `src/models/train_ml.py` (`TfidfVectorizer` + `LogisticRegression`) | Up to **150,003** linear weights (50,000 features × 3 classes + 3 biases) | No (claim text only) | Requires running `train_ml.py` |
| **DL Classifier** | `src/models/train_dl.py` (`distilbert-base-uncased`) | ~66M parameters (fine-tuned 3-class head) | No (claim text only) | Training & evaluation scripts only (not wired into `app.py`) |
| **Retrieval + NLI** | `src/verification/retrieve.py` + `src/verification/verify.py` | TF-IDF (up to 30k vocab) or `all-MiniLM-L6-v2` (~22.7M) + `cross-encoder/nli-distilroberta-base` (~82M) | Yes (top-$k$ from sidebar corpus) | Works in `app.py` (downloads HF weights on first run) |

### 1. Demo (Heuristic) Mode
- Checks the lowercased claim against small sets of hardcoded support and refute keywords (`_SUPPORT_KEYWORDS`, `_REFUTE_KEYWORDS`).
- Falls back to a deterministic MD5 hash (`hash % 3`) when no keyword matches, returning canned evidence passages and template explanations.
- Useful for testing the UI without downloading Hugging Face weights or training local models.

### 2. ML Baseline (`TF-IDF + Logistic Regression`)
- **Vectorizer:** `TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), sublinear_tf=True)`.
- **Classifier:** `LogisticRegression(max_iter=1000, alpha=1.0, solver="lbfgs")` over 3 classes (`SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`).
- **Parameter count:** At most $50{,}000 \times 3 + 3 = 150{,}003$ parameters in the linear layer (fewer if the training vocabulary has fewer than 50,000 1–2 grams).
- **Limitation:** Because it only reads the claim string without retrieving external evidence, it can only learn surface phrasing patterns from the training split.
- Saved to `models/fact_sift_ml.joblib`.

### 3. Fine-Tuned DistilBERT (`src/models/train_dl.py`)
- **Base model:** `distilbert-base-uncased` (~66M parameters) with a 3-label sequence classification head (`num_labels=3`).
- **Hyperparameters:** `max_length=128`, `learning_rate=2e-5`, `per_device_train_batch_size=32`, `per_device_eval_batch_size=64`, `num_train_epochs=3`, `weight_decay=0.01`, `eval_strategy="epoch"`, `metric_for_best_model="macro_f1"`, `fp16=torch.cuda.is_available()`.
- Saved to `models/distilbert_fact_sift/`. Evaluated alongside the ML baseline via `src/models/evaluate.py`.

### 4. Retrieval + NLI Pipeline (`src/verification/`)
- **Stage 1 — Retrieval (`retrieve.py`):**
  - `tfidf`: `TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), sublinear_tf=True)` + cosine similarity.
  - `dense`: `SentenceTransformer("all-MiniLM-L6-v2")` (~22.7M parameters) + cosine similarity.
- **Stage 2 — NLI Verification (`verify.py`):**
  - Uses pre-trained `cross-encoder/nli-distilroberta-base` (~82M parameters, `max_length=512`) on each `(claim, passage)` pair.
  - Maps model logits (`0=contradiction`, `1=entailment`, `2=neutral`) to `REFUTES`, `SUPPORTS`, `NOT_ENOUGH_INFO`.
  - Aggregates passage-level verdicts by summing confidence scores per label and normalizing by total confidence.
- **Evidence source in UI:** In `app.py`, retrieval runs over the text corpus entered in the sidebar (pre-filled with 5 sample passages), not a live web or Wikipedia index.

---

## Dataset & Preprocessing (`src/data/preprocess.py`)

- **Source:** [FEVER v1.0](https://fever.ai) loaded via Hugging Face `datasets`:
  ```python
  load_dataset("fever", "v1.0", split="paper_dev")
  ```
- **What is used:** Only the `paper_dev` split is downloaded (not the full ~185k FEVER training set), keeping local preprocessing and CPU/small-GPU experiments fast.
- **Cleaning steps:**
  1. Keeps only `claim` and `label` columns.
  2. Drops rows with missing `claim` or `label`.
  3. Maps `SUPPORTS -> 0`, `REFUTES -> 1`, `NOT ENOUGH INFO -> 2` and drops any unmapped labels.
  4. Drops duplicate `claim` strings.
- **Splits:** Stratified split with `random_state=42`:
  - **70%** `data/processed/train.csv`
  - **15%** `data/processed/val.csv`
  - **15%** `data/processed/test.csv`

Raw and processed data files are not committed to this repository.

---

## Architecture & Project Structure

```
Streamlit UI (app.py)  ──►  Verification Service (src/verification/service.py)
                                 ├── Demo heuristic
                                 ├── ML Baseline (models/fact_sift_ml.joblib)
                                 └── Retrieval (retrieve.py) + NLI (verify.py)
```

```
fact-sift/
├── app.py                        # Streamlit web UI
├── src/
│   ├── data/
│   │   └── preprocess.py         # Downloads FEVER paper_dev, cleans & splits CSVs
│   ├── models/
│   │   ├── train_ml.py           # Trains TF-IDF + LogisticRegression baseline
│   │   ├── train_dl.py           # Fine-tunes distilbert-base-uncased
│   │   └── evaluate.py           # Evaluates ML & DL models on data/processed/test.csv
│   └── verification/
│       ├── retrieve.py           # TfidfRetriever & DenseRetriever
│       ├── verify.py             # NliVerifier (cross-encoder/nli-distilroberta-base)
│       ├── schemas.py            # Pydantic models (ClaimRequest, AnalysisResponse, etc.)
│       └── service.py            # Unified analyze_claim / analyze_claim_ml / analyze_claim_nli
├── tests/
│   ├── test_schemas.py
│   └── test_service.py
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Getting Started

### 1. Set up the environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Streamlit UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 3. (Optional) Prepare data, train, and evaluate models

```bash
# 1. Download FEVER paper_dev and create train/val/test CSVs in data/processed/
python -m src.data.preprocess

# 2. Train TF-IDF + Logistic Regression (saves models/fact_sift_ml.joblib)
python -m src.models.train_ml

# 3. Fine-tune DistilBERT (saves models/distilbert_fact_sift/; GPU recommended)
python -m src.models.train_dl

# 4. Evaluate available models on data/processed/test.csv
python -m src.models.evaluate
```

---

## Testing

```bash
pytest tests/ -v
```

`tests/test_schemas.py` and `tests/test_service.py` cover the Pydantic schemas, demo-mode heuristics, and `TfidfRetriever` (12 tests).

---

## Docker

```bash
docker build -t fact-sift .
docker run -p 8501:8501 fact-sift
```

---

## Limitations

- **Small training split:** `preprocess.py` uses FEVER `paper_dev` with a 70/15/15 split rather than the full FEVER training set.
- **Claim-only baselines cannot fact-check:** Both the TF-IDF + Logistic Regression baseline and the fine-tuned DistilBERT classifier predict from claim wording alone without evidence retrieval.
- **Local evidence corpus in UI:** Retrieval + NLI mode searches only the passages provided in the Streamlit sidebar, not the open web or a full Wikipedia dump.
- **Miscalibrated confidence:** Softmax probabilities and heuristic scores should not be treated as calibrated probabilities of real-world truth.
