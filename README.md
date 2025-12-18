## Stock Prediction using LDA (from scratch)

**Language**: Python  
**Goal**: Predict the *next-day* stock movement (5 classes) using an LDA model implemented from scratch, based on daily OHLCV features.

---

### How it works (high level)

- **Input data (stocks)**: CSV files per ticker with columns like:
  - `date, open_price, high_price, low_price, close_price, target_close, volume`
  - `target_close` is the *next-day* close – used to compute the next-day return.
- **Feature engineering** (per day):
  - Relative differences between open/high/low and close.
  - Optional `log(1 + volume)` feature.
  - Optional simple derived features (daily range %, intraday return).
- **Labeling (5 classes)** by next-day return (%):
  - `0` – Strong down move
  - `1` – Mild down
  - `2` – Almost no change
  - `3` – Mild up
  - `4` – Strong up
- **Per-ticker normalization**:
  - For each ticker: split chronologically to train (70%) / test (30%).
  - Compute mean & std on the *train* part and standardize all rows (train + test) per feature.
- **Model**: LDA (Linear Discriminant Analysis) coded manually:
  - Estimate class means and a single pooled covariance matrix.
  - Add diagonal regularization for stability.
  - Derive linear decision functions \( \delta_k(x) = x^T w_k + c_k \).
- **Evaluation**:
  - Accuracy, macro-F1, per-class hit rate.
  - Accuracy only on “big moves” (classes 0 and 4).
  - Accuracy per ticker.
  - Confusion matrix.

Results and predictions are printed to the console and also saved to `predictions.csv`.

---

### Project structure

- `main.py` – entry point and CLI (`--stocks`, optionally `--iris` if you add that dataset).
- `dataset_loader.py` – data loading, cleaning, feature engineering, chronological split.
- `lda_classifier.py` – LDA implementation using NumPy (no external ML library).
- `metrics.py` – evaluation metrics and CSV export of predictions.
- `requirements.txt` – Python dependencies.
- `data/` – folder with stock CSV files (one file per ticker).

---

### Installation

Prerequisites:

- Python 3.10+ installed
- `pip` available in your PATH

It is recommended to use a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Or cmd:
.venv\Scripts\activate.bat
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

### Usage

From the project root (this folder):

#### Run on stock data

```bash
python main.py --stocks
```

This will:

- Load CSV files from the `data/` folder (one file per ticker).
- Train the LDA model on ~70% of the data (chronological split per ticker).
- Evaluate on the remaining ~30% and print metrics to the terminal.
- Save predictions to `predictions.csv`.

#### (Optional) Run on Iris dataset

If you place an `iris.csv` file under `data/`, in a standard Iris format, you can also run:

```bash
python main.py --iris
```

This will train and evaluate the same LDA pipeline on the Iris classification task and save predictions to `predictions_iris.csv`.

---

### Notes for reviewers / interviewers

- The **LDA model is implemented manually** (see `lda_classifier.py`), including:
  - Pooled covariance estimation.
  - Diagonal regularization.
  - Closed-form linear decision rule.
- Data loading and feature engineering are intentionally lightweight and explicit to keep the pipeline easy to follow.
- The code is structured so that you can plug in alternative models while reusing `dataset_loader.py` and `metrics.py`.

---

### Author

**Haim Galata** – B.Sc. Computer Science, Data Science track (student).

