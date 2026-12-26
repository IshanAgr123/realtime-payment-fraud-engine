# Real-Time Payment Fraud Detection Engine

Scores card payments for fraud on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset (590,540 transactions, 3.5% fraud), and serves the model through FastAPI. The repo includes a small web demo where you can change a made-up payment and see the decision and the reasons behind it.

## Results
Measured on the newest 20% of transactions (118,108), which were not used for training, early stopping or choosing the threshold.

| Metric | v1 | **v2** |
| :--- | :---: | :---: |
| ROC-AUC | 0.877 | **0.906** |
| PR-AUC | 0.399 | **0.540** |
| Recall at 1% false positive rate | 35.5% | **45.8%** |
| Net savings (share of fraud value) | $292,716 (48.0%) | **$349,091 (57.2%)** |
| Score PSI | 0.057 | **0.003** |

Net savings assume that blocking a fraud saves the full amount and that blocking a genuine customer costs $10. PSI compares training with test scores in v1, and validation with test scores in v2, so the two are not directly comparable.

## Why There Is a v2
Checking v1 turned up problems that made it weaker than it looked. Both notebooks are kept so the difference is visible.

| Problem in v1 | Fix in v2 |
| :--- | :--- |
| Training stopped after 4 trees | Early stopping watches PR-AUC, and class weighting is removed |
| The API blocked at 0.5, a score the model could not reach | The threshold is chosen from costs and saved with the model |
| Some features used future transactions | Every history feature uses only the past, and a check in the notebook proves it |
| The test set was used for tuning | Train 70% / validation 10% / test 20%, in time order |

## How It Works
1. **Features:** time and amount patterns, a customer's earlier spending, time since the card was last used, and links between cards, devices and email domains.
2. **Model:** LightGBM, trained on the oldest 70% of transactions.
3. **Decision:** the notebook picks one cost-based threshold. The demo uses two cutoffs, so uncertain payments go to review rather than being blocked.
4. **Explanations and drift:** SHAP values show what drives scores, and PSI tracks whether they shift over time.

## Repository
- `fraud_detection_v2.ipynb`: current version, from data to API. Saved without outputs; the results above come from the metrics file it writes
- `fraud_detection.ipynb`: v1, with its outputs
- `demo/`: web demo with its own model, tests and Dockerfile

## Run the Demo
```bash
cd demo
pip install -r requirements.txt
uvicorn main:app --reload
```
Then open http://localhost:8000. To run the tests, install `pytest` and `httpx`, then run `pytest`.

## Run the Notebook
Install `requirements.txt`, download `ieee-fraud-detection.zip` from the Kaggle competition page and put it next to the notebook. No GPU is needed.

## Limitations
- The $10 cost of a false alarm is an assumption, and the best threshold depends on it.
- At the cost-optimal threshold, about 10% of genuine payments are flagged. The demo's block and review cutoffs are a more practical setup.
- Training used all 3,000 trees allowed, so more trees might still help.
- The API built by the notebook keeps customer history in memory. A production system would use a database.
- The demo fills in most hidden dataset fields with typical values, so it illustrates the model and is not a real payment check.
