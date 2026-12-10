# Real-Time Payment Fraud Detection Engine

An end-to-end, cost-sensitive payment fraud scoring and monitoring pipeline built on the **IEEE-CIS Fraud Detection** dataset (`590,540` transactions across payment and identity tables, `3.50%` fraud rate)[cite: 29].

## Pipeline Overview
1. **Data Ingestion & Memory Downcasting:** Merges `train_transaction.csv` and `train_identity.csv` (`590,540 x 434`) on `TransactionID` and downcasts integer/float types to keep memory usage compact[cite: 29].
2. **Feature Engineering (`371` features):**
   * **Temporal & Amount Features:** Transaction hour/day extraction (`tx_hour`, `tx_day`), `log1p(TransactionAmt)`, and decimal cent patterns (`amt_cents`)[cite: 29].
   * **User Proxy & Behavioral Aggregations:** Composite entity key `uid = card1 + addr1` with transaction counts, mean/std spend, and relative spend ratio (`amt_to_uid_mean`)[cite: 29].
   * **Velocity & Bipartite Entity-Graph Features:** Inter-transaction time delta per card (`card1_time_diff`) plus shared-entity degree features (`cards_per_device`, `devices_per_card`, `cards_per_email`) to surface fraud rings[cite: 29].
   * **Noise Pruning & Categorical Typing:** Drops columns with `>85%` missingness and casts object columns to Pandas `category` dtypes for LightGBM (`369` active features used during training)[cite: 29].
3. **Chronological Validation & Cost-Sensitive Modeling:** Uses an `80/20` time-ordered split on `TransactionDT` (`472,432` train / `118,108` test) to prevent future leakage, training an imbalance-weighted `LGBMClassifier` with early stopping and tuning the decision threshold against a business cost matrix (prevented `TransactionAmt` minus `$10` false-positive friction cost)[cite: 29].
4. **Explainability, Drift Monitoring & API Serving:** Computes SHAP feature attributions (`TreeExplainer`), tracks score drift between train and out-of-time test via Population Stability Index (`PSI`), and serves predictions through a FastAPI `/score` endpoint[cite: 29].

## Results Summary

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Out-of-Time ROC-AUC** | `0.8773` | Evaluated on chronological `20%` holdout[cite: 29] |
| **Out-of-Time PR-AUC** | `0.3990` | Precision-recall area under `3.50%` fraud rate[cite: 29] |
| **Recall @ 1% FPR** | `35.51%` | At probability threshold `0.1468`[cite: 29] |
| **Optimal Cost Threshold** | `0.10` | Maximizes net savings (`$10` false-positive cost)[cite: 29] |
| **Total Fraud Exposure** | `$609,934.31` | Sum of fraudulent `TransactionAmt` in test set[cite: 29] |
| **Net Dollar Savings** | `$292,715.66` | `48.0%` of test fraud exposure saved[cite: 29] |
| **Score PSI** | `0.0566` | `< 0.10` indicates stable score distribution[cite: 29] |
| **API Latency (`p50` / `p95`)** | `118.82 ms` / `200.06 ms` | Benchmarked over `100` calls via FastAPI `TestClient`[cite: 29] |

## Repository Contents
* `Risk.ipynb` — End-to-end Google Colab notebook (data loading, feature engineering, LightGBM training, cost optimization, SHAP & PSI evaluation, and API benchmarking)[cite: 29].
* `app.py` — FastAPI microservice exposing `POST /score` and enforcing saved categorical/numeric schemas at inference time[cite: 29].
* `requirements.txt` — Python dependencies required to run the scoring API and notebook.

## Running the Project
1. **Run the Notebook (Google Colab):** Open `Risk.ipynb` on a T4 GPU runtime, set your Kaggle API credentials via environment variables/Colab Secrets (do not hardcode tokens in source), and run the cells sequentially[cite: 29].
2. **Start the Scoring API (after generating `.pkl` artifacts):**
   ```bash
   pip install -r requirements.txt
   uvicorn app:app --reload
   ```

Sample `POST /score` payload & response[cite: 29]:
```json
{
  "fraud_probability": 0.0615,
  "decision": "APPROVE"
}
```