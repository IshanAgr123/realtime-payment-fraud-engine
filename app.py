import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Real-Time Payment Fraud Scoring API")
model = joblib.load("fraud_lgbm.pkl")
features = joblib.load("features.pkl")
cat_dtypes = joblib.load("cat_dtypes.pkl")

class Transaction(BaseModel):
    data: dict

@app.post("/score")
def score_transaction(tx: Transaction):
    row = pd.DataFrame([tx.data]).reindex(columns=features)
    for col in features:
        if col in cat_dtypes:
            row[col] = row[col].astype(cat_dtypes[col])
        else:
            row[col] = pd.to_numeric(row[col], errors="coerce")
    prob = float(model.predict_proba(row)[0, 1])
    decision = "BLOCK" if prob >= 0.5 else "APPROVE"
    return {"fraud_probability": round(prob, 4), "decision": decision}
