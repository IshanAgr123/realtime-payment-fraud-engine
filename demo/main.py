"""Web app: GET / shows the demo page, POST /score scores a made-up payment."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import engine

app = FastAPI(title="Payment Fraud Scoring Demo")
PAGE = Path(__file__).parent / "static" / "index.html"


class Payment(BaseModel):
    payment_type: Literal["W", "C", "H"] = "H"
    amount: float = Field(60, gt=0, le=10_000)
    hour: int = Field(14, ge=0, le=23)
    card_type: Literal["debit", "credit"] = "debit"
    email: Literal["gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "anonymous.com"] = "gmail.com"
    device: Literal["Windows", "MacOS", "iOS Device", "Not recorded"] = "Windows"
    previous_payments: int = Field(0, ge=0, le=500)
    usual_amount: float = Field(60, gt=0, le=10_000)
    days_since_last: int = Field(7, ge=0, le=180)
    suspicion: int = Field(0, ge=0, le=100, description="0 = typical genuine pattern, 100 = typical fraud")


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(PAGE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {"policy": engine.CONFIG["policy"], "test_results": engine.CONFIG["test_results"]}


@app.post("/score")
def score(payment: Payment):
    return engine.score_payment(payment.model_dump())
