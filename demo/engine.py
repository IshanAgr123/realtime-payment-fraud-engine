"""Turns a made-up payment into model features, a fraud score and a decision."""

import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np

ARTIFACTS = Path(__file__).parent / "artifacts"
CONFIG = json.loads((ARTIFACTS / "config.json").read_text(encoding="utf-8"))
PROFILES = json.loads((ARTIFACTS / "profiles.json").read_text(encoding="utf-8"))
MODEL = lgb.Booster(model_file=str(ARTIFACTS / "model.txt"))

FEATURES = CONFIG["features"]
CODES = {col: {v: i for i, v in enumerate(vals)} for col, vals in CONFIG["categories"].items()}
REVIEW, BLOCK = CONFIG["policy"]["review_at"], CONFIG["policy"]["block_at"]
NAN = float("nan")

DEVICE_FEATURES = {"DeviceInfo", "DeviceType", "id_31", "cards_per_device", "devices_per_card"}
HISTORY_FEATURES = {
    "uid_prev_count", "uid_prev_amt_mean", "uid_prev_amt_std", "amt_to_prev_mean", "card1_time_diff",
}  # fmt: skip


def reason_group(feature):
    """Most dataset columns have hidden meanings, so reasons are shown per group."""
    if feature in DEVICE_FEATURES:
        return "Device and browser"
    if feature in HISTORY_FEATURES:
        return "Customer's payment history"
    if feature in {"TransactionAmt", "log_amt", "amt_cents"}:
        return "Payment amount"
    if feature in {"tx_hour", "tx_day"}:
        return "Time of payment"
    if "email" in feature:
        return "Email provider"
    if feature.startswith(("card", "addr", "dist")) or feature == "ProductCD":
        return "Card, address and payment type"
    if feature[0] == "C":
        return "Linked-account counts"
    if feature[0] == "D":
        return "Time since earlier activity"
    if feature[0] == "M":
        return "Name and address match checks"
    if feature.startswith("id_"):
        return "Identity and network signals"
    return "Other activity patterns"


GROUPS = [reason_group(f) for f in FEATURES]


def blend(payment_type, suspicion):
    """Mix the typical genuine and typical fraud pattern; suspicion runs from 0 to 1."""
    genuine, fraud = PROFILES["types"][payment_type]["genuine"], PROFILES["types"][payment_type]["fraud"]
    mixed = {}
    for col in genuine.keys() | fraud.keys():
        a, b = genuine.get(col), fraud.get(col)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            value = a + (b - a) * suspicion
            mixed[col] = round(value) if float(a).is_integer() and float(b).is_integer() else value
        else:
            chosen = b if suspicion >= 0.5 else a
            if chosen is not None:
                mixed[col] = chosen
    return mixed


def build_features(p):
    raw = blend(p["payment_type"], p["suspicion"] / 100)
    amount = float(np.float32(p["amount"]))
    count = p["previous_payments"]
    mean = float(p["usual_amount"]) if count else NAN
    raw |= {
        "TransactionAmt": amount,
        "ProductCD": p["payment_type"],
        "P_emaildomain": p["email"],
        "card6": p["card_type"],
        "tx_hour": p["hour"],
        "tx_day": 3,
        "log_amt": math.log1p(amount),
        "amt_cents": amount - math.floor(amount),
        "uid_prev_count": count,
        "uid_prev_amt_mean": mean,
        "uid_prev_amt_std": round(0.3 * mean, 2) if count > 1 else NAN,
        "amt_to_prev_mean": amount / (mean + 1e-5),
        "card1_time_diff": p["days_since_last"] * 86400 if count else NAN,
        "cards_per_email_domain": PROFILES["cards_per_email"][p["email"]],
    }
    if p["device"] == "Not recorded":
        for col in ("DeviceInfo", "DeviceType", "cards_per_device"):
            raw.pop(col, None)
        raw.pop("id_31", None)
    else:
        raw["DeviceInfo"] = p["device"]
        raw["cards_per_device"] = PROFILES["cards_per_device"][p["device"]]
        raw["devices_per_card"] = 1
    return raw


def to_row(raw):
    row = np.full((1, len(FEATURES)), np.nan, dtype=np.float32)
    for i, col in enumerate(FEATURES):
        value = raw.get(col)
        if col in CODES:
            value = CODES[col].get(value)
        if value is not None:
            row[0, i] = float(value)
    return row


def decide(score):
    if score >= BLOCK:
        return "BLOCK"
    return "REVIEW" if score >= REVIEW else "APPROVE"


def score_payment(p):
    row = to_row(build_features(p))
    score = float(MODEL.predict(row, num_threads=1)[0])
    impact = MODEL.predict(row, pred_contrib=True, num_threads=1)[0][:-1]
    totals = {}
    for group, value in zip(GROUPS, impact):
        totals[group] = totals.get(group, 0.0) + float(value)
    top = sorted(totals.items(), key=lambda item: -abs(item[1]))[:4]
    return {
        "fraud_score": round(score, 4),
        "decision": decide(score),
        "reasons": [{"signal": g, "effect": "raises" if v > 0 else "lowers"} for g, v in top],
    }
