import engine
import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def score(**changes):
    response = client.post("/score", json=changes)
    assert response.status_code == 200
    return response.json()


def test_example_payments_reach_every_decision():
    regular = score(payment_type="W", device="Not recorded", previous_payments=12)
    assert regular["decision"] == "APPROVE"
    assert score(suspicion=10)["decision"] == "APPROVE"
    assert score(previous_payments=12, suspicion=30)["decision"] == "REVIEW"
    assert score(payment_type="C", card_type="credit", suspicion=70)["decision"] == "BLOCK"


def test_cutoffs():
    assert engine.REVIEW < engine.BLOCK
    assert engine.decide(engine.REVIEW - 1e-6) == "APPROVE"
    assert engine.decide(engine.REVIEW) == "REVIEW"
    assert engine.decide(engine.BLOCK) == "BLOCK"


@pytest.mark.parametrize("bad", [{"amount": -5}, {"hour": 24}, {"email": "x"}, {"suspicion": 101}])
def test_invalid_input_is_rejected(bad):
    assert client.post("/score", json=bad).status_code == 422


def test_every_category_sent_to_the_model_is_known():
    for kind in "WCH":
        for level in (0, 1):
            for col, value in engine.blend(kind, level).items():
                assert col not in engine.CODES or value in engine.CODES[col], (col, value)


def test_pages():
    assert client.get("/health").json() == {"status": "ok"}
    assert "Payment fraud scoring" in client.get("/").text
    assert client.get("/model-info").status_code == 200
