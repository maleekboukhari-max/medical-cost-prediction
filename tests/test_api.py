"""Tests automatisés de l'API Flask et du pipeline ML."""

import pytest

from app import app, load_artifacts


@pytest.fixture(scope="module")
def client():
    load_artifacts(auto_train=True)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_model_info_endpoint(client):
    res = client.get("/api/model-info")
    assert res.status_code == 200
    data = res.get_json()
    assert "metadata" in data
    assert "best_metrics" in data["metadata"]
    for metric in ("MAE", "MSE", "RMSE", "R2_test"):
        assert metric in data["metadata"]["best_metrics"]


def test_predict_valid_payload(client):
    payload = {
        "age": 35,
        "sex": "female",
        "bmi": 27.4,
        "children": 2,
        "smoker": "no",
        "region": "southeast",
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.get_json()
    assert isinstance(data["predicted_charges"], float)
    assert data["predicted_charges"] > 0
    assert "estimated_interval" in data
    assert "risk_profile" in data


def test_smoker_costs_more_than_nonsmoker(client):
    base = {
        "age": 45,
        "sex": "male",
        "bmi": 33.0,
        "children": 1,
        "region": "southeast",
    }
    non_smoker = client.post("/api/predict", json={**base, "smoker": "no"}).get_json()
    smoker = client.post("/api/predict", json={**base, "smoker": "yes"}).get_json()
    assert smoker["predicted_charges"] > non_smoker["predicted_charges"]


def test_predict_invalid_payload(client):
    res = client.post("/api/predict", json={"age": 12, "smoker": "invalid"})
    assert res.status_code == 400
    data = res.get_json()
    assert "error" in data
    assert "details" in data
