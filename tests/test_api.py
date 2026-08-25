import pytest
import json
from api.app import app

@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "healthy"

def test_predict_valid_input(client):
    payload = {
        "age": 20, "attendance_rate": 85.0, "gpa": 3.2,
        "study_hours_per_week": 15, "assignments_submitted_pct": 90.0,
        "prior_failures": 0, "gender": "F", "family_income_band": "medium",
        "parental_education": "bachelors", "employment_status": "part_time",
        "internet_access": "yes"
    }
    response = client.post("/predict", data=json.dumps(payload), content_type="application/json")
    assert response.status_code == 200
    data = response.get_json()
    assert "prediction" in data
    assert data["prediction"]["risk_band"] in ["LOW", "MEDIUM", "HIGH"]

def test_predict_missing_fields(client):
    response = client.post("/predict", data=json.dumps({"age": 20}), content_type="application/json")
    assert response.status_code == 422

def test_predict_invalid_range(client):
    payload = {"age": 200, "attendance_rate": 85.0, "gpa": 3.2,
               "study_hours_per_week": 15, "assignments_submitted_pct": 90.0,
               "prior_failures": 0, "gender": "F", "family_income_band": "medium",
               "parental_education": "bachelors", "employment_status": "part_time",
               "internet_access": "yes"}
    response = client.post("/predict", data=json.dumps(payload), content_type="application/json")
    assert response.status_code == 422
