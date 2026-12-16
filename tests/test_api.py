from app import create_app
from src.service import ModelService
from tests.conftest import tx


def test_health_and_dashboard(client):
    assert client.get("/api/health").status_code == 200
    page = client.get("/")
    assert page.status_code == 200 and b"/api/simulate" in page.data


def test_prediction_api_validates_and_records(client):
    response = client.post("/api/predict", json=tx())
    assert response.status_code == 200 and response.json["processing_status"] == "processed"
    assert client.get("/api/transactions").json["transactions"]
    assert client.get("/api/alerts").status_code == 200


def test_batch_endpoint(client):
    response = client.post("/api/predict/batch", json={"transactions": [tx()]})
    assert response.status_code == 200 and len(response.json["results"]) == 1


def test_invalid_request_and_simulation_endpoint(client):
    assert client.post("/api/predict", json=[]).status_code == 400
    assert client.post("/api/predict", json={"Time": 1}).status_code == 400
    assert client.post("/api/simulate", json={"count": 2, "seed": 4}).status_code == 200


def test_metrics_missing_artifact_response(tmp_path):
    client = create_app(ModelService(tmp_path / "missing.joblib")).test_client()
    assert client.get("/api/metrics").status_code == 503
