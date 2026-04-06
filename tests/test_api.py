from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_score_readiness_endpoint():
    payload = {
        "user_id": "usr_9982",
        "date": "2023-10-01",
        "biometrics": {
            "resting_heart_rate": 60.0,
            "total_sleep_minutes": 480,
            "active_calories": 600
        }
    }
    
    response = client.post("/api/v1/analyze", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "deviation_score" in data
    assert "status" in data
    assert type(data["deviation_score"]) is float