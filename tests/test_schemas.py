import pytest
from pydantic import ValidationError
from src.schemas.wearable import DailyHealthPayload

def test_valid_health_payload_parses_correctly():
    payload = {
        "user_id": "usr_9982",
        "date": "2023-10-01",
        "biometrics": {
            "resting_heart_rate": 55.0,
            "total_sleep_minutes": 420,
            "active_calories": 500 
        }
    }

    parsed = DailyHealthPayload(**payload)
    assert parsed.user_id == "usr_9982"
    assert parsed.biometrics.resting_heart_rate == 55.0

def test_missing_critical_biometrics_raises_error():
    payload = {
        "user_id": "usr_9982",
        "date": "2023-10-01",
        "biometrics": {
            "total_sleep_minutes": 420
            # Missing resting_heart_rate
        }
    }

    with pytest.raises(ValidationError):
        DailyHealthPayload(**payload)