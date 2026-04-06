from pydantic import BaseModel, Field
from datetime import date

class Biometrics(BaseModel):
    resting_heart_rate: float = Field(..., description="Resting heart rate in BPM")
    total_sleep_minutes: int = Field(..., description="Total minutes of sleep")
    active_calories: float = Field(..., description="Calories burned during activity")

class DailyHealthPayload(BaseModel):
    user_id: str
    date: date
    biometrics: Biometrics