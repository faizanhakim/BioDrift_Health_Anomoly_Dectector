from fastapi import FastAPI, HTTPException
import structlog
import torch
import torch.nn as nn
import numpy as np
import os
from src.schemas.wearable import DailyHealthPayload
from src.pipeline.preprocess import scale_biometrics
from src.models.autoencoder import BiometricAutoEncoder

app = FastAPI(title="BioDrift API")
logger = structlog.get_logger()

MODEL_PATH = "artifacts/weights.pt"

model = BiometricAutoEncoder(input_dim=3, hidden_dim=16)

if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    logger.info("pytorch_model_loaded_successfully")
else:
    raise FileNotFoundError(f"Missing {MODEL_PATH}. Run training first.")


def fetch_last_6_days(user_id: str) -> list[np.ndarray]:
    """
    MOCK DB: In production, this queries a fast key-value store (like Redis) 
    for the user's scaled data from the past 6 days.
    """
    logger.debug("fetching_historical_data", user_id=user_id)
    # Simulating 6 days of perfectly average (scaled to 0.0) data
    return [np.array([0.0, 0.0, 0.0], dtype=np.float32) for _ in range(6)]


@app.post("/api/v1/analyze")
async def analyze_biometrics(payload: DailyHealthPayload):
    try:
        today_scaled = scale_biometrics(
            payload.biometrics.resting_heart_rate,
            payload.biometrics.total_sleep_minutes,
            payload.biometrics.active_calories
        )
        
        history = fetch_last_6_days(payload.user_id)
        sequence_list = history + [today_scaled]
        
        sequence_array = np.array(sequence_list)
        
        input_tensor = torch.tensor(sequence_array).unsqueeze(0)
        
        with torch.no_grad():
            reconstruction = model(input_tensor)
            mse_loss = nn.functional.mse_loss(reconstruction, input_tensor).item()
        
        deviation_score = round(mse_loss * 100, 2) 
        
        is_anomaly = deviation_score > 5.0 
        status = "Baseline Shift Detected" if is_anomaly else "Within Normal Limits"

        logger.info(
            "user_analyzed", 
            user_id=payload.user_id, 
            score=deviation_score, 
            anomaly=is_anomaly
        )
        
        return {
            "deviation_score": deviation_score,
            "status": status,
            "requires_attention": is_anomaly
        }
        
    except Exception as e:
        logger.error("inference_pipeline_failed", error=str(e))
        raise HTTPException(status_code=500, detail="Inference Pipeline Failed")