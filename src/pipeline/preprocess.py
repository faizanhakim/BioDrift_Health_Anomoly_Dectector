import numpy as np
import joblib
import os
import structlog

logger = structlog.get_logger()

SCALER_PATH = "artifacts/scaler.pkl"

if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
    logger.info("scaler_loaded_successfully")
else:
    raise FileNotFoundError(f"Missing {SCALER_PATH}. Did you run the training script?")

def scale_biometrics(rhr: float, sleep_mins: int, calories: float) -> np.ndarray:
    """
    Transforms raw API data using the exact statistical distribution (mean/std) 
    learned during the training phase.
    """
    raw_data = np.array([[rhr, sleep_mins, calories]])
    
    scaled_data = scaler.transform(raw_data)[0]
    
    return scaled_data.astype(np.float32)