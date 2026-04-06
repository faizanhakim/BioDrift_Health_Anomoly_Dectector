import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os
import structlog
from src.models.autoencoder import BiometricAutoEncoder

logger = structlog.get_logger()


CSV_PATH = "data/merged_data.csv"
SCALER_PATH = "artifacts/scaler.pkl"
MODEL_PATH = "artifacts/weights.pt"
FEATURES = ['RestingHeartRate', 'TotalMinutesAsleep', 'Calories']
SEQ_LENGTH = 7

def create_user_sequences(df: pd.DataFrame, scaled_data: np.ndarray, seq_length: int):
    """
    Creates 7-day sliding windows, ensuring sequences do NOT cross over different users.
    """
    df['Scaled_RHR'] = scaled_data[:, 0]
    df['Scaled_Sleep'] = scaled_data[:, 1]
    df['Scaled_Cals'] = scaled_data[:, 2]
    
    sequences = []
    
    for _, group in df.groupby('Id'):
        user_matrix = group[['Scaled_RHR', 'Scaled_Sleep', 'Scaled_Cals']].values
        
        if len(user_matrix) >= seq_length:
            for i in range(len(user_matrix) - seq_length + 1):
                sequences.append(user_matrix[i : i + seq_length])
                
    return np.array(sequences)

def train():
    logger.info("loading_dataset", path=CSV_PATH)
    df = pd.read_csv(CSV_PATH)
    
    logger.info("fitting_scaler")
    
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[FEATURES].values)
    
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    
    logger.info("generating_sequences", seq_length=SEQ_LENGTH)
    sequences = create_user_sequences(df, scaled_features, SEQ_LENGTH)
    
    # Convert to PyTorch tensors (batch_size, seq_length, features)
    tensor_data = torch.tensor(sequences, dtype=torch.float32)
    logger.info("tensor_shape", shape=list(tensor_data.shape))

    logger.info("initializing_model")
    model = BiometricAutoEncoder(input_dim=len(FEATURES), hidden_dim=16)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    epochs = 500
    batch_size = 32

    logger.info("starting_training_loop")
    model.train()
    
    for epoch in range(epochs):
        epoch_loss = 0
        
        # Mini-batch gradient descent
        for i in range(0, len(tensor_data), batch_size):
            batch = tensor_data[i : i + batch_size]
            
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            avg_loss = epoch_loss / (len(tensor_data) / batch_size)
            logger.info("epoch_complete", epoch=epoch+1, loss=round(avg_loss, 5))

    logger.info("saving_model_weights", path=MODEL_PATH)
    
    torch.save(model.state_dict(), MODEL_PATH)
    logger.info("training_pipeline_successful")

if __name__ == "__main__":
    train()