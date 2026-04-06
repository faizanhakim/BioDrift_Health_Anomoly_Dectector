import torch
from src.models.autoencoder import BiometricAutoEncoder

def test_autoencoder_tensor_shapes():
    batch_size, seq_len, features = 32, 7, 3
    dummy_input = torch.randn(batch_size, seq_len, features)
    model = BiometricAutoEncoder(features, 16)
    reconstruction = model(dummy_input)
    assert reconstruction.shape == dummy_input.shape, "Output shape must exactly match the input shape"