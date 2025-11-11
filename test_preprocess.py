"""
Test preprocessing script for debugging
"""
import torch
import yaml
import argparse
import os
import numpy as np
from src.preprocess.visualize import time_series_to_image
from src.preprocess.tokenize import patch_time_series

def test_preprocessing():
    """Test preprocessing with a simple example"""
    print("Testing preprocessing functions...")
    
    # Create a simple time series
    series = np.sin(np.linspace(0, 4*np.pi, 100)) + 0.1 * np.random.randn(100)
    series_tensor = torch.FloatTensor(series).unsqueeze(0).unsqueeze(0)  # [1, 1, 100]
    print(f"Series tensor shape: {series_tensor.shape}")
    
    # Test image conversion
    try:
        x_hist_squeezed = series_tensor.squeeze(0)  # [1, 100]
        image = time_series_to_image(x_hist_squeezed, color=0, window=64)
        print(f"Image shape: {image.shape}")
        print("Image conversion successful!")
    except Exception as e:
        print(f"Error in image conversion: {e}")
        return False
    
    # Test tokenization
    try:
        patches = patch_time_series(series_tensor, patch_len=16, stride=8)  # [1, 1, M, 16]
        print(f"Patches shape: {patches.shape}")
        print("Tokenization successful!")
    except Exception as e:
        print(f"Error in tokenization: {e}")
        return False
    
    print("All tests passed!")
    return True

if __name__ == "__main__":
    test_preprocessing()