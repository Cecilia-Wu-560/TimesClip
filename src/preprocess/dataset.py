"""
Dataset and DataLoader for TimesCLIP
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from .visualize import time_series_to_image
from .tokenize import patch_time_series, LayerNorm1D


class TimeSeriesDataset(Dataset):
    """
    Dataset class for time series data
    """
    def __init__(self, 
                 data: torch.Tensor, 
                 targets: torch.Tensor,
                 history_length: int = 96,
                 prediction_length: int = 96,
                 window_norm: int = 64,
                 patch_len: int = 16,
                 stride: int = 8):
        """
        Args:
            data: Time series data tensor of shape [B, N, T]
            targets: Target values tensor of shape [B, N, S]
            history_length: Length of historical data
            prediction_length: Length of prediction horizon
            window_norm: Window size for normalization
            patch_len: Length of each patch
            stride: Stride between patches
        """
        self.data = data
        self.targets = targets
        self.history_length = history_length
        self.prediction_length = prediction_length
        self.window_norm = window_norm
        self.patch_len = patch_len
        self.stride = stride
        
        # Layer normalization
        self.layer_norm = LayerNorm1D(history_length)
        
        # Tokenizer
        self.tokenizer = patch_time_series
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Get time series and target
        x = self.data[idx]  # [N, T]
        y = self.targets[idx]  # [N, S]
        
        # Debug: Print shapes
        # print(f"Data shape: {x.shape}")
        # print(f"Targets shape: {y.shape}")
        
        # Take historical data
        x_hist = x[:, -self.history_length:]  # [N, history_length]
        
        # Normalize
        x_norm = self.layer_norm(x_hist)  # [N, history_length]
        
        # Create patches
        x_patches = self.tokenizer(x_norm, self.patch_len, self.stride)  # [N, M, patch_len]
        
        # For TimesCLIP, we need to return the full time series for image conversion
        # The model will handle the image conversion internally
        return {
            'x': x_hist,  # [N, history_length] - This will be converted to images by the model
            'x_norm': x_norm,  # [N, history_length]
            'x_patches': x_patches,  # [N, M, patch_len]
            'y': y  # [N, prediction_length]
        }


def create_data_loader(dataset: TimeSeriesDataset, 
                       batch_size: int = 32, 
                       shuffle: bool = True, 
                       num_workers: int = 0) -> DataLoader:
    """
    Create DataLoader for time series dataset
    
    Args:
        dataset: TimeSeriesDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )


def load_m4_dataset(data_path: str, 
                    series_count: int = 1000) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load M4 dataset (placeholder implementation)
    
    Args:
        data_path: Path to M4 dataset
        series_count: Number of series to load
        
    Returns:
        Tuple of (data, targets) tensors
    """
    # This is a placeholder implementation
    # In practice, you would load the actual M4 dataset
    print(f"Loading M4 dataset from {data_path}")
    
    # Generate dummy data for demonstration
    B, N, T = series_count, 1, 500  # 1000 series, 1 variable each, 500 time points
    S = 96  # Prediction horizon
    
    # Generate synthetic time series data
    data = torch.randn(B, N, T)
    targets = torch.randn(B, N, S)
    
    print(f"Loaded data shape: {data.shape}")
    print(f"Loaded targets shape: {targets.shape}")
    
    return data, targets


if __name__ == "__main__":
    # Example usage
    # Load data (using dummy data for demonstration)
    data, targets = load_m4_dataset("data/raw/m4")
    
    # Create dataset
    dataset = TimeSeriesDataset(
        data=data,
        targets=targets,
        history_length=96,
        prediction_length=96,
        window_norm=64,
        patch_len=16,
        stride=8
    )
    
    # Create data loader
    dataloader = create_data_loader(dataset, batch_size=4, shuffle=True)
    
    # Test data loading
    for batch in dataloader:
        print("Batch data shapes:")
        for k, v in batch.items():
            print(f"  {k}: {v.shape}")
        break