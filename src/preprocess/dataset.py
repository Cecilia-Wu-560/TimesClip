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
from .window_norm import WindowNormalization, WindowNormDatasetWrapper


class TimeSeriesDataset(Dataset):
    """
    Dataset class for time series data
    """
    def __init__(self, 
                 data: torch.Tensor, 
                 targets: torch.Tensor,
                 history_length: int = 96,
                 prediction_length: int = 96,
                 window_norm: bool = True,
                 window_size: int = 96,
                 patch_len: int = 16,
                 stride: int = 8):
        """
        Args:
            data: Time series data tensor of shape [B, N, T]
            targets: Target values tensor of shape [B, N, S]
            history_length: Length of historical data
            prediction_length: Length of prediction horizon
            window_norm: Whether to use window normalization (论文标准方法)
            window_size: Window size for normalization
            patch_len: Length of each patch
            stride: Stride between patches
        """
        self.data = data
        self.targets = targets
        self.history_length = history_length
        self.prediction_length = prediction_length
        self.window_norm = window_norm
        self.window_size = window_size
        self.patch_len = patch_len
        self.stride = stride
        
        # 论文标准：窗口归一化
        if window_norm:
            self.normalizer = WindowNormalization(window_size=window_size)
        else:
            # 备用：Layer normalization
            self.normalizer = LayerNorm1D(history_length)
        
        # Tokenizer
        self.tokenizer = patch_time_series
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Get time series and target
        # Handle single batch case: data shape is [1, N, T]
        if self.data.dim() == 3 and self.data.size(0) == 1:
            x = self.data[0]  # [N, T]
            y = self.targets[0]  # [N, T] (same as data for autoregressive prediction)
        else:
            x = self.data[idx]  # [N, T]
            y = self.targets[idx]  # [N, T]
        
        # Debug: Print shapes
        # print(f"Data shape: {x.shape}")
        # print(f"Targets shape: {y.shape}")
        
        # Take historical data for input
        x_hist = x[:, -self.history_length:]  # [N, history_length]
        
        # Take future data for prediction target
        # For autoregressive prediction, we predict the next prediction_length steps
        y_target = y[:, -self.prediction_length:]  # [N, prediction_length]
        
        # 论文标准：窗口归一化
        x_norm = self.normalizer(x_hist)  # [N, history_length]
        
        # Create patches
        x_patches = self.tokenizer(x_norm, self.patch_len, self.stride)  # [N, M, patch_len]
        
        # For TimesCLIP, we need to return the full time series for image conversion
        # The model will handle the image conversion internally
        return {
            'x': x_hist,  # [N, history_length] - This will be converted to images by the model
            'x_norm': x_norm,  # [N, history_length]
            'x_patches': x_patches,  # [N, M, patch_len]
            'y': y_target  # [N, prediction_length]
        }


def create_data_loader(data: torch.Tensor,
                       targets: torch.Tensor,
                       seq_len: int = 96,
                       pred_len: int = 96,
                       batch_size: int = 32,
                       shuffle: bool = True,
                       num_workers: int = 0,
                       window_norm: bool = True,
                       window_size: int = 96,
                       patch_len: int = 16,
                       stride: int = 8) -> DataLoader:
    """
    Create DataLoader for time series dataset
    
    Args:
        data: Time series data tensor
        targets: Target values tensor
        seq_len: Input sequence length
        pred_len: Prediction length
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        window_norm: Whether to use window normalization (论文标准方法)
        window_size: Window size for normalization
        patch_len: Length of each patch
        stride: Stride between patches
        
    Returns:
        DataLoader instance
    """
    dataset = TimeSeriesDataset(
        data=data,
        targets=targets,
        history_length=seq_len,
        prediction_length=pred_len,
        window_norm=window_norm,
        window_size=window_size,
        patch_len=patch_len,
        stride=stride
    )
    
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


def load_dataset_with_cache(dataset_name: str, data_type: str = "train", 
                           cache_dir: str = "data/cache") -> torch.Tensor:
    """
    带缓存的数据加载函数
    
    Args:
        dataset_name: 数据集名称
        data_type: 数据类型 (train/val/test)
        cache_dir: 缓存目录
        
    Returns:
        数据张量
    """
    import os
    from pathlib import Path
    
    # 创建缓存目录
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    
    # 缓存文件名
    cache_file = cache_path / f"{dataset_name}_{data_type}.pt"
    
    # 检查缓存是否存在
    if cache_file.exists():
        print(f"📦 从缓存加载数据: {cache_file}")
        return torch.load(cache_file)
    
    # 原始数据加载逻辑
    if dataset_name.startswith("ett"):
        data_path = os.path.join("data", "raw", "ett", data_type)
    else:
        data_path = os.path.join("data", "raw", dataset_name, data_type)
    
    if not os.path.exists(data_path):
        print(f"原始数据未找到: {data_path}")
        return None
    
    csv_files = sorted([f for f in os.listdir(data_path) if f.endswith('.csv')])
    if not csv_files:
        print(f"无CSV文件: {data_path}")
        return None
    
    # 查找匹配的数据集文件
    matching_files = [f for f in csv_files if dataset_name.lower() in f.lower()]
    if not matching_files:
        print(f"未找到 {dataset_name} 的CSV文件")
        return None
    
    csv_file = matching_files[0]
    file_path = os.path.join(data_path, csv_file)
    
    import pandas as pd
    df = pd.read_csv(file_path)
    
    # 转换为张量格式 [B, N, T]
    data_values = df.iloc[:, 1:].values.astype('float32').T
    data_tensor = torch.from_numpy(data_values).unsqueeze(0)
    
    # 保存到缓存
    torch.save(data_tensor, cache_file)
    print(f"💾 数据已缓存: {cache_file}")
    
    return data_tensor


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