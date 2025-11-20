#!/usr/bin/env python3
"""
ETTm1数据集加载器
按照论文标准加载和预处理数据
"""
import os
import pandas as pd
import numpy as np
import torch
from typing import Tuple
from sklearn.preprocessing import StandardScaler


def load_ett_data(data_path: str, 
                  seq_len: int = 96, 
                  pred_len: int = 96,
                  batch_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    加载ETTm1数据集并按照论文标准进行分割
    
    Args:
        data_path: 数据文件路径
        seq_len: 输入序列长度
        pred_len: 预测长度
        batch_size: 批次大小
        
    Returns:
        训练、验证、测试数据张量
    """
    # 检查文件是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    
    # 加载数据
    df = pd.read_csv(data_path)
    
    # 提取特征列（假设数据格式为：date, OT, HUFL, HULL, MUFL, MULL, LUFL, LULL）
    # 对于ETTm1，我们只使用OT（油温）作为单变量时间序列
    if 'OT' in df.columns:
        data = df['OT'].values.reshape(-1, 1)  # [T, 1]
    else:
        # 如果没有OT列，使用第二列（跳过日期列）
        data = df.iloc[:, 1].values.reshape(-1, 1)  # [T, 1]
    
    # 数据标准化（使用训练集统计信息）
    # 论文标准：前70%为训练集，中间10%为验证集，最后20%为测试集
    n = len(data)
    train_end = int(n * 0.7)
    val_end = int(n * 0.8)
    
    # 分割数据
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    # 使用训练集统计信息进行标准化
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    val_data = scaler.transform(val_data)
    test_data = scaler.transform(test_data)
    
    # 转换为PyTorch张量
    train_data = torch.from_numpy(train_data).float()
    val_data = torch.from_numpy(val_data).float()
    test_data = torch.from_numpy(test_data).float()
    
    # 重塑为3D张量 [1, N, T] 格式，其中N是变量数，T是时间步数
    train_data = train_data.permute(1, 0).unsqueeze(0)  # [1, 1, T]
    val_data = val_data.permute(1, 0).unsqueeze(0)     # [1, 1, T]
    test_data = test_data.permute(1, 0).unsqueeze(0)   # [1, 1, T]
    
    print(f"数据加载完成:")
    print(f"  训练集形状: {train_data.shape}")
    print(f"  验证集形状: {val_data.shape}")
    print(f"  测试集形状: {test_data.shape}")
    print(f"  数据范围: [{train_data.min():.4f}, {train_data.max():.4f}]")
    
    return train_data, val_data, test_data


def create_ett_dataloaders(data_path: str,
                          seq_len: int = 96,
                          pred_len: int = 96,
                          batch_size: int = 32,
                          window_norm: bool = True,
                          window_size: int = 96,
                          patch_len: int = 16,
                          stride: int = 8):
    """
    创建ETTm1数据集的数据加载器
    
    Args:
        data_path: 数据文件路径
        seq_len: 输入序列长度
        pred_len: 预测长度
        batch_size: 批次大小
        window_norm: 是否使用窗口归一化
        window_size: 窗口大小
        patch_len: 补丁长度
        stride: 步长
        
    Returns:
        训练、验证、测试数据加载器
    """
    from src.preprocess.dataset import create_data_loader
    
    # 加载数据
    train_data, val_data, test_data = load_ett_data(
        data_path=data_path,
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=batch_size
    )
    
    # 创建数据加载器
    train_loader = create_data_loader(
        data=train_data,
        targets=train_data,  # 自回归预测
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=batch_size,
        shuffle=True,
        window_norm=window_norm,
        window_size=window_size,
        patch_len=patch_len,
        stride=stride
    )
    
    val_loader = create_data_loader(
        data=val_data,
        targets=val_data,
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=batch_size,
        shuffle=False,
        window_norm=window_norm,
        window_size=window_size,
        patch_len=patch_len,
        stride=stride
    )
    
    test_loader = create_data_loader(
        data=test_data,
        targets=test_data,
        seq_len=seq_len,
        pred_len=pred_len,
        batch_size=batch_size,
        shuffle=False,
        window_norm=window_norm,
        window_size=window_size,
        patch_len=patch_len,
        stride=stride
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试数据加载
    data_path = "data/ETTm1.csv"
    if os.path.exists(data_path):
        train_data, val_data, test_data = load_ett_data(data_path)
        print("数据加载测试成功!")
    else:
        print(f"数据文件不存在: {data_path}")
        print("请确保ETTm1.csv文件位于data目录下")