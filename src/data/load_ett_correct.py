#!/usr/bin/env python3
"""
ETTm1数据集加载器
按照论文标准加载和预处理ETTm1数据集
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional


def load_ett_data(data_path: str, seq_len: int = 96, pred_len: int = 96) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    加载ETTm1数据集并按论文标准分割
    
    Args:
        data_path: 数据文件路径
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        
    Returns:
        train_data, val_data, test_data: 训练、验证和测试数据 (torch.Tensor)
    """
    # 检查文件是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    
    # 加载数据
    df = pd.read_csv(data_path)
    
    # 检查数据格式
    if 'date' in df.columns:
        df = df.drop('date', axis=1)
    
    # 获取数据值
    data = df.values.astype(np.float32)
    
    # 按照论文标准分割数据集
    # 论文中ETTm1数据集分割: 0.6训练, 0.2验证, 0.2测试
    n = len(data)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    # 标准化数据（使用训练集的统计量）
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    val_data = scaler.transform(val_data)
    test_data = scaler.transform(test_data)
    
    # 转换为torch.Tensor，形状为[B, N, T]
    # B是批次数，N是变量数，T是时间步数
    # 对于ETTm1，N=7（7个变量）
    train_data = torch.from_numpy(train_data).transpose(0, 1).unsqueeze(0)  # [1, 7, T]
    val_data = torch.from_numpy(val_data).transpose(0, 1).unsqueeze(0)
    test_data = torch.from_numpy(test_data).transpose(0, 1).unsqueeze(0)
    
    print(f"数据集大小: 训练集 {train_data.shape}, 验证集 {val_data.shape}, 测试集 {test_data.shape}")
    
    return train_data, val_data, test_data


def create_ett_dataloaders(data_path: str, seq_len: int = 96, pred_len: int = 96,
                          batch_size: int = 32, eval_batch_size: int = 64,
                          window_norm: bool = True, window_size: int = 96,
                          patch_len: int = 16, stride: int = 8) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建ETTm1数据集的数据加载器
    
    Args:
        data_path: 数据文件路径
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        batch_size: 训练批量大小
        eval_batch_size: 评估批量大小
        window_norm: 是否使用窗口归一化
        window_size: 窗口大小
        patch_len: 补丁长度
        stride: 步长
        
    Returns:
        train_loader, val_loader, test_loader: 训练、验证和测试数据加载器
    """
    # 加载数据
    train_data, val_data, test_data = load_ett_data(
        data_path=data_path,
        seq_len=seq_len,
        pred_len=pred_len
    )
    
    # 创建数据加载器
    from src.preprocess.dataset import create_data_loader
    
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
        batch_size=eval_batch_size,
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
        batch_size=eval_batch_size,
        shuffle=False,
        window_norm=window_norm,
        window_size=window_size,
        patch_len=patch_len,
        stride=stride
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试数据加载
    data_path = "data/raw/ett/train/ETTm1.csv"
    if os.path.exists(data_path):
        train_loader, val_loader, test_loader = create_ett_dataloaders(data_path)
        print(f"训练批次数: {len(train_loader)}")
        print(f"验证批次数: {len(val_loader)}")
        print(f"测试批次数: {len(test_loader)}")
        
        # 检查一个批次的数据
        batch = next(iter(train_loader))
        if isinstance(batch, dict):
            print(f"批次数据类型: {type(batch)}")
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    print(f"{k}: {v.shape}")
        else:
            print(f"批次数据类型: {type(batch)}")
    else:
        print(f"数据文件不存在: {data_path}")
        print("请确保ETTm1.csv文件位于data/raw/ett/train/目录下")