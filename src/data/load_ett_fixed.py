#!/usr/bin/env python3
"""
修复的ETTm1数据加载器
解决双重归一化和预测尺度问题
"""
import os
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess.window_norm import WindowNormalization


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_ett_data_fixed(data_path: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    加载ETTm1数据集，使用论文标准的数据预处理
    
    Args:
        data_path: 数据文件路径
        
    Returns:
        train_data, val_data, test_data: 训练、验证和测试数据张量
    """
    logger = logging.getLogger(__name__)
    
    # 读取数据
    df = pd.read_csv(data_path)
    
    # 提取数值列（排除日期列）
    if 'date' in df.columns:
        data = df.drop(columns=['date']).values.astype(np.float32)
    else:
        data = df.values.astype(np.float32)
    
    # 按照论文标准分割数据集
    # 论文中ETTm1数据集分割: 0.6训练, 0.2验证, 0.2测试
    n = len(data)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    logger.info(f"数据集分割: 训练集{len(train_data)}, 验证集{len(val_data)}, 测试集{len(test_data)}")
    
    # 仅使用窗口归一化，不使用全局标准化
    # 这样可以避免双重归一化问题
    
    # 转换为torch.Tensor，形状为[N, T]
    # 对于ETTm1，N=7（7个变量）
    train_data = torch.from_numpy(train_data).transpose(0, 1)  # [7, T]
    val_data = torch.from_numpy(val_data).transpose(0, 1)
    test_data = torch.from_numpy(test_data).transpose(0, 1)
    
    logger.info(f"最终数据形状: 训练集 {train_data.shape}, 验证集 {val_data.shape}, 测试集 {test_data.shape}")
    
    # 检查数据范围和分布
    logger.info(f"训练数据范围: [{train_data.min():.4f}, {train_data.max():.4f}]")
    logger.info(f"训练数据均值: {train_data.mean():.4f}, 标准差: {train_data.std():.4f}")
    
    return train_data, val_data, test_data


class FixedTimeSeriesDataset(Dataset):
    """
    修复的时间序列数据集类
    解决双重归一化和预测尺度问题
    """
    def __init__(self, 
                 data: torch.Tensor, 
                 seq_len: int = 96,
                 pred_len: int = 96,
                 window_norm: bool = True,
                 window_size: int = 96):
        """
        Args:
            data: 时间序列数据张量，形状为 [N, T]
            seq_len: 输入序列长度
            pred_len: 预测序列长度
            window_norm: 是否使用窗口归一化
            window_size: 窗口大小
        """
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.window_norm = window_norm
        self.window_size = window_size
        
        # 计算有效样本数
        self.N, self.T = data.shape
        self.total_len = seq_len + pred_len
        self.num_samples = max(0, self.T - self.total_len + 1)
        
        # 论文标准：窗口归一化
        if window_norm:
            self.normalizer = WindowNormalization(window_size=window_size)
        
        logger = logging.getLogger(__name__)
        logger.info(f"数据集初始化: 数据形状{data.shape}, 序列长度{seq_len}, 预测长度{pred_len}")
        logger.info(f"有效样本数: {self.num_samples}")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 提取时间窗口
        start = idx
        end = idx + self.total_len
        
        # 获取完整序列
        full_sequence = self.data[:, start:end]  # [N, seq_len+pred_len]
        
        # 分割输入和目标
        x = full_sequence[:, :self.seq_len]  # [N, seq_len]
        y = full_sequence[:, self.seq_len:]   # [N, pred_len]
        
        # 论文标准：窗口归一化
        if self.window_norm:
            x_norm = self.normalizer(x.unsqueeze(0)).squeeze(0)  # [N, seq_len]
        else:
            x_norm = x
        
        return {
            'x': x,        # 原始数据，用于图像转换
            'x_norm': x_norm,  # 归一化数据，用于文本编码
            'y': y         # 目标数据（原始尺度）
        }


def create_fixed_dataloaders(data_path: str, seq_len: int = 96, pred_len: int = 96,
                            batch_size: int = 32, eval_batch_size: int = 64,
                            window_norm: bool = True, window_size: int = 96,
                            num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建修复的ETTm1数据集的数据加载器
    
    Args:
        data_path: 数据文件路径
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        batch_size: 训练批量大小
        eval_batch_size: 评估批量大小
        window_norm: 是否使用窗口归一化
        window_size: 窗口大小
        num_workers: 数据加载进程数
        
    Returns:
        train_loader, val_loader, test_loader: 训练、验证和测试数据加载器
    """
    logger = logging.getLogger(__name__)
    
    # 加载数据
    train_data, val_data, test_data = load_ett_data_fixed(data_path=data_path)
    
    # 创建数据集
    train_dataset = FixedTimeSeriesDataset(
        data=train_data,
        seq_len=seq_len,
        pred_len=pred_len,
        window_norm=window_norm,
        window_size=window_size
    )
    
    val_dataset = FixedTimeSeriesDataset(
        data=val_data,
        seq_len=seq_len,
        pred_len=pred_len,
        window_norm=window_norm,
        window_size=window_size
    )
    
    test_dataset = FixedTimeSeriesDataset(
        data=test_data,
        seq_len=seq_len,
        pred_len=pred_len,
        window_norm=window_norm,
        window_size=window_size
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # 确保批次大小一致
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    logger.info(f"数据加载器创建完成:")
    logger.info(f"  训练集: {len(train_dataset)}样本, {len(train_loader)}批次")
    logger.info(f"  验证集: {len(val_dataset)}样本, {len(val_loader)}批次")
    logger.info(f"  测试集: {len(test_dataset)}样本, {len(test_loader)}批次")
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 设置日志
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # 测试数据加载
    data_path = "data/raw/ett/train/ETTm1.csv"
    if os.path.exists(data_path):
        train_loader, val_loader, test_loader = create_fixed_dataloaders(data_path)
        
        # 测试一个批次
        batch = next(iter(train_loader))
        logger.info(f"训练批次形状: x={batch['x'].shape}, x_norm={batch['x_norm'].shape}, y={batch['y'].shape}")
    else:
        logger.warning(f"数据文件不存在: {data_path}")