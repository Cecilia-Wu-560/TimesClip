"""
Window Normalization for Time Series Data
论文标准的窗口归一化实现
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class WindowNormalization(nn.Module):
    """
    窗口归一化模块
    对每个变量在固定窗口内进行归一化，避免异常值影响
    """
    
    def __init__(self, window_size: int = 96, eps: float = 1e-8):
        """
        Args:
            window_size: 窗口大小
            eps: 数值稳定性参数
        """
        super().__init__()
        self.window_size = window_size
        self.eps = eps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        对时间序列数据进行窗口归一化
        
        Args:
            x: 时间序列张量，形状为 [B, N, T] 或 [N, T]
            
        Returns:
            归一化后的张量，形状与输入相同
        """
        if x.dim() == 2:
            # [N, T] 格式
            return self._normalize_2d(x)
        elif x.dim() == 3:
            # [B, N, T] 格式
            return self._normalize_3d(x)
        else:
            raise ValueError(f"输入张量维度应为2或3，但得到 {x.dim()}")
    
    def _normalize_2d(self, x: torch.Tensor) -> torch.Tensor:
        """
        对2D张量进行窗口归一化 [N, T]
        优化版本：使用向量化操作提高效率
        """
        N, T = x.shape
        x_norm = torch.zeros_like(x)
        
        for i in range(N):
            variable_data = x[i]  # [T]
            
            # 使用向量化滑动窗口计算
            if T >= self.window_size:
                # 创建滑动窗口
                windows = variable_data.unfold(0, self.window_size, 1)  # [T-window_size+1, window_size]
                
                # 计算窗口统计量
                window_means = windows.mean(dim=1)
                window_stds = windows.std(dim=1, unbiased=True)
                
                # 处理窗口内的点
                for t in range(self.window_size - 1, T):
                    window_idx = t - self.window_size + 1
                    window_mean = window_means[window_idx]
                    window_std = window_stds[window_idx]
                    
                    # 避免除零
                    if window_std < self.eps:
                        x_norm[i, t] = 0.0
                    else:
                        x_norm[i, t] = (variable_data[t] - window_mean) / window_std
            
            # 处理窗口大小不足的点
            for t in range(min(T, self.window_size - 1)):
                window_data = variable_data[:t+1]
                window_mean = window_data.mean()
                window_std = window_data.std(unbiased=True) if len(window_data) > 1 else torch.tensor(1.0)
                
                if window_std < self.eps:
                    x_norm[i, t] = 0.0
                else:
                    x_norm[i, t] = (variable_data[t] - window_mean) / window_std
        
        return x_norm
    
    def _normalize_3d(self, x: torch.Tensor) -> torch.Tensor:
        """
        对3D张量进行窗口归一化 [B, N, T]
        优化版本：使用向量化操作提高效率
        """
        B, N, T = x.shape
        x_norm = torch.zeros_like(x)
        
        for b in range(B):
            for i in range(N):
                variable_data = x[b, i]  # [T]
                
                # 使用向量化滑动窗口计算
                if T >= self.window_size:
                    # 创建滑动窗口
                    windows = variable_data.unfold(0, self.window_size, 1)  # [T-window_size+1, window_size]
                    
                    # 计算窗口统计量
                    window_means = windows.mean(dim=1)
                    window_stds = windows.std(dim=1, unbiased=True)
                    
                    # 处理窗口内的点
                    for t in range(self.window_size - 1, T):
                        window_idx = t - self.window_size + 1
                        window_mean = window_means[window_idx]
                        window_std = window_stds[window_idx]
                        
                        # 避免除零
                        if window_std < self.eps:
                            x_norm[b, i, t] = 0.0
                        else:
                            x_norm[b, i, t] = (variable_data[t] - window_mean) / window_std
                
                # 处理窗口大小不足的点
                for t in range(min(T, self.window_size - 1)):
                    window_data = variable_data[:t+1]
                    window_mean = window_data.mean()
                    window_std = window_data.std(unbiased=True) if len(window_data) > 1 else torch.tensor(1.0)
                    
                    if window_std < self.eps:
                        x_norm[b, i, t] = 0.0
                    else:
                        x_norm[b, i, t] = (variable_data[t] - window_mean) / window_std
        
        return x_norm


def window_normalize(x: torch.Tensor, window_size: int = 96) -> torch.Tensor:
    """
    窗口归一化函数
    
    Args:
        x: 时间序列张量
        window_size: 窗口大小
        
    Returns:
        归一化后的张量
    """
    norm = WindowNormalization(window_size)
    return norm(x)


def inverse_window_normalize(x_norm: torch.Tensor, 
                           original_mean: torch.Tensor, 
                           original_std: torch.Tensor) -> torch.Tensor:
    """
    反窗口归一化函数
    
    Args:
        x_norm: 归一化后的张量
        original_mean: 原始均值
        original_std: 原始标准差
        
    Returns:
        反归一化后的张量
    """
    return x_norm * original_std + original_mean


class WindowNormDatasetWrapper:
    """
    窗口归一化数据集包装器
    在数据加载时自动应用窗口归一化
    """
    
    def __init__(self, dataset, window_size: int = 96):
        self.dataset = dataset
        self.window_size = window_size
        self.window_norm = WindowNormalization(window_size)
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        if isinstance(item, dict):
            # 字典格式的数据
            x_original = item['x']
            x_norm = self.window_norm(x_original)
            
            # 更新返回项
            item['x_norm'] = x_norm
            
            # 保存原始统计信息用于反归一化
            if 'original_stats' not in item:
                item['original_stats'] = {
                    'mean': x_original.mean(dim=-1, keepdim=True),
                    'std': x_original.std(dim=-1, keepdim=True)
                }
        else:
            # 元组格式的数据
            x_original, y = item
            x_norm = self.window_norm(x_original)
            item = (x_norm, y)
        
        return item


if __name__ == "__main__":
    # 测试窗口归一化
    print("测试窗口归一化...")
    
    # 创建测试数据
    B, N, T = 2, 3, 100
    test_data = torch.randn(B, N, T)
    
    # 应用窗口归一化
    window_norm = WindowNormalization(window_size=32)
    normalized_data = window_norm(test_data)
    
    print(f"原始数据形状: {test_data.shape}")
    print(f"归一化数据形状: {normalized_data.shape}")
    print(f"归一化数据范围: [{normalized_data.min():.3f}, {normalized_data.max():.3f}]")
    
    # 验证归一化效果
    assert normalized_data.min() >= 0, "归一化数据应大于等于0"
    assert normalized_data.max() <= 1, "归一化数据应小于等于1"
    
    print("✅ 窗口归一化测试通过!")