"""
Visualization module for converting time series to RGB images
"""
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from typing import Union, Tuple
import cv2

#滑动窗口归一化函数
def sliding_window_norm(x: torch.Tensor, window: int = 64) -> torch.Tensor:
    """
    Normalize time series using sliding window min-max normalization
    
    Args:
        x: Time series tensor of shape [B, T] or [T]
        window: Sliding window size
    
    Returns:
        Normalized time series tensor of same shape
    """
    if x.dim() == 1:
        x = x.unsqueeze(0)
    
    B, T = x.shape
    normalized = torch.zeros_like(x)
    
    for i in range(0, T, window):
        end_idx = min(i + window, T)
        window_data = x[:, i:end_idx]
        min_vals = torch.min(window_data, dim=1, keepdim=True)[0]
        max_vals = torch.max(window_data, dim=1, keepdim=True)[0]
        range_vals = max_vals - min_vals
        range_vals = torch.where(range_vals == 0, torch.ones_like(range_vals), range_vals)
        normalized[:, i:end_idx] = (window_data - min_vals) / range_vals
    
    return normalized


def plot_line_as_rgb_fast(x: torch.Tensor, color: int = 0, size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
    """
    快速时间序列转图像函数（使用OpenCV替代matplotlib）
    
    Args:
        x: 归一化时间序列张量 [B, T]
        color: 颜色索引 (0-5)
        size: 输出图像尺寸 (H, W)
    
    Returns:
        RGB图像张量 [B, 3, H, W]
    """
    B, T = x.shape
    H, W = size
    
    # 颜色调色板
    colors = [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
        (255, 0, 255),  # 洋红色
        (0, 255, 255),  # 青色
    ]
    
    # 限制值到[0, 1]
    x = torch.clamp(x, 0, 1)
    
    # 创建空白RGB图像
    device = x.device
    images = torch.zeros(B, 3, H, W, device=device)
    
    for b in range(B):
        # 使用OpenCV快速生成图像
        time_series_values = x[b].cpu().detach().numpy()
        
        # 创建空白图像
        img_np = np.zeros((H, W, 3), dtype=np.uint8)
        
        # 计算时间序列在图像中的位置
        x_coords = np.linspace(0, W - 1, T).astype(int)
        y_coords = (H - 1 - time_series_values * (H - 1)).astype(int)
        
        # 绘制线条
        for i in range(T - 1):
            cv2.line(img_np, 
                    (x_coords[i], y_coords[i]), 
                    (x_coords[i+1], y_coords[i+1]), 
                    colors[color], 2)
        
        # 转换为张量格式并移动到正确设备
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.to(device)  # 确保张量在正确设备上
        images[b] = img_tensor
    
    return images


def plot_line_as_rgb(x: torch.Tensor, color: int = 0, size: Tuple[int, int] = (224, 224), 
                    use_fast_method: bool = True) -> torch.Tensor:
    """
    时间序列转图像函数（支持快速和慢速两种方法）
    
    Args:
        x: 归一化时间序列张量 [B, T]
        color: 颜色索引 (0-5)
        size: 输出图像尺寸 (H, W)
        use_fast_method: 是否使用快速方法
    
    Returns:
        RGB图像张量 [B, 3, H, W]
    """
    if use_fast_method:
        return plot_line_as_rgb_fast(x, color, size)
    
    # 原始慢速方法（备用）
    B, T = x.shape
    H, W = size
    
    # 颜色调色板
    colors = [
        (255, 0, 0),    # 红色
        (0, 255, 0),    # 绿色
        (0, 0, 255),    # 蓝色
        (255, 255, 0),  # 黄色
        (255, 0, 255),  # 洋红色
        (0, 255, 255),  # 青色
    ]
    
    # 限制值到[0, 1]
    x = torch.clamp(x, 0, 1)
    
    # 创建空白RGB图像
    device = x.device
    images = torch.zeros(B, 3, H, W, device=device)
    
    # 慢速方法：逐像素处理
    for b in range(B):
        time_series_values = x[b].cpu().detach().numpy()
        
        for h in range(H):
            for w in range(W):
                idx = int((w / W) * T)
                if idx < T:
                    value = time_series_values[idx]
                    r = int(colors[color][0] * value)
                    g = int(colors[color][1] * value)
                    b_val = int(colors[color][2] * value)
                    images[b, 0, h, w] = r / 255.0
                    images[b, 1, h, w] = g / 255.0
                    images[b, 2, h, w] = b_val / 255.0
    
    return images


def time_series_to_image(x: torch.Tensor, color: int = 0, window: int = 64, size: Tuple[int, int] = (224, 224),
                       use_fast_method: bool = True) -> torch.Tensor:
    """
    完整流程：时间序列 -> 归一化 -> RGB图像
    
    Args:
        x: 时间序列张量 [B, T]
        color: 颜色索引 (0-5)
        window: 滑动窗口大小用于归一化
        size: 输出图像尺寸 (H, W)
        use_fast_method: 是否使用快速方法
    
    Returns:
        RGB图像张量 [B, 3, H, W]
    """
    # 归一化
    x_norm = sliding_window_norm(x, window)
    
    # 转换为图像
    image = plot_line_as_rgb(x_norm, color, size, use_fast_method)
    
    return image


if __name__ == "__main__":
    # Example usage
    B, T = 4, 96
    x = torch.randn(B, T)
    
    # Convert to images
    images = time_series_to_image(x, color=0)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {images.shape}")