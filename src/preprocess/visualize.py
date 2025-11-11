"""
Visualization module for converting time series to RGB images
"""
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from typing import Union, Tuple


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


def plot_line_as_rgb(x: torch.Tensor, color: int = 0, size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
    """
    Convert normalized time series to RGB image
    
    Args:
        x: Normalized time series tensor of shape [B, T]
        color: Color index for the line (0-5 for different colors)
        size: Output image size (height, width)
    
    Returns:
        RGB image tensor of shape [B, 3, H, W]
    """
    B, T = x.shape
    H, W = size
    
    # Define color palette
    colors = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Cyan
    ]
    
    # Clamp values to [0, 1]
    x = torch.clamp(x, 0, 1)
    
    # Create empty RGB images on the same device as input
    device = x.device
    images = torch.zeros(B, 3, H, W, device=device)
    
    # Convert each time series to image
    for b in range(B):
        # Create a matplotlib figure
        fig, ax = plt.subplots(figsize=(W/100, H/100), dpi=100)
        ax.plot(x[b].cpu().detach().numpy(), color=np.array(colors[color])/255.0)
        ax.set_xlim(0, T-1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
        # Convert to RGB image
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        
        # Convert to tensor and resize (make array writable)
        buf_copy = np.copy(buf)  # Create a writable copy
        img = torch.from_numpy(buf_copy).permute(2, 0, 1).float() / 255.0
        # Move to the same device as input
        img = img.to(device)
        images[b] = torch.nn.functional.interpolate(img.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False).squeeze(0)
    
    return images


def time_series_to_image(x: torch.Tensor, color: int = 0, window: int = 64, size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
    """
    Complete pipeline: time series -> normalized -> RGB image
    
    Args:
        x: Time series tensor of shape [B, T]
        color: Color index for the line (0-5)
        window: Sliding window size for normalization
        size: Output image size (height, width)
    
    Returns:
        RGB image tensor of shape [B, 3, H, W]
    """
    # Normalize
    x_norm = sliding_window_norm(x, window)
    
    # Convert to image
    image = plot_line_as_rgb(x_norm, color, size)
    
    return image


if __name__ == "__main__":
    # Example usage
    B, T = 4, 96
    x = torch.randn(B, T)
    
    # Convert to images
    images = time_series_to_image(x, color=0)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {images.shape}")