"""
Tokenization module for converting time series to patches
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeSeriesTokenizer(nn.Module):
    """
    Tokenize time series data into patches
    """
    def __init__(self, patch_len: int = 16, stride: int = 8):
        """
        Args:
            patch_len: Length of each patch
            stride: Stride between patches
        """
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Tokenize time series into patches
        
        Args:
            x: Time series tensor of shape [B, N, T] or [N, T]
            
        Returns:
            Patched tensor of shape [B, N, M, patch_len] or [N, M, patch_len]
            where M is the number of patches
        """
        # Debug: Print shape
        print(f"Tokenizer input shape: {x.shape}")
        
        # Handle both 2D and 3D input
        if x.dim() == 2:
            # Add batch dimension
            x = x.unsqueeze(0)  # [1, N, T]
            added_batch_dim = True
        else:
            added_batch_dim = False
            
        B, N, T = x.shape
        
        # Calculate number of patches
        M = (T - self.patch_len) // self.stride + 1
        
        # Unfold to create patches
        x_unfold = x.unfold(2, self.patch_len, self.stride)  # [B, N, M, patch_len]
        
        # Remove batch dimension if it was added
        if added_batch_dim:
            x_unfold = x_unfold.squeeze(0)  # [N, M, patch_len]
            
        return x_unfold


class LayerNorm1D(nn.Module):
    """
    Layer normalization for 3D tensors [B, N, T]
    """
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply layer normalization
        
        Args:
            x: Tensor of shape [B, N, T]
            
        Returns:
            Normalized tensor of same shape
        """
        return self.layer_norm(x)


def patch_time_series(x: torch.Tensor, patch_len: int = 16, stride: int = 8) -> torch.Tensor:
    """
    Patch time series data
    
    Args:
        x: Time series tensor of shape [B, N, T]
        patch_len: Length of each patch
        stride: Stride between patches
        
    Returns:
        Patched tensor of shape [B, N, M, patch_len]
    """
    tokenizer = TimeSeriesTokenizer(patch_len, stride)
    return tokenizer(x)


if __name__ == "__main__":
    # Example usage
    B, N, T = 2, 3, 96
    patch_len, stride = 16, 8
    
    # Create sample time series
    x = torch.randn(B, N, T)
    
    # Patch the time series
    patches = patch_time_series(x, patch_len, stride)
    print(f"Input shape: {x.shape}")
    print(f"Patch shape: {patches.shape}")
    
    # Test layer normalization
    ln = LayerNorm1D(T)
    x_norm = ln(x)
    print(f"Normalized shape: {x_norm.shape}")