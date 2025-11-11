"""
Evaluation Metrics for Time Series Forecasting
"""
import torch
import numpy as np
from typing import Union


def mse(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """
    Mean Squared Error
    
    Args:
        y_pred: Predicted values
        y_true: True values
        
    Returns:
        MSE value
    """
    return torch.mean((y_pred - y_true) ** 2).item()


def mae(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """
    Mean Absolute Error
    
    Args:
        y_pred: Predicted values
        y_true: True values
        
    Returns:
        MAE value
    """
    return torch.mean(torch.abs(y_pred - y_true)).item()


def rmse(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """
    Root Mean Squared Error
    
    Args:
        y_pred: Predicted values
        y_true: True values
        
    Returns:
        RMSE value
    """
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2)).item()


def mape(y_pred: torch.Tensor, y_true: torch.Tensor, epsilon: float = 1e-8) -> float:
    """
    Mean Absolute Percentage Error
    
    Args:
        y_pred: Predicted values
        y_true: True values
        epsilon: Small value to prevent division by zero
        
    Returns:
        MAPE value
    """
    diff = torch.abs((y_true - y_pred) / torch.clamp(torch.abs(y_true), min=epsilon))
    return torch.mean(diff).item() * 100


def smape(y_pred: torch.Tensor, y_true: torch.Tensor, epsilon: float = 1e-8) -> float:
    """
    Symmetric Mean Absolute Percentage Error
    
    Args:
        y_pred: Predicted values
        y_true: True values
        epsilon: Small value to prevent division by zero
        
    Returns:
        sMAPE value
    """
    numerator = torch.abs(y_pred - y_true)
    denominator = (torch.abs(y_true) + torch.abs(y_pred)) / 2
    diff = numerator / torch.clamp(denominator, min=epsilon)
    return torch.mean(diff).item() * 100


def mase(y_pred: torch.Tensor, y_true: torch.Tensor, y_hist: torch.Tensor) -> float:
    """
    Mean Absolute Scaled Error
    
    Args:
        y_pred: Predicted values
        y_true: True values
        y_hist: Historical values for scaling
        
    Returns:
        MASE value
    """
    # Naive forecast error (shifted by one)
    naive_forecast = y_hist[:, :-1]
    actual_values = y_hist[:, 1:]
    mae_naive = torch.mean(torch.abs(actual_values - naive_forecast))
    
    # MAE of predictions
    mae_pred = torch.mean(torch.abs(y_true - y_pred))
    
    # MASE
    return (mae_pred / mae_naive).item()


def nd(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """
    Normalized Deviation
    
    Args:
        y_pred: Predicted values
        y_true: True values
        
    Returns:
        ND value
    """
    return (torch.sum(torch.abs(y_pred - y_true)) / torch.sum(torch.abs(y_true))).item()


def rho_risk(y_pred: torch.Tensor, y_true: torch.Tensor, quantile: float = 0.5) -> float:
    """
    Quantile Risk (Rho-risk)
    
    Args:
        y_pred: Predicted values
        y_true: True values
        quantile: Quantile level
        
    Returns:
        Rho-risk value
    """
    diff = y_true - y_pred
    indicator = (diff > 0).float()
    rho_loss = torch.max(quantile * diff, (quantile - 1) * diff)
    return torch.mean(rho_loss).item()


def calculate_all_metrics(y_pred: torch.Tensor, y_true: torch.Tensor) -> dict:
    """
    Calculate all metrics
    
    Args:
        y_pred: Predicted values
        y_true: True values
        
    Returns:
        Dictionary containing all metrics
    """
    return {
        "MSE": mse(y_pred, y_true),
        "MAE": mae(y_pred, y_true),
        "RMSE": rmse(y_pred, y_true),
        "MAPE": mape(y_pred, y_true),
        "sMAPE": smape(y_pred, y_true),
        "ND": nd(y_pred, y_true)
    }


if __name__ == "__main__":
    # Example usage
    # Create sample data
    y_true = torch.randn(32, 10, 24)  # [Batch, Variables, Pred_Length]
    y_pred = y_true + 0.1 * torch.randn_like(y_true)  # Add some noise
    
    # Calculate individual metrics
    print(f"MSE: {mse(y_pred, y_true):.4f}")
    print(f"MAE: {mae(y_pred, y_true):.4f}")
    print(f"RMSE: {rmse(y_pred, y_true):.4f}")
    print(f"MAPE: {mape(y_pred, y_true):.4f}")
    print(f"sMAPE: {smape(y_pred, y_true):.4f}")
    print(f"ND: {nd(y_pred, y_true):.4f}")
    
    # Calculate all metrics
    metrics = calculate_all_metrics(y_pred, y_true)
    print("\nAll metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")