"""
Visualization script for TimesCLIP results
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from typing import Optional


def plot_time_series_prediction(
    input_series: np.ndarray,
    true_values: Optional[np.ndarray] = None,
    predictions: Optional[np.ndarray] = None,
    title: str = "Time Series Prediction",
    variable_names: Optional[list] = None,
    save_path: Optional[str] = None
):
    """
    Plot time series prediction results
    
    Args:
        input_series: Input time series data
        true_values: True future values (optional)
        predictions: Model predictions (optional)
        title: Plot title
        variable_names: Names of variables (optional)
        save_path: Path to save the plot (optional)
    """
    # Handle different input shapes
    if input_series.ndim == 1:
        input_series = input_series.reshape(1, -1)
    elif input_series.ndim > 2:
        # If batch dimension exists, take first sample
        input_series = input_series[0] if input_series.shape[0] > 1 else input_series.squeeze(0)
    
    if true_values is not None:
        if true_values.ndim > 2:
            true_values = true_values[0] if true_values.shape[0] > 1 else true_values.squeeze(0)
    
    if predictions is not None:
        if predictions.ndim > 2:
            predictions = predictions[0] if predictions.shape[0] > 1 else predictions.squeeze(0)
    
    n_vars = input_series.shape[0]
    
    # Create subplots
    fig, axes = plt.subplots(n_vars, 1, figsize=(12, 4*n_vars))
    if n_vars == 1:
        axes = [axes]
    
    # Generate x-axis values
    input_len = input_series.shape[1]
    input_x = np.arange(input_len)
    
    for i in range(n_vars):
        ax = axes[i]
        
        # Plot input series
        ax.plot(input_x, input_series[i], label='Input', color='blue', linewidth=1)
        
        # Plot true values if provided
        if true_values is not None:
            pred_len = true_values.shape[1]
            pred_x = np.arange(input_len, input_len + pred_len)
            ax.plot(pred_x, true_values[i], label='True', color='green', linewidth=1)
        
        # Plot predictions if provided
        if predictions is not None:
            pred_len = predictions.shape[1]
            pred_x = np.arange(input_len, input_len + pred_len)
            ax.plot(pred_x, predictions[i], label='Predicted', color='red', linewidth=1)
            
            # Fill area between true and predicted values
            if true_values is not None:
                ax.fill_between(pred_x, true_values[i], predictions[i], alpha=0.3, color='red')
        
        # Formatting
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.set_title(f'{title} - Variable {i+1}' if variable_names is None else f'{title} - {variable_names[i]}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save or show plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_attention_weights(
    attention_weights: np.ndarray,
    variable_names: Optional[list] = None,
    title: str = "Attention Weights",
    save_path: Optional[str] = None
):
    """
    Plot attention weights
    
    Args:
        attention_weights: Attention weights matrix
        variable_names: Names of variables (optional)
        title: Plot title
        save_path: Path to save the plot (optional)
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    im = ax.imshow(attention_weights, cmap='Blues', aspect='auto')
    
    # Set ticks and labels
    if variable_names is not None:
        ax.set_xticks(range(len(variable_names)))
        ax.set_yticks(range(len(variable_names)))
        ax.set_xticklabels(variable_names, rotation=45, ha='right')
        ax.set_yticklabels(variable_names)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight')
    
    # Formatting
    ax.set_xlabel('Target Variables')
    ax.set_ylabel('Source Variables')
    ax.set_title(title)
    
    plt.tight_layout()
    
    # Save or show plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention weights plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    """Main visualization function"""
    parser = argparse.ArgumentParser(description='Visualize TimesCLIP results')
    parser.add_argument('--input', type=str, required=True, 
                        help='Path to input time series data (NumPy array)')
    parser.add_argument('--predictions', type=str, 
                        help='Path to predictions data (NumPy array)')
    parser.add_argument('--true', type=str, 
                        help='Path to true values data (NumPy array)')
    parser.add_argument('--output', type=str, default='timeseries_prediction.png', 
                        help='Path to save the plot (default: timeseries_prediction.png)')
    parser.add_argument('--title', type=str, default='Time Series Prediction', 
                        help='Plot title')
    
    args = parser.parse_args()
    
    # Load data
    input_series = np.load(args.input)
    print(f"Loaded input data with shape: {input_series.shape}")
    
    true_values = None
    if args.true:
        true_values = np.load(args.true)
        print(f"Loaded true values with shape: {true_values.shape}")
    
    predictions = None
    if args.predictions:
        predictions = np.load(args.predictions)
        print(f"Loaded predictions with shape: {predictions.shape}")
    
    # Plot results
    plot_time_series_prediction(
        input_series=input_series,
        true_values=true_values,
        predictions=predictions,
        title=args.title,
        save_path=args.output
    )


if __name__ == "__main__":
    main()