"""
Inference script for TimesCLIP
"""
import torch
import yaml
import argparse
import numpy as np
from src.models.timesclip import create_timesclip_model
from src.preprocess.visualize import time_series_to_image
from src.preprocess.tokenize import patch_time_series


def load_config(config_path: str) -> dict:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    return config


def load_model(model_path: str, config: dict, device: torch.device) -> torch.nn.Module:
    """
    Load trained model from checkpoint
    
    Args:
        model_path: Path to model checkpoint
        config: Configuration dictionary
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    # Create model
    model = create_timesclip_model(config)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model


def preprocess_time_series(time_series: np.ndarray, config: dict) -> torch.Tensor:
    """
    Preprocess time series for inference
    
    Args:
        time_series: Input time series data
        config: Configuration dictionary
        
    Returns:
        Preprocessed tensor of shape [1, 1, L]
    """
    # Convert to tensor
    ts_tensor = torch.FloatTensor(time_series)
    
    # Ensure we have the right dimensions [B, N, L]
    # For a single univariate time series, we need to add batch and variable dimensions
    if ts_tensor.dim() == 1:
        # Shape: [L] -> [1, 1, L]
        ts_tensor = ts_tensor.unsqueeze(0).unsqueeze(0)
    elif ts_tensor.dim() == 2:
        # Shape: [N, L] -> [1, N, L]
        ts_tensor = ts_tensor.unsqueeze(0)
    
    return ts_tensor


def postprocess_predictions(predictions: torch.Tensor) -> np.ndarray:
    """
    Postprocess model predictions
    
    Args:
        predictions: Model predictions tensor
        
    Returns:
        Postprocessed predictions as numpy array
    """
    # Convert to numpy
    preds = predictions.detach().cpu().numpy()
    
    # Remove batch dimension if batch size is 1
    if preds.shape[0] == 1:
        preds = preds.squeeze(0)
    
    return preds


@torch.no_grad()
def predict(model: torch.nn.Module, 
           input_data: torch.Tensor, 
           device: torch.device) -> np.ndarray:
    """
    Make predictions using the trained model
    
    Args:
        model: Trained TimesCLIP model
        input_data: Preprocessed input data
        device: Device to run inference on
        
    Returns:
        Predictions as numpy array
    """
    # Move data to device
    input_data = input_data.to(device)
    
    # Forward pass
    output = model(input_data)
    predictions = output["predictions"]
    
    # Postprocess
    preds = postprocess_predictions(predictions)
    
    return preds


def main():
    """Main inference function"""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Run inference with TimesCLIP model')
    parser.add_argument('--config', type=str, required=True, 
                        help='Path to configuration file')
    parser.add_argument('--model', type=str, required=True, 
                        help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True, 
                        help='Path to input time series data (NumPy array)')
    parser.add_argument('--output', type=str, default='predictions.npy', 
                        help='Path to save predictions (default: predictions.npy)')
    parser.add_argument('--gpu', type=int, default=0, 
                        help='GPU device to use (default: 0)')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from {args.config}")
    
    # Setup device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, config, device)
    print("Model loaded successfully!")
    
    # Load input data
    print(f"Loading input data from {args.input}...")
    input_data = np.load(args.input)
    print(f"Input data shape: {input_data.shape}")
    
    # Preprocess data
    processed_data = preprocess_time_series(input_data, config)
    print(f"Processed data shape: {processed_data.shape}")
    
    # Make predictions
    print("Making predictions...")
    predictions = predict(model, processed_data, device)
    print(f"Predictions shape: {predictions.shape}")
    
    # Save predictions
    np.save(args.output, predictions)
    print(f"Predictions saved to {args.output}")
    
    # Print some statistics
    print("\nPrediction Statistics:")
    print(f"Mean: {np.mean(predictions):.4f}")
    print(f"Std: {np.std(predictions):.4f}")
    print(f"Min: {np.min(predictions):.4f}")
    print(f"Max: {np.max(predictions):.4f}")


if __name__ == "__main__":
    main()