"""
Evaluation script for TimesCLIP
"""
import torch
import yaml
import argparse
import os
import numpy as np
from src.models.timesclip import create_timesclip_model
from src.utils.metrics import calculate_all_metrics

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

def main():
    """Main evaluation function"""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Evaluate TimesCLIP model')
    parser.add_argument('--config', type=str, required=True, 
                        help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained model checkpoint')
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
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, config, device)
    print("Model loaded successfully!")
    
    # For demonstration purposes, we'll create dummy evaluation data
    # In practice, you would load real test data here
    
    print("Running evaluation on dummy data...")
    
    # Create dummy test data
    batch_size = config["training"]["batch_size"]
    n_vars = 10  # Number of variables
    seq_len = config["data"]["history"]
    pred_len = config["data"]["horizon"]
    
    # Generate dummy data
    test_data = torch.randn(batch_size, n_vars, seq_len).to(device)
    test_targets = torch.randn(batch_size, n_vars, pred_len).to(device)
    
    # Run model on test data
    with torch.no_grad():
        output = model(test_data)
        predictions = output["predictions"]
    
    # Calculate metrics
    metrics = calculate_all_metrics(predictions, test_targets)
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    for metric_name, value in metrics.items():
        print(f"{metric_name.upper()}: {value:.4f}")
    
    print("\nEvaluation completed!")

if __name__ == "__main__":
    main()