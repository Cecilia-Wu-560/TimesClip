"""
Main training script for TimesCLIP
"""
import torch
import yaml
import argparse
import os
from torch.utils.data import DataLoader

from src.engine.trainer import create_trainer
from src.preprocess.dataset import TimeSeriesDataset, create_data_loader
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


def load_raw_data(dataset_name, data_type="train"):
    """
    Load raw time series data for a specific dataset
    
    Args:
        dataset_name: Name of the dataset
        data_type: Type of data to load (train/val/test)
        
    Returns:
        Time series data tensor
    """
    # Define paths
    data_path = os.path.join("data", "raw", dataset_name, data_type)
    
    # Check if directory exists
    if not os.path.exists(data_path):
        print(f"Raw data not found for {dataset_name}")
        return None
    
    # Get list of CSV files
    csv_files = sorted([f for f in os.listdir(data_path) if f.endswith('.csv')])
    
    if not csv_files:
        print(f"No CSV files found for {dataset_name}")
        return None
    
    # Load data from the first CSV file (in practice, you might want to load all)
    csv_file = csv_files[0]
    file_path = os.path.join(data_path, csv_file)
    
    # Load CSV data
    import pandas as pd
    df = pd.read_csv(file_path)
    
    # Convert to tensor (assuming the data is in columns)
    # Skip the first column (timestamp) and use the rest
    data_values = df.iloc[:, 1:].values.astype('float32')
    
    # Transpose to get shape [T, N] where T is time steps and N is variables
    data_values = data_values.T
    
    # Convert to tensor with shape [1, N, T] (adding batch dimension)
    data_tensor = torch.from_numpy(data_values).unsqueeze(0)
    
    print(f"Loaded raw data from {csv_file} with shape {data_tensor.shape}")
    return data_tensor

def main():
    """Main training function"""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Train TimesCLIP model')
    parser.add_argument('--config', type=str, required=True, 
                        help='Path to configuration file')
    parser.add_argument('--gpu', type=int, default=0, 
                        help='GPU device to use (default: 0)')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from {args.config}")
    
    # Get dataset name (handle different config formats)
    if "dataset_name" in config["data"]:
        dataset_name = config["data"]["dataset_name"]
    elif "name" in config["data"]:
        dataset_name = config["data"]["name"]
    else:
        raise ValueError("Dataset name not found in config. Expected 'dataset_name' or 'name' in config['data']")
    
    # Setup device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Setup data
    print("Setting up data loaders...")
    
    # Load raw data
    train_data = load_raw_data(dataset_name, "train")
    val_data = load_raw_data(dataset_name, "train")  # Using train for simplicity
    test_data = load_raw_data(dataset_name, "train")  # Using train for simplicity
    
    # Check if data was loaded successfully
    if train_data is None:
        print("Failed to load training data.")
        return
    
    # For demonstration, we'll create dummy targets
    # In practice, you would load real targets or generate them from the data
    train_targets = torch.randn(train_data.shape[0], config["data"]["nvars"], config["data"]["pred_len"])
    val_targets = torch.randn(200, config["data"]["nvars"], config["data"]["pred_len"])
    test_targets = torch.randn(200, config["data"]["nvars"], config["data"]["pred_len"])
    
    # Create datasets
    train_dataset = TimeSeriesDataset(
        data=train_data,
        targets=train_targets,
        history_length=config["data"]["history"],
        prediction_length=config["data"]["pred_len"],
        window_norm=config["data"]["window_norm"],
        patch_len=config["data"]["patch_len"],
        stride=config["data"]["stride"]
    )
    
    val_dataset = TimeSeriesDataset(
        data=val_data if val_data is not None else torch.randn(200, config["data"]["nvars"], config["data"]["seq_len"]),
        targets=val_targets,
        history_length=config["data"]["history"],
        prediction_length=config["data"]["pred_len"],
        window_norm=config["data"]["window_norm"],
        patch_len=config["data"]["patch_len"],
        stride=config["data"]["stride"]
    )
    
    test_dataset = TimeSeriesDataset(
        data=test_data if test_data is not None else torch.randn(200, config["data"]["nvars"], config["data"]["seq_len"]),
        targets=test_targets,
        history_length=config["data"]["history"],
        prediction_length=config["data"]["pred_len"],
        window_norm=config["data"]["window_norm"],
        patch_len=config["data"]["patch_len"],
        stride=config["data"]["stride"]
    )
    
    # Create data loaders
    train_loader = create_data_loader(train_dataset, config["training"]["batch_size"], shuffle=True)
    val_loader = create_data_loader(val_dataset, config["training"]["batch_size"], shuffle=False)
    test_loader = create_data_loader(test_dataset, config["training"]["batch_size"], shuffle=False)
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    
    # Create trainer
    print("Creating trainer...")
    trainer = create_trainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device
    )
    
    # Start training
    print("Starting training...")
    results = trainer.train()
    
    # Print final results
    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    print(f"Best validation loss: {results['test_metrics']['loss']:.4f}")
    print(f"Test MSE: {results['test_metrics']['mse']:.4f}")
    print(f"Test MAE: {results['test_metrics']['mae']:.4f}")
    print(f"Test sMAPE: {results['test_metrics']['smape']:.4f}")
    print(f"Best model saved to: {results['best_model_path']}")


if __name__ == "__main__":
    main()