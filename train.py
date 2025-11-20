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


class TimesCLIPDataset(torch.utils.data.Dataset):
    """
    Dataset class for TimesCLIP model that handles sliding window data
    """
    def __init__(self, data_tensor, seq_len=336, pred_len=96):
        """
        Args:
            data_tensor: Time series data tensor of shape [1, N, T]
            seq_len: Input sequence length
            pred_len: Prediction length
        """
        # data_tensor has shape [1, N, T] - we need to extract the actual data
        self.data = data_tensor.squeeze(0)  # [N, T]
        self.seq_len = seq_len
        self.pred_len = pred_len
        
        # Calculate number of sliding window samples
        # Total length T, we need seq_len + pred_len for each sample
        T = self.data.shape[1]
        self.num_samples = T - seq_len - pred_len + 1
        
        if self.num_samples <= 0:
            raise ValueError(f"Not enough data for sliding window. T={T}, seq_len={seq_len}, pred_len={pred_len}")
        
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Create sliding window samples
        # Input: [seq_len] steps starting at idx
        # Target: [pred_len] steps starting at idx + seq_len
        
        start_idx = idx
        end_idx = idx + self.seq_len
        target_start_idx = end_idx
        target_end_idx = target_start_idx + self.pred_len
        
        # Extract input and target sequences
        input_data = self.data[:, start_idx:end_idx]  # [N, seq_len]
        target_data = self.data[:, target_start_idx:target_end_idx]  # [N, pred_len]
        
        # Return as tuple (input, target) for compatibility with TimesCLIP model
        return input_data, target_data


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


def load_raw_data_for_timesclip(dataset_name, data_type="train", data_file=None):
    """
    Load raw time series data for TimesCLIP model
    
    Args:
        dataset_name: Name of the dataset
        data_type: Type of data to load (train/val/test)
        data_file: Specific CSV file to load (e.g., "ETTm1.csv", "ETTm2.csv")
        
    Returns:
        Time series data tensor in format [B, N, T] for TimesCLIP
    """
    # Define paths - handle ETT datasets specially
    if dataset_name.startswith("ett"):
        # For ETT datasets, data is stored in data/raw/ett/ directory
        data_path = os.path.join("data", "raw", "ett", data_type)
    else:
        # For other datasets, use the standard structure
        data_path = os.path.join("data", "raw", dataset_name, data_type)
    
    # Check if directory exists - if not, try alternative paths
    if not os.path.exists(data_path):
        print(f"Raw data not found at {data_path}")
        
        # For validation data, if not found, use test data instead
        if data_type == "val":
            print("Validation data not found. Using test data for validation.")
            data_path = os.path.join("data", "raw", "ett", "test")
            if not os.path.exists(data_path):
                print(f"Test data also not found at {data_path}")
                return None
        else:
            return None
    
    # Get list of CSV files
    csv_files = sorted([f for f in os.listdir(data_path) if f.endswith('.csv')])
    
    if not csv_files:
        print(f"No CSV files found in {data_path}")
        return None
    
    # Determine which CSV file to load
    if data_file:
        if data_file in csv_files:
            csv_file = data_file
            print(f"Loading specific file: {data_file}")
        else:
            print(f"Warning: {data_file} not found in {data_path}. Available files: {csv_files}")
            # Fall back to first available file
            csv_file = csv_files[0]
            print(f"Loading first available file: {csv_file}")
    else:
        # Load the first CSV file (default behavior)
        csv_file = csv_files[0]
        print(f"Loading first available file: {csv_file}")
    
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
    # This is the format TimesCLIP expects: [B, N, T]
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
    parser.add_argument('--fast_mode', action='store_true',
                        help='Enable fast training mode (reduced steps and epochs)')
    parser.add_argument('--mixed_precision', action='store_true',
                        help='Enable mixed precision training for faster training')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from {args.config}")
    
    # Apply fast mode optimizations if requested
    if args.fast_mode:
        print("🚀 启用快速训练模式")
        # Override training parameters for faster training
        if "training" not in config:
            config["training"] = {}
        
        # Handle max_steps which might be None
        current_max_steps = config["training"].get("max_steps", 500)
        if current_max_steps is not None:
            config["training"]["max_steps"] = min(current_max_steps, 100)
        else:
            config["training"]["max_steps"] = 100
            
        config["training"]["num_epochs"] = min(config["training"].get("num_epochs", 50), 10)
        config["training"]["batch_size"] = max(config["training"].get("batch_size", 32), 64)
        print(f"  最大步数: {config['training']['max_steps']}")
        print(f"  训练轮数: {config['training']['num_epochs']}")
        print(f"  批次大小: {config['training']['batch_size']}")
    
    # Apply mixed precision if requested
    if args.mixed_precision:
        print("🎯 启用混合精度训练")
        if "performance" not in config:
            config["performance"] = {}
        config["performance"]["mixed_precision"] = True
    
    # Get dataset name (handle different config formats)
    if "dataset_name" in config["data"]:
        dataset_name = config["data"]["dataset_name"]
    elif "name" in config["data"]:
        dataset_name = config["data"]["name"]
    else:
        raise ValueError("Dataset name not found in config. Expected 'dataset_name' or 'name' in config['data']")
    
    # Get data file if specified
    data_file = config["data"].get("data_file", None)
    if data_file:
        print(f"Using specific data file: {data_file}")
    
    # Setup device
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Setup data
    print("Setting up data loaders...")
    
    # Load raw time series data for TimesCLIP
    print(f"Loading raw time series data for dataset: {dataset_name}")
    
    # Load training data
    train_data = load_raw_data_for_timesclip(dataset_name, "train", data_file)
    if train_data is None:
        print("Failed to load training data. Exiting.")
        return
    
    # Load validation data
    val_data = load_raw_data_for_timesclip(dataset_name, "val", data_file)
    if val_data is None:
        print("Warning: Validation data not found. Using training data for validation.")
        val_data = train_data
    
    # Load test data
    test_data = load_raw_data_for_timesclip(dataset_name, "test", data_file)
    if test_data is None:
        print("Warning: Test data not found. Using training data for testing.")
        test_data = train_data
    
    print(f"Training data shape: {train_data.shape}")
    print(f"Validation data shape: {val_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    
    # For TimesCLIP, we need to create sliding window datasets
    seq_len = config["data"].get("seq_len", 336)  # Input sequence length
    pred_len = config["data"].get("pred_len", 96)  # Prediction length
    
    # Create datasets using TimesCLIPDataset
    train_dataset = TimesCLIPDataset(train_data, seq_len, pred_len)
    val_dataset = TimesCLIPDataset(val_data, seq_len, pred_len)
    test_dataset = TimesCLIPDataset(test_data, seq_len, pred_len)
    
    # Create data loaders with optimized settings
    # CRITICAL OPTIMIZATION: Increase num_workers for parallel data loading
    num_workers = min(4, os.cpu_count() // 2)  # Use 4 workers or half of CPU cores
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    print(f"Data loader workers: {num_workers}")
    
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
    print(f"Test Forecast Loss: {results['test_metrics']['forecast_loss']:.4f}")
    print(f"Test Contrastive Loss: {results['test_metrics']['contrastive_loss']:.4f}")
    print(f"Test MSE: {results['test_metrics']['mse']:.4f}")
    print(f"Test MAE: {results['test_metrics']['mae']:.4f}")
    print(f"Test sMAPE: {results['test_metrics']['smape']:.4f}")
    print(f"Best model saved to: {results['best_model_path']}")


if __name__ == "__main__":
    main()