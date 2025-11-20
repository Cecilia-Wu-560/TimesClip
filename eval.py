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

# Import the load_raw_data function from train.py
def load_raw_data_for_timesclip(dataset_name, data_type="test", data_file=None):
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
    
    # Get dataset information
    dataset_name = config["data"]["dataset_name"]
    data_file = config["data"].get("data_file", None)
    
    # Determine the specific dataset being evaluated
    if data_file:
        print(f"Evaluating on dataset: {dataset_name} ({data_file})")
        # For ETT datasets, use the specific file name in the results directory
        if dataset_name.startswith("ett"):
            dataset_name = f"{dataset_name}_{data_file.replace('.csv', '')}"
    else:
        print(f"Evaluating on dataset: {dataset_name}")
    
    # Load raw time series data for TimesCLIP
    print("Loading raw time series data for TimesCLIP...")
    test_data = load_raw_data_for_timesclip(dataset_name, "test", data_file)
    
    # Check if test data was loaded successfully
    if test_data is None:
        print("Failed to load raw test data. Using dummy data for evaluation.")
        # Create dummy test data in TimesCLIP format [B, N, T]
        batch_size = config["training"]["batch_size"]
        nvars = config["data"]["nvars"]
        seq_len = config["data"]["seq_len"]
        test_data = torch.randn(batch_size, nvars, seq_len).to(device)
        test_targets = torch.randn(batch_size, nvars, config["data"]["pred_len"]).to(device)
    else:
        # Move raw data to device
        test_data = test_data.to(device)
        
        # For TimesCLIP, we need to create sliding window datasets
        seq_len = config["data"]["seq_len"]  # Input sequence length
        pred_len = config["data"]["pred_len"]  # Prediction length
        
        # Create test dataset using TimesCLIPDataset
        from train import TimesCLIPDataset
        test_dataset = TimesCLIPDataset(test_data, seq_len, pred_len)
        
        # Create data loader
        batch_size = config["training"]["batch_size"]
        test_loader = torch.utils.data.DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=4
        )
        
        print(f"Test dataset size: {len(test_dataset)}")
        
        # For evaluation, we'll process the entire dataset
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in test_loader:
                # TimesCLIPDataset returns tuple (input, target)
                batch_data, batch_targets = batch
                batch_data = batch_data.to(device)
                batch_targets = batch_targets.to(device)
                
                # Run model inference
                output = model(batch_data)
                predictions = output["predictions"]
                
                all_predictions.append(predictions.cpu())
                all_targets.append(batch_targets.cpu())
        
        # Concatenate all batches
        predictions = torch.cat(all_predictions, dim=0)
        test_targets = torch.cat(all_targets, dim=0)
        
        print(f"Loaded raw test data:")
        print(f"Test dataset size: {len(test_dataset)}")
        print(f"Predictions shape: {predictions.shape}")
        print(f"Targets shape: {test_targets.shape}")
    
    # Calculate metrics
    metrics = calculate_all_metrics(predictions, test_targets)
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    for metric_name, value in metrics.items():
        print(f"{metric_name.upper()}: {value:.4f}")
    
    # Save results to dataset-specific subdirectory
    results_dir = f"eval_results/{dataset_name}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save data files
    np.save(os.path.join(results_dir, "test_input.npy"), test_data.cpu().numpy())
    np.save(os.path.join(results_dir, "predictions.npy"), predictions.cpu().numpy())
    np.save(os.path.join(results_dir, "true_values.npy"), test_targets.cpu().numpy())
    
    print(f"\nResults saved to {results_dir}/ directory for visualization")
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
    
