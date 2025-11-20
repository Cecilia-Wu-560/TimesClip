"""
Data preprocessing script for TimesCLIP
"""
import torch
import yaml
import argparse
import os
import numpy as np
import pandas as pd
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

def load_dataset(data_path: str, dataset_name: str, config: dict = None):
    """
    Load dataset from CSV files based on dataset name
    
    Args:
        data_path: Path to dataset directory
        dataset_name: Name of the dataset (m4, ett, pems, etc.)
        config: Configuration dictionary (optional)
        
    Returns:
        Tuple of (train_data, test_data) as lists of time series
    """
    print(f"Loading {dataset_name} data from {data_path}")
    
    # Check if data directory exists
    if not os.path.exists(data_path):
        print(f"Data directory {data_path} does not exist!")
        return None, None
    
    # Handle different dataset types
    if dataset_name.lower() == "m4" or dataset_name.lower() == "m4_shortterm" or dataset_name.lower().startswith("m4_"):
        return load_m4_data(data_path, config)
    elif dataset_name.lower() == "ett" or dataset_name.lower().startswith("ett"):
        # For ETT datasets, extract the specific file name from config
        data_file = None
        if config and "data" in config and "data_file" in config["data"]:
            data_file = config["data"]["data_file"]
        return load_ett_data(data_path, data_file)
    elif dataset_name.lower() == "pems":
        return load_pems_data(data_path)
    elif dataset_name.lower() in ["epf", "exchange", "traffic", "weather"]:
        return load_generic_csv_data(data_path, dataset_name)
    else:
        print(f"Unsupported dataset: {dataset_name}")
        return None, None

def load_m4_data(data_path: str, config: dict = None):
    """
    Load M4 dataset from CSV files
    
    Args:
        data_path: Path to M4 dataset directory
        config: Configuration dictionary (optional)
        
    Returns:
        Tuple of (train_data, test_data) as lists of time series
    """
    print(f"Loading M4 data from {data_path}")
    
    # Check if data directory exists
    if not os.path.exists(data_path):
        print(f"Data directory {data_path} does not exist!")
        return None, None
    
    train_path = os.path.join(data_path, "train")
    test_path = os.path.join(data_path, "test")
    
    # Check if train and test directories exist
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"Train or test directories do not exist in {data_path}")
        print("Please download the M4 dataset from https://www.m4.unic.ac.cy/ and place it in the correct structure:")
        print("data/raw/m4/")
        print("├── train/")
        print("├── test/")
        print("└── info.txt")
        return None, None
    
    # Determine frequency from config or default to generic M4
    frequency = None
    if config and "data" in config and "frequency" in config["data"]:
        frequency = config["data"]["frequency"]
        print(f"Loading M4 data for frequency: {frequency}")
    
    # If frequency is specified, load specific frequency data
    if frequency:
        train_file = os.path.join(train_path, f"{frequency}-train.csv")
        test_file = os.path.join(test_path, f"{frequency}-test.csv")
        
        if not os.path.exists(train_file) or not os.path.exists(test_file):
            print(f"Train or test files for {frequency} frequency do not exist!")
            return None, None
            
        try:
            # Load train data
            print(f"Loading train data from {train_file}")
            train_df = pd.read_csv(train_file)
            train_data = load_time_series_from_dataframe(train_df)
            
            # Load test data
            print(f"Loading test data from {test_file}")
            test_df = pd.read_csv(test_file)
            test_data = load_time_series_from_dataframe(test_df)
            
            return train_data, test_data
        except Exception as e:
            print(f"Error loading {frequency} frequency data: {e}")
            return None, None
    else:
        # For demonstration, we'll create synthetic data since actual M4 data needs to be downloaded
        print("Creating synthetic M4 data for demonstration...")
        
        # Generate synthetic time series data
        num_series = 100  # Number of time series
        seq_length = 500  # Length of each time series
        
        # Generate synthetic data
        data = []
        for i in range(num_series):
            # Generate a synthetic time series with trend, seasonality and noise
            t = np.arange(seq_length)
            trend = 0.02 * t  # Linear trend
            seasonal = 10 * np.sin(2 * np.pi * t / 50)  # Seasonal component
            noise = np.random.normal(0, 2, seq_length)  # Noise
            series = trend + seasonal + noise
            data.append(series)
        
        return data, data  # Return same data for train and test for demonstration

def load_time_series_from_dataframe(df):
    """
    Load time series data from a DataFrame
    
    Args:
        df: Pandas DataFrame with time series data
        
    Returns:
        List of time series
    """
    data = []
    
    # Iterate through rows (each row is a time series)
    for _, row in df.iterrows():
        # Convert row to time series (skip the first column which is usually the series ID)
        series = row.iloc[1:].dropna().values  # Remove NaN values
        
        # Convert to float array to ensure consistent data type
        # This handles cases where mixed types create object arrays
        try:
            series = series.astype(np.float64)
        except ValueError:
            # If conversion fails, filter out non-numeric values
            series = np.array([x for x in series if isinstance(x, (int, float)) or (isinstance(x, str) and x.replace('.', '', 1).isdigit())])
            series = series.astype(np.float64)
        
        data.append(series)
    
    return data

def load_ett_data(data_path: str, data_file: str = None):
    """
    Load ETT dataset from CSV files
    
    Args:
        data_path: Path to ETT dataset file
        data_file: Specific CSV file to load (e.g., "ETTm1.csv", "ETTm2.csv")
        
    Returns:
        Tuple of (train_data, test_data) as lists of time series
    """
    print(f"Loading ETT data from {data_path}")
    if data_file:
        print(f"Loading specific file: {data_file}")
    
    # Check for train/test subdirectories
    train_path = os.path.join(data_path, "train")
    test_path = os.path.join(data_path, "test")
    
    # Determine which path to use for loading data
    if os.path.exists(train_path):
        data_path = train_path
        print(f"Using train data from {train_path}")
    elif os.path.exists(test_path):
        data_path = test_path
        print(f"Using test data from {test_path}")
    
    # Find CSV files in the directory
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    if not csv_files:
        print(f"No CSV files found in {data_path}")
        return None, None
    
    # If specific data file is provided, use it
    if data_file:
        if data_file in csv_files:
            csv_file = os.path.join(data_path, data_file)
            print(f"Loading specific file: {csv_file}")
        else:
            print(f"Warning: {data_file} not found in {data_path}. Available files: {csv_files}")
            # Fall back to first available file
            csv_file = os.path.join(data_path, csv_files[0])
            print(f"Loading first available file: {csv_file}")
    else:
        # Load the first CSV file (default behavior)
        csv_file = os.path.join(data_path, csv_files[0])
        print(f"Loading first available file: {csv_file}")
    
    try:
        # Load CSV file
        df = pd.read_csv(csv_file)
        print(f"Data shape: {df.shape}")
        
        # Convert each column to a separate time series (except the first column which is usually date)
        data = []
        for col in df.columns[1:]:  # Skip the first column (date/time)
            series = df[col].dropna().values  # Remove NaN values
            data.append(series)
        
        return data, data  # Return same data for train and test for now
    except Exception as e:
        print(f"Error loading ETT data: {e}")
        return None, None

def load_pems_data(data_path: str):
    """
    Load PEMS dataset from CSV files
    
    Args:
        data_path: Path to PEMS dataset file
        
    Returns:
        Tuple of (train_data, test_data) as lists of time series
    """
    print(f"Loading PEMS data from {data_path}")
    
    # Check for train/test subdirectories
    train_path = os.path.join(data_path, "train")
    test_path = os.path.join(data_path, "test")
    
    # Determine which path to use for loading data
    if os.path.exists(train_path):
        data_path = train_path
        print(f"Using train data from {train_path}")
    elif os.path.exists(test_path):
        data_path = test_path
        print(f"Using test data from {test_path}")
    
    # Find CSV files in the directory
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    if not csv_files:
        print(f"No CSV files found in {data_path}")
        return None, None
    
    # Load the first CSV file
    csv_file = os.path.join(data_path, csv_files[0])
    print(f"Loading data from {csv_file}")
    
    try:
        # Load CSV file
        df = pd.read_csv(csv_file)
        print(f"Data shape: {df.shape}")
        
        # Convert each column to a separate time series
        data = []
        for col in df.columns:
            if col != 'date' and col != 'time':  # Skip date/time columns
                series = df[col].dropna().values  # Remove NaN values
                data.append(series)
        
        return data, data  # Return same data for train and test for now
    except Exception as e:
        print(f"Error loading PEMS data: {e}")
        return None, None

def load_generic_csv_data(data_path: str, dataset_name: str):
    """
    Load generic CSV dataset
    
    Args:
        data_path: Path to dataset file
        dataset_name: Name of the dataset
        
    Returns:
        Tuple of (train_data, test_data) as lists of time series
    """
    print(f"Loading {dataset_name} data from {data_path}")
    
    # Check for train/test subdirectories
    train_path = os.path.join(data_path, "train")
    test_path = os.path.join(data_path, "test")
    
    # Determine which path to use for loading data
    if os.path.exists(train_path):
        data_path = train_path
        print(f"Using train data from {train_path}")
    elif os.path.exists(test_path):
        data_path = test_path
        print(f"Using test data from {test_path}")
    
    # Find CSV files in the directory
    csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
    if not csv_files:
        print(f"No CSV files found in {data_path}")
        return None, None
    
    # Load the first CSV file
    csv_file = os.path.join(data_path, csv_files[0])
    print(f"Loading data from {csv_file}")
    
    try:
        # Load CSV file
        df = pd.read_csv(csv_file)
        print(f"Data shape: {df.shape}")
        
        # Convert each column to a separate time series
        data = []
        for col in df.columns:
            # Skip known non-time-series columns
            if col.lower() not in ['date', 'time', 'datetime', 'timestamp']:
                series = df[col].dropna().values  # Remove NaN values
                data.append(series)
        
        return data, data  # Return same data for train and test for now
    except Exception as e:
        print(f"Error loading {dataset_name} data: {e}")
        return None, None

def preprocess_time_series(series_data, config, images_path, tokens_path):
    """
    Preprocess time series data into images and tokens
    
    Args:
        series_data: List of time series data
        config: Configuration dictionary
        images_path: Path to save images
        tokens_path: Path to save tokens
    """
    print(f"Preprocessing {len(series_data)} time series...")
    
    # Get configuration parameters
    history_length = config["data"]["history"]
    patch_len = config["data"]["patch_len"]
    stride = config["data"]["stride"]
    window_norm = config["data"]["window_norm"]
    
    # Process each time series
    for i, series in enumerate(series_data):
        # Convert to tensor with correct dimensions [1, 1, T] (Batch, Variables, Time)
        series_tensor = torch.FloatTensor(series).unsqueeze(0).unsqueeze(0)  # [1, 1, T]
        
        # Take historical data
        if series_tensor.shape[2] > history_length:
            x_hist = series_tensor[:, :, -history_length:]  # [1, 1, history_length]
        else:
            x_hist = series_tensor  # [1, 1, T]
        
        # Convert to image (squeeze to [1, T] for image processing)
        try:
            x_hist_squeezed = x_hist.squeeze(0)  # [1, T]
            image = time_series_to_image(x_hist_squeezed, color=0, window=window_norm)
            
            # Save image
            image_path = os.path.join(images_path, f"series_{i:05d}.pt")
            torch.save(image, image_path)
        except Exception as e:
            print(f"Error processing image for series {i}: {e}")
            continue
        
        # Create patches (tokens)
        try:
            patches = patch_time_series(x_hist, patch_len, stride)  # [1, 1, M, patch_len]
            
            # Save tokens
            token_path = os.path.join(tokens_path, f"series_{i:05d}.pt")
            torch.save(patches, token_path)
        except Exception as e:
            print(f"Error processing tokens for series {i}: {e}")
            continue
        
        # Print progress
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(series_data)} series")
    
    print(f"Preprocessing completed! Saved {len(series_data)} images and tokens.")

def main():
    """Main preprocessing function"""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Preprocess data for TimesCLIP')
    parser.add_argument('--config', type=str, required=True, 
                        help='Path to configuration file')
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    print(f"Loaded configuration from {args.config}")
    
    # Setup data paths
    data_path = config["data"]["path"]
    dataset_name = config["data"]["dataset_name"]
    processed_path = os.path.join("data", "processed", dataset_name)
    
    # Create processed directory
    os.makedirs(processed_path, exist_ok=True)
    print(f"Created processed data directory: {processed_path}")
    
    # Create images and tokens directories
    images_path = os.path.join(processed_path, "images")
    tokens_path = os.path.join(processed_path, "tokens")
    os.makedirs(images_path, exist_ok=True)
    os.makedirs(tokens_path, exist_ok=True)
    
    print(f"Images will be saved to: {images_path}")
    print(f"Tokens will be saved to: {tokens_path}")
    
    # Load dataset based on dataset name
    train_data, test_data = load_dataset(data_path, dataset_name, config)
    
    if train_data is None or test_data is None:
        print("Failed to load data. Exiting.")
        return
    
    # Preprocess the data
    print("Starting preprocessing...")
    preprocess_time_series(train_data, config, images_path, tokens_path)
    
    print("Data preprocessing completed!")
    print(f"Processed images saved to: {images_path}")
    print(f"Processed tokens saved to: {tokens_path}")
    
    # Print some statistics
    image_files = [f for f in os.listdir(images_path) if f.endswith('.pt')]
    token_files = [f for f in os.listdir(tokens_path) if f.endswith('.pt')]
    print(f"Number of processed images: {len(image_files)}")
    print(f"Number of processed tokens: {len(token_files)}")

if __name__ == "__main__":
    main()