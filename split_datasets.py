#!/usr/bin/env python3
"""
Script to split datasets into train/test directories
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def create_train_test_dirs(base_path, dataset_name):
    """Create train/test directories for a dataset"""
    dataset_path = os.path.join(base_path, dataset_name)
    train_path = os.path.join(dataset_path, "train")
    test_path = os.path.join(dataset_path, "test")
    
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)
    
    return train_path, test_path

def split_csv_dataset(csv_file, train_path, test_path, train_ratio=0.8):
    """Split a CSV file into train/test sets and save them"""
    print(f"Loading data from {csv_file}")
    df = pd.read_csv(csv_file)
    print(f"Data shape: {df.shape}")
    
    # Split the dataframe
    train_df, test_df = train_test_split(df, train_size=train_ratio, random_state=42)
    
    # Save train and test data
    train_file = os.path.join(train_path, os.path.basename(csv_file))
    test_file = os.path.join(test_path, os.path.basename(csv_file))
    
    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)
    
    print(f"Saved {len(train_df)} rows to {train_file}")
    print(f"Saved {len(test_df)} rows to {test_file}")

def process_dataset(dataset_name, csv_filename, data_raw_path):
    """Process a single dataset"""
    print(f"\nProcessing {dataset_name} dataset...")
    
    # Create train/test directories
    train_path, test_path = create_train_test_dirs(data_raw_path, dataset_name)
    
    # Source CSV file
    source_csv = os.path.join("/root/wll/TimesClip_code/dataset", csv_filename)
    
    if not os.path.exists(source_csv):
        print(f"Source file {source_csv} not found. Skipping...")
        return
    
    # Split and save the dataset
    split_csv_dataset(source_csv, train_path, test_path)
    print(f"Completed processing {dataset_name} dataset")

def main():
    """Main function to process all datasets"""
    print("Splitting datasets into train/test directories...")
    
    # Define dataset mappings
    datasets = {
        "ett": ["ETTm1.csv", "ETTm2.csv"],
        "pems": ["PEMS04.csv", "PEMS08.csv"],
        "exchange": ["exchange_rate.csv"],
        "traffic": ["traffic.csv"],
        "weather": ["weather.csv"],
        "epf": ["national_illness.csv"]  # Using national_illness as EPF dataset
    }
    
    # Base path for raw data
    data_raw_path = "/root/wll/TimesClip_code/data/raw"
    
    # Process each dataset
    for dataset_name, csv_files in datasets.items():
        for csv_file in csv_files:
            process_dataset(dataset_name, csv_file, data_raw_path)
    
    print("\nAll datasets processed successfully!")

if __name__ == "__main__":
    main()