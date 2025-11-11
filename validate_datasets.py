"""
Validation script for new datasets in TimesCLIP
"""
import os
import argparse
from preprocess import load_config, load_dataset, preprocess_time_series

def validate_dataset(config_path, dataset_name):
    """Validate a specific dataset"""
    print(f"Validating {dataset_name} dataset...")
    
    # Load configuration
    config = load_config(config_path)
    print(f"Loaded configuration from {config_path}")
    
    # Setup data paths
    data_path = config["data"]["path"]
    
    # Load dataset
    train_data, test_data = load_dataset(data_path, dataset_name)
    
    if train_data is None or test_data is None:
        print(f"Failed to load {dataset_name} dataset")
        return False
    
    print(f"Successfully loaded {dataset_name} dataset")
    print(f"Number of training series: {len(train_data)}")
    print(f"Number of test series: {len(test_data)}")
    
    # Show some statistics about the first series
    if len(train_data) > 0:
        first_series = train_data[0]
        print(f"First series shape: {first_series.shape if hasattr(first_series, 'shape') else len(first_series)}")
        print(f"First series min: {min(first_series)}")
        print(f"First series max: {max(first_series)}")
        print(f"First series mean: {sum(first_series)/len(first_series)}")
    
    return True

def main():
    """Main validation function"""
    # Parse arguments
    parser = argparse.ArgumentParser(description='Validate datasets for TimesCLIP')
    parser.add_argument('--dataset', type=str, required=True, 
                        help='Dataset name (ett, pems, epf, exchange, traffic, weather, m4_shortterm)')
    parser.add_argument('--config', type=str, 
                        help='Path to configuration file')
    args = parser.parse_args()
    
    # Determine config file if not provided
    if args.config is None:
        args.config = f"configs/{args.dataset}.yaml"
    
    # Check if config file exists
    if not os.path.exists(args.config):
        print(f"Configuration file {args.config} not found")
        print("Please create it first or specify the correct path")
        return
    
    # Validate dataset
    success = validate_dataset(args.config, args.dataset)
    
    if success:
        print(f"\n{args.dataset} dataset validation completed successfully!")
    else:
        print(f"\n{args.dataset} dataset validation failed!")

if __name__ == "__main__":
    main()