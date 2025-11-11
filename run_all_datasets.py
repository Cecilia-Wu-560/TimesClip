#!/usr/bin/env python3
"""
One-click script to run TimesCLIP model on all datasets
"""
import os
import subprocess
import argparse
import sys
import time
from pathlib import Path

# List of all datasets
DATASETS = ["ett", "pems", "epf", "exchange", "traffic", "weather", "m4_shortterm"]
M4_FREQUENCIES = ["m4_daily", "m4_hourly", "m4_monthly", "m4_quarterly", "m4_weekly", "m4_yearly"]

def get_datasets_to_run(args_datasets):
    """Get list of datasets to run based on command line arguments"""
    if args_datasets:
        datasets = [d.strip() for d in args_datasets.split(',')]
        # If m4 is specified, add all M4 frequency datasets
        if "m4" in datasets:
            datasets.remove("m4")
            datasets.extend(M4_FREQUENCIES)
        return datasets
    else:
        # Run all datasets including M4 frequencies
        return DATASETS + M4_FREQUENCIES

def run_command(command, cwd=None):
    """Run a command and return the result"""
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, cwd=cwd, check=True, 
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {command}")
        print(f"Error output: {e.stderr}")
        return False

def check_file_exists(file_path):
    """Check if a file exists"""
    if os.path.exists(file_path):
        print(f"✓ Found {file_path}")
        return True
    else:
        print(f"✗ Missing {file_path}")
        return False

def validate_dataset(dataset_name):
    """Validate a dataset"""
    print(f"\n{'='*50}")
    print(f"Validating {dataset_name} dataset")
    print(f"{'='*50}")
    
    config_file = f"configs/{dataset_name}.yaml"
    if not check_file_exists(config_file):
        print(f"Configuration file for {dataset_name} not found. Skipping...")
        return False
    
    # Run validation script
    cmd = f"python validate_datasets.py --dataset {dataset_name} --config {config_file}"
    return run_command(cmd)

def preprocess_dataset(dataset_name):
    """Preprocess a dataset"""
    print(f"\n{'='*50}")
    print(f"Preprocessing {dataset_name} dataset")
    print(f"{'='*50}")
    
    config_file = f"configs/{dataset_name}.yaml"
    if not check_file_exists(config_file):
        print(f"Configuration file for {dataset_name} not found. Skipping...")
        return False
    
    # Run preprocessing script
    cmd = f"python preprocess.py --config {config_file}"
    return run_command(cmd)

def train_model(dataset_name, gpu_id=0):
    """Train model on a dataset"""
    print(f"\n{'='*50}")
    print(f"Training TimesCLIP model on {dataset_name} dataset")
    print(f"{'='*50}")
    
    config_file = f"configs/{dataset_name}.yaml"
    if not check_file_exists(config_file):
        print(f"Configuration file for {dataset_name} not found. Skipping...")
        return False
    
    # Run training script
    cmd = f"python train.py --config {config_file} --gpu {gpu_id}"
    return run_command(cmd)

def evaluate_model(dataset_name, checkpoint_path=None):
    """Evaluate trained model"""
    print(f"\n{'='*50}")
    print(f"Evaluating TimesCLIP model on {dataset_name} dataset")
    print(f"{'='*50}")
    
    config_file = f"configs/{dataset_name}.yaml"
    if not check_file_exists(config_file):
        print(f"Configuration file for {dataset_name} not found. Skipping...")
        return False
    
    # Run evaluation script
    if checkpoint_path:
        cmd = f"python eval.py --config {config_file} --checkpoint {checkpoint_path}"
    else:
        cmd = f"python eval.py --config {config_file}"
    return run_command(cmd)

def run_all_datasets(datasets=None, gpu_id=0, skip_validation=False, skip_preprocessing=False, 
                    skip_training=False, skip_evaluation=False):
    """Run TimesCLIP on all datasets"""
    print("TimesCLIP - One-click Runner for All Datasets")
    print("="*60)
    
    # Change to project directory
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    print(f"Working directory: {project_dir}")
    
    # Check if required directories exist
    required_dirs = ["configs", "data", "src"]
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            print(f"Required directory '{dir_name}' not found!")
            return False
    
    # Use provided datasets or default to DATASETS
    if datasets is None:
        datasets = DATASETS
    
    # Process each dataset
    results = {}
    for dataset in datasets:
        print(f"\n{'#'*60}")
        print(f"Processing {dataset.upper()} dataset")
        print(f"{'#'*60}")
        
        dataset_start_time = time.time()
        
        # 1. Validate dataset
        if not skip_validation:
            if not validate_dataset(dataset):
                print(f"Validation failed for {dataset}. Skipping...")
                results[dataset] = "Validation failed"
                continue
        
        # 2. Preprocess dataset
        if not skip_preprocessing:
            if not preprocess_dataset(dataset):
                print(f"Preprocessing failed for {dataset}. Skipping...")
                results[dataset] = "Preprocessing failed"
                continue
        
        # 3. Train model
        if not skip_training:
            if not train_model(dataset, gpu_id):
                print(f"Training failed for {dataset}. Skipping evaluation...")
                results[dataset] = "Training failed"
                continue
        
        # 4. Evaluate model
        if not skip_evaluation:
            if not evaluate_model(dataset):
                print(f"Evaluation failed for {dataset}.")
                results[dataset] = "Evaluation failed"
            else:
                results[dataset] = "Completed successfully"
        else:
            results[dataset] = "Training completed"
        
        dataset_end_time = time.time()
        elapsed_time = dataset_end_time - dataset_start_time
        print(f"\n{dataset.upper()} dataset processing completed in {elapsed_time:.2f} seconds")
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for dataset, result in results.items():
        print(f"{dataset.upper():12}: {result}")
    
    print(f"\nAll datasets processed!")
    return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='One-click runner for TimesCLIP on all datasets')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use (default: 0)')
    parser.add_argument('--skip-validation', action='store_true', help='Skip dataset validation')
    parser.add_argument('--skip-preprocessing', action='store_true', help='Skip data preprocessing')
    parser.add_argument('--skip-training', action='store_true', help='Skip model training')
    parser.add_argument('--skip-evaluation', action='store_true', help='Skip model evaluation')
    parser.add_argument('--datasets', type=str, help='Comma-separated list of datasets to run (e.g., "ett,pems")')
    
    args = parser.parse_args()
    
    # Get datasets to run
    datasets_to_run = get_datasets_to_run(args.datasets)
    print(f"Running on datasets: {', '.join(datasets_to_run)}")
    
    # Run all datasets
    success = run_all_datasets(
        datasets=datasets_to_run,
        gpu_id=args.gpu,
        skip_validation=args.skip_validation,
        skip_preprocessing=args.skip_preprocessing,
        skip_training=args.skip_training,
        skip_evaluation=args.skip_evaluation
    )
    
    if success:
        print("\nAll operations completed successfully!")
        sys.exit(0)
    else:
        print("\nSome operations failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()