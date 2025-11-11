#!/usr/bin/env python3
"""
Quick test script to run TimesCLIP model on a single dataset
"""
import os
import subprocess
import argparse
import sys
import time
from pathlib import Path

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

def quick_test(dataset_name, gpu_id=0):
    """Run a quick test on a single dataset"""
    print(f"TimesCLIP - Quick Test on {dataset_name.upper()} dataset")
    print("="*60)
    
    # Change to project directory
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    print(f"Working directory: {project_dir}")
    
    # Check if config file exists
    config_file = f"configs/{dataset_name}.yaml"
    if not os.path.exists(config_file):
        print(f"Configuration file {config_file} not found!")
        return False
    
    print(f"Using configuration: {config_file}")
    
    # Step 1: Validate dataset
    print(f"\n[1/4] Validating {dataset_name} dataset...")
    cmd = f"python validate_datasets.py --dataset {dataset_name}"
    if not run_command(cmd):
        print("Dataset validation failed!")
        return False
    
    # Step 2: Preprocess dataset
    print(f"\n[2/4] Preprocessing {dataset_name} dataset...")
    cmd = f"python preprocess.py --config {config_file}"
    if not run_command(cmd):
        print("Data preprocessing failed!")
        return False
    
    # Step 3: Train model (for a limited number of epochs)
    print(f"\n[3/4] Training TimesCLIP model on {dataset_name} dataset...")
    cmd = f"python train.py --config {config_file} --gpu {gpu_id}"
    if not run_command(cmd):
        print("Model training failed!")
        return False
    
    # Step 4: Evaluate model
    print(f"\n[4/4] Evaluating TimesCLIP model on {dataset_name} dataset...")
    cmd = f"python eval.py --config {config_file}"
    if not run_command(cmd):
        print("Model evaluation failed!")
        return False
    
    print(f"\n{'='*60}")
    print(f"Quick test on {dataset_name.upper()} dataset completed successfully!")
    print(f"{'='*60}")
    return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Quick test for TimesCLIP on a single dataset')
    parser.add_argument('--dataset', type=str, required=True, 
                       help='Dataset name (ett, pems, epf, exchange, traffic, weather)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID to use (default: 0)')
    
    args = parser.parse_args()
    
    # Validate dataset name
    supported_datasets = ["ett", "pems", "epf", "exchange", "traffic", "weather"]
    if args.dataset.lower() not in supported_datasets:
        print(f"Unsupported dataset: {args.dataset}")
        print(f"Supported datasets: {', '.join(supported_datasets)}")
        sys.exit(1)
    
    # Run quick test
    start_time = time.time()
    success = quick_test(args.dataset.lower(), args.gpu)
    end_time = time.time()
    
    elapsed_time = end_time - start_time
    if success:
        print(f"\nQuick test completed in {elapsed_time:.2f} seconds!")
        sys.exit(0)
    else:
        print(f"\nQuick test failed after {elapsed_time:.2f} seconds!")
        sys.exit(1)

if __name__ == "__main__":
    main()