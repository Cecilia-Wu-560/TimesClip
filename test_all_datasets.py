#!/usr/bin/env python3
"""
Test script to validate all datasets
"""
import os
import subprocess
import sys

def test_dataset(dataset_name, config_file):
    """Test a single dataset"""
    print(f"\n{'='*50}")
    print(f"Testing {dataset_name} dataset")
    print(f"{'='*50}")
    
    try:
        # Run validation
        result = subprocess.run([
            "python", "validate_datasets.py", 
            "--dataset", dataset_name,
            "--config", config_file
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print(f"✓ {dataset_name} validation successful")
            print(result.stdout[-500:])  # Show last 500 characters of output
        else:
            print(f"✗ {dataset_name} validation failed")
            print(result.stderr[-500:])  # Show last 500 characters of error
            return False
            
    except subprocess.TimeoutExpired:
        print(f"✗ {dataset_name} validation timed out")
        return False
    except Exception as e:
        print(f"✗ {dataset_name} validation error: {e}")
        return False
        
    return True

def main():
    """Test all datasets"""
    print("Testing all datasets...")
    
    # Change to the project directory
    os.chdir("/root/wll/TimesClip_code")
    
    # Define datasets to test
    datasets = [
        ("ett", "configs/ett.yaml"),
        ("pems", "configs/pems.yaml"),
        ("epf", "configs/epf.yaml"),
        ("exchange", "configs/exchange.yaml"),
        ("traffic", "configs/traffic.yaml"),
        ("weather", "configs/weather.yaml"),
        ("m4_daily", "configs/m4_daily.yaml"),
        ("m4_hourly", "configs/m4_hourly.yaml"),
        ("m4_monthly", "configs/m4_monthly.yaml"),
        ("m4_quarterly", "configs/m4_quarterly.yaml"),
        ("m4_weekly", "configs/m4_weekly.yaml"),
        ("m4_yearly", "configs/m4_yearly.yaml")
    ]
    
    # Test each dataset
    passed = 0
    total = len(datasets)
    
    for dataset_name, config_file in datasets:
        if test_dataset(dataset_name, config_file):
            passed += 1
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Test Summary: {passed}/{total} datasets passed")
    print(f"{'='*50}")
    
    if passed == total:
        print("All datasets are ready to use!")
        return 0
    else:
        print("Some datasets failed validation. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())