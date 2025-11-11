#!/bin/bash

# TimesCLIP - Run all datasets
# This script runs the complete pipeline for all datasets

echo "TimesCLIP - Complete Pipeline Runner"
echo "==================================="

# Check if running in the correct directory
if [ ! -f "train.py" ]; then
    echo "Error: This script must be run from the TimesClip_code directory"
    exit 1
fi

# Check if required directories exist
if [ ! -d "configs" ] || [ ! -d "data" ] || [ ! -d "src" ]; then
    echo "Error: Required directories (configs, data, src) not found"
    exit 1
fi

# Define datasets
DATASETS=("ett" "pems" "epf" "exchange" "traffic" "weather")

# GPU ID (default to 0)
GPU_ID=0

# Process each dataset
for DATASET in "${DATASETS[@]}"; do
    echo ""
    echo "########################################"
    echo "Processing $DATASET dataset"
    echo "########################################"
    
    # Check if config file exists
    if [ ! -f "configs/${DATASET}.yaml" ]; then
        echo "Warning: Config file configs/${DATASET}.yaml not found. Skipping..."
        continue
    fi
    
    # 1. Validate dataset
    echo ""
    echo "[1/4] Validating $DATASET dataset..."
    python validate_datasets.py --dataset $DATASET
    if [ $? -ne 0 ]; then
        echo "Validation failed for $DATASET. Skipping..."
        continue
    fi
    
    # 2. Preprocess dataset
    echo ""
    echo "[2/4] Preprocessing $DATASET dataset..."
    python preprocess.py --config configs/${DATASET}.yaml
    if [ $? -ne 0 ]; then
        echo "Preprocessing failed for $DATASET. Skipping..."
        continue
    fi
    
    # 3. Train model
    echo ""
    echo "[3/4] Training TimesCLIP model on $DATASET dataset..."
    python train.py --config configs/${DATASET}.yaml --gpu $GPU_ID
    if [ $? -ne 0 ]; then
        echo "Training failed for $DATASET. Skipping evaluation..."
        continue
    fi
    
    # 4. Evaluate model
    echo ""
    echo "[4/4] Evaluating TimesCLIP model on $DATASET dataset..."
    python eval.py --config configs/${DATASET}.yaml
    if [ $? -ne 0 ]; then
        echo "Evaluation failed for $DATASET."
    else
        echo "$DATASET dataset processing completed successfully!"
    fi
done

echo ""
echo "==================================="
echo "All datasets processed!"
echo "==================================="