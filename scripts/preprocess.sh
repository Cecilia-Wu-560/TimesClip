#!/bin/bash

# Preprocessing script for TimesCLIP
echo "Starting data preprocessing..."

# Set default config if not provided
CONFIG=${1:-"./configs/m4_shortterm.yaml"}

# Run preprocessing
echo "Preprocessing with config: $CONFIG"
python preprocess.py --config "$CONFIG"

echo "Preprocessing completed."