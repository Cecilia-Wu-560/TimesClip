#!/bin/bash

# Training script for TimesCLIP
echo "Starting TimesCLIP training..."

# Set default config if not provided
CONFIG=${1:-"./configs/m4_shortterm.yaml"}

# Create directories for outputs
mkdir -p checkpoints logs

# Run training
echo "Training with config: $CONFIG"
python train.py --config "$CONFIG"

echo "Training completed."