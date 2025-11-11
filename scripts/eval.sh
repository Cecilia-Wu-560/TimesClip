#!/bin/bash

# Evaluation script for TimesCLIP
echo "Starting TimesCLIP evaluation..."

# Set default config if not provided
CONFIG=${1:-"./configs/m4_shortterm.yaml"}

# Set default checkpoint if not provided
CHECKPOINT=${2:-"./checkpoints/best_model.pth"}

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Checkpoint file $CHECKPOINT not found!"
    echo "Please train the model first or provide a valid checkpoint path."
    exit 1
fi

# Run evaluation
echo "Evaluating with config: $CONFIG"
echo "Using checkpoint: $CHECKPOINT"
python eval.py --config "$CONFIG" --checkpoint "$CHECKPOINT"

echo "Evaluation completed."