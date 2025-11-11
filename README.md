# TimesCLIP: Teaching Time Series to See and Speak

This is a PyTorch implementation of the TimesCLIP model for time series forecasting with aligned visual and textual perspectives.

## Project Structure

```
TimesCLIP/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── setup.py                  # Installation script
├── configs/                  # Configuration files
│   ├── m4_shortterm.yaml
│   └── ettm1_longterm.yaml
├── data/
│   ├── raw/                  # Raw CSV data
│   ├── processed/            # Processed data (images, tokens)
│   └── __init__.py
├── scripts/                  # Utility scripts
│   ├── download_data.sh
│   ├── preprocess.sh
│   ├── train.sh
│   └── eval.sh
├── src/
│   ├── __init__.py
│   ├── preprocess/
│   │   ├── __init__.py
│   │   ├── visualize.py      # Time series to image conversion
│   │   ├── tokenize.py       # Time series tokenization
│   │   └── dataset.py        # Dataset and DataLoader
│   ├── models/
│   │   ├── __init__.py
│   │   ├── vision_encoder.py # Vision pathway (ViT-based)
│   │   ├── language_encoder.py # Language pathway (Text encoder-based)
│   │   ├── projector.py      # Projection layers
│   │   ├── selector.py       # Variable selector (Cross-Attention)
│   │   ├── generator.py      # Prediction head
│   │   └── timesclip.py      # Main model
│   ├── losses/
│   │   ├── __init__.py
│   │   └── contrastive.py    # InfoNCE loss
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── trainer.py        # Training loop
│   │   └── evaluator.py      # Evaluation loop
│   └── utils/
│       ├── __init__.py
│       ├── config.py         # Configuration handling
│       ├── logging.py        # Logging utilities
│       └── metrics.py        # Evaluation metrics
├── checkpoints/              # Model checkpoints
└── logs/                     # Training logs
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Download data:
   ```bash
   ./scripts/download_data.sh
   ```

2. Preprocess data:
   ```bash
   ./scripts/preprocess.sh
   ```

3. Train model:
   ```bash
   ./scripts/train.sh
   ```

4. Evaluate model:
   ```bash
   ./scripts/eval.sh
   ```

## Model Architecture

TimesCLIP processes time series data through two pathways:
1. Vision pathway: Time series → Line plot images → ViT → CLS token
2. Language pathway: Time series → Patch tokens → Text encoder → CLS token

These pathways are aligned using bidirectional InfoNCE loss, and a variable selector chooses the most relevant variable for forecasting.