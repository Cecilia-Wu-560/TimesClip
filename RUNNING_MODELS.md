# Running TimesCLIP Models on Different Datasets

This document explains how to run the TimesCLIP model on various datasets using the provided scripts.

## Prerequisites

Before running the models, ensure you have:

1. Installed all required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Downloaded the necessary models:
   ```bash
   python download_models.py
   ```

3. Organized your datasets in the correct directory structure under `data/raw/`:
   ```
   data/
   └── raw/
       ├── ett/
       ├── pems/
       ├── epf/
       ├── exchange/
       ├── traffic/
       └── weather/
   ```

## Available Datasets

The following datasets are supported:
- ETT (Electricity Transformer Temperature)
- PEMS (PeMS traffic data)
- EPF (Electricity Price Forecasting)
- Exchange (Exchange rates)
- Traffic (Traffic flow data)
- Weather (Weather measurements)

## Running Options

### 1. Quick Test (Single Dataset)

For a quick test on a single dataset, use the `run_quick_test.py` script:

```bash
python run_quick_test.py --dataset ett --gpu 0
```

Parameters:
- `--dataset`: Dataset name (ett, pems, epf, exchange, traffic, weather)
- `--gpu`: GPU ID to use (default: 0)

### 2. Complete Pipeline (Single Dataset)

For running the complete pipeline on a single dataset:

```bash
# Validate dataset
python validate_datasets.py --dataset ett

# Preprocess data
python preprocess.py --config configs/ett.yaml

# Train model
python train.py --config configs/ett.yaml --gpu 0

# Evaluate model
python eval.py --config configs/ett.yaml
```

### 3. Run All Datasets with Python Script

To run all datasets using the Python script:

```bash
# Run all datasets
python run_all_datasets.py --gpu 0

# Run specific datasets
python run_all_datasets.py --datasets "ett,pems" --gpu 0

# Skip certain steps
python run_all_datasets.py --skip-validation --skip-evaluation --gpu 0
```

Options:
- `--gpu`: GPU ID to use (default: 0)
- `--skip-validation`: Skip dataset validation
- `--skip-preprocessing`: Skip data preprocessing
- `--skip-training`: Skip model training
- `--skip-evaluation`: Skip model evaluation
- `--datasets`: Comma-separated list of datasets to run

### 4. Run All Datasets with Bash Script

To run all datasets using the bash script:

```bash
./run_all.sh
```

## Expected Output

Each script will produce the following outputs:

1. **Validation**: Information about the dataset structure and basic statistics
2. **Preprocessing**: Processed images and tokens saved in `data/processed/{dataset}/`
3. **Training**: Model checkpoints saved in `checkpoints/` directory
4. **Evaluation**: Performance metrics (MSE, MAE, sMAPE) printed to console

## Troubleshooting

Common issues and solutions:

1. **Missing configuration files**: Ensure all YAML files exist in the `configs/` directory
2. **Data loading errors**: Verify your raw data is in the correct format and location
3. **Memory issues**: Reduce batch size in the configuration files
4. **GPU memory errors**: Use a smaller batch size or reduce sequence length

## Customizing for Your Data

To run on your own datasets:

1. Create a new configuration file in `configs/` directory
2. Place your raw data in `data/raw/{dataset_name}/`
3. Run the preprocessing script with your config
4. Train and evaluate the model

Example:
```bash
# Create config
cp configs/ett.yaml configs/my_dataset.yaml

# Modify the config for your dataset
# Edit configs/my_dataset.yaml

# Run the pipeline
python run_quick_test.py --dataset my_dataset --gpu 0
```