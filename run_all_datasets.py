#!/usr/bin/env python3
"""
增强版TimesCLIP一键运行脚本
支持优化训练和多种步长配置，达到train_final_optimized.py的训练效果
"""
import os
import subprocess
import argparse
import sys
import time
import yaml
from pathlib import Path

# List of all datasets
DATASETS = ["ett", "pems", "epf", "exchange", "traffic", "weather", "m4_shortterm"]
M4_FREQUENCIES = ["m4_daily", "m4_hourly", "m4_monthly", "m4_quarterly", "m4_weekly", "m4_yearly"]

# 四种预测步长配置
PREDICTION_HORIZONS = [96, 192, 336, 720]

# 优化配置映射
OPTIMIZED_CONFIGS = {
    "ettm1": "configs/ettm1_optimized.yaml",
    "ettm2": "configs/ettm2.yaml",
    "pems": "configs/pems.yaml",
    "traffic": "configs/traffic.yaml",
    "weather": "configs/weather.yaml",
    "exchange": "configs/exchange.yaml",
    "epf": "configs/epf.yaml",
    "m4_daily": "configs/m4_daily.yaml",
    "m4_hourly": "configs/m4_hourly.yaml",
    "m4_monthly": "configs/m4_monthly.yaml",
    "m4_quarterly": "configs/m4_quarterly.yaml",
    "m4_weekly": "configs/m4_weekly.yaml",
    "m4_yearly": "configs/m4_yearly.yaml",
    "m4_shortterm": "configs/m4_shortterm.yaml"
}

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

def run_command(command, cwd=None, env=None):
    """Run a command and return the result"""
    print(f"Running: {command}")
    try:
        if env:
            result = subprocess.run(command, shell=True, cwd=cwd, env=env, check=True, 
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        else:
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

def train_model(dataset, gpu_id):
    """Train model using original training script"""
    print(f"开始训练 {dataset} 模型")
    
    # 构建训练命令
    config_file = f"configs/{dataset}.yaml"
    cmd = f"python train.py --config {config_file} --gpu {gpu_id}"
    
    print(f"训练命令: {cmd}")
    
    # 执行训练
    return run_command(cmd)


def train_model_optimized(dataset_name, gpu_id=0, horizon=None, fast_mode=False):
    """使用优化配置训练TimesCLIP模型"""
    print(f"\n{'='*50}")
    print(f"训练TimesCLIP优化模型 - {dataset_name}")
    if horizon:
        print(f"预测步长: {horizon}")
    print(f"{'='*50}")
    
    # 确定配置文件
    if horizon:
        # 使用特定步长的优化配置
        config_file = f"configs/{dataset_name}_horizon_{horizon}.yaml"
        if not os.path.exists(config_file):
            print(f"特定步长配置文件 {config_file} 不存在，使用默认优化配置")
            config_file = OPTIMIZED_CONFIGS.get(dataset_name, f"configs/{dataset_name}.yaml")
    else:
        # 使用默认优化配置
        config_file = OPTIMIZED_CONFIGS.get(dataset_name, f"configs/{dataset_name}.yaml")
    
    if not check_file_exists(config_file):
        print(f"配置文件 {config_file} 不存在，跳过训练")
        return False
    
    # 构建训练命令 - train_final_optimized.py 不支持 --gpu 参数，自动检测GPU
    cmd = f"python train_final_optimized.py --config {config_file}"
    
    # 添加快速模式参数
    if fast_mode:
        cmd += " --fast_mode"
    
    print(f"训练命令: {cmd}")
    
    # 设置GPU环境变量
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    return run_command(cmd, env=env)


def train_all_horizons(dataset_name, gpu_id=0, fast_mode=False):
    """训练所有四种步长的模型"""
    print(f"\n{'#'*60}")
    print(f"开始训练 {dataset_name.upper()} 的四种步长模型")
    print(f"{'#'*60}")
    
    results = {}
    for horizon in PREDICTION_HORIZONS:
        print(f"\n{'='*50}")
        print(f"训练 {dataset_name.upper()} - 步长 {horizon}")
        print(f"{'='*50}")
        
        # 检查是否存在特定步长的配置文件
        horizon_config = f"configs/{dataset_name}_horizon_{horizon}.yaml"
        if os.path.exists(horizon_config):
            config_file = horizon_config
            print(f"使用步长专用配置: {horizon_config}")
        else:
            # 动态创建步长配置
            config_file = create_horizon_config(dataset_name, horizon)
            if not config_file:
                print(f"无法为步长 {horizon} 创建配置，跳过")
                results[horizon] = "配置创建失败"
                continue
        
        # 训练模型
        success = train_model_optimized(dataset_name, gpu_id, horizon, fast_mode)
        if success:
            results[horizon] = "训练成功"
        else:
            results[horizon] = "训练失败"
    
    return results


def create_horizon_config(dataset_name, horizon):
    """为特定步长创建配置文件"""
    base_config_file = OPTIMIZED_CONFIGS.get(dataset_name, f"configs/{dataset_name}.yaml")
    
    if not os.path.exists(base_config_file):
        print(f"基础配置文件 {base_config_file} 不存在")
        return None
    
    # 加载基础配置
    with open(base_config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # 更新步长配置
    if 'data' in config:
        config['data']['pred_len'] = horizon
        config['data']['horizon'] = horizon
        # 确保window_size存在，如果不存在则设置为horizon
        if 'window_size' not in config['data']:
            config['data']['window_size'] = horizon
    
    # 更新模型名称
    if 'training' in config:
        config['training']['model_name'] = f"timesclip_{dataset_name}_horizon_{horizon}"
    
    # 确保preprocess配置中的window_size也更新
    if 'preprocess' in config and 'window_size' in config['preprocess']:
        config['preprocess']['window_size'] = horizon
    
    # 保存新配置
    horizon_config_file = f"configs/{dataset_name}_horizon_{horizon}.yaml"
    with open(horizon_config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"创建步长配置: {horizon_config_file}")
    return horizon_config_file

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
    """运行TimesCLIP原始版本"""
    print("TimesCLIP - 原始版一键运行器")
    print("="*60)
    
    # Change to project directory
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    print(f"工作目录: {project_dir}")
    
    # Check if required directories exist
    required_dirs = ["configs", "data", "src"]
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            print(f"必需目录 '{dir_name}' 不存在!")
            return False
    
    # Use provided datasets or default to DATASETS
    if datasets is None:
        datasets = DATASETS
    
    # Process each dataset
    results = {}
    for dataset in datasets:
        print(f"\n{'#'*60}")
        print(f"处理 {dataset.upper()} 数据集")
        print(f"{'#'*60}")
        
        dataset_start_time = time.time()
        
        # 1. Validate dataset
        if not skip_validation:
            if not validate_dataset(dataset):
                print(f"数据集验证失败: {dataset}. 跳过...")
                results[dataset] = "验证失败"
                continue
        
        # 2. Preprocess dataset
        if not skip_preprocessing:
            if not preprocess_dataset(dataset):
                print(f"数据预处理失败: {dataset}. 跳过...")
                results[dataset] = "预处理失败"
                continue
        
        # 3. Train model
        if not skip_training:
            if not train_model(dataset, gpu_id):
                print(f"训练失败: {dataset}. 跳过评估...")
                results[dataset] = "训练失败"
                continue
        
        # 4. Evaluate model
        if not skip_evaluation:
            if not evaluate_model(dataset):
                print(f"评估失败: {dataset}.")
                results[dataset] = "评估失败"
            else:
                results[dataset] = "完成成功"
        else:
            results[dataset] = "训练完成"
        
        dataset_end_time = time.time()
        elapsed_time = dataset_end_time - dataset_start_time
        print(f"\n{dataset.upper()} 数据集处理完成，耗时 {elapsed_time:.2f} 秒")
    
    # Print summary
    print(f"\n{'='*60}")
    print("汇总结果")
    print(f"{'='*60}")
    for dataset, result in results.items():
        print(f"{dataset.upper():12}: {result}")
    
    print(f"\n所有数据集处理完成!")
    return True


def run_all_datasets_optimized(datasets=None, gpu_id=0, skip_validation=False, skip_preprocessing=False, 
                              skip_training=False, skip_evaluation=False, fast_mode=False, 
                              all_horizons=False):
    """运行TimesCLIP优化版本，支持多种步长配置"""
    print("TimesCLIP - 优化版一键运行器")
    print("="*60)
    print("功能特性:")
    print("  ✓ 使用train_final_optimized.py进行优化训练")
    print("  ✓ 支持四种预测步长(96, 192, 336, 720)")
    print("  ✓ 自动创建步长专用配置")
    print("  ✓ 快速模式支持")
    print("="*60)
    
    # Change to project directory
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    print(f"工作目录: {project_dir}")
    
    # Check if required directories exist
    required_dirs = ["configs", "data", "src"]
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            print(f"必需目录 '{dir_name}' 不存在!")
            return False
    
    # Use provided datasets or default to DATASETS
    if datasets is None:
        datasets = DATASETS
    
    # Process each dataset
    results = {}
    for dataset in datasets:
        print(f"\n{'#'*60}")
        print(f"处理 {dataset.upper()} 数据集")
        print(f"{'#'*60}")
        
        dataset_start_time = time.time()
        
        # 1. Validate dataset
        if not skip_validation:
            if not validate_dataset(dataset):
                print(f"数据集验证失败: {dataset}. 跳过...")
                results[dataset] = "验证失败"
                continue
        
        # 2. Preprocess dataset
        if not skip_preprocessing:
            if not preprocess_dataset(dataset):
                print(f"数据预处理失败: {dataset}. 跳过...")
                results[dataset] = "预处理失败"
                continue
        
        # 3. Train model
        if not skip_training:
            if all_horizons:
                # 训练所有四种步长
                horizon_results = train_all_horizons(dataset, gpu_id, fast_mode)
                results[dataset] = horizon_results
                
                # 打印步长训练结果
                print(f"\n{dataset.upper()} 步长训练结果:")
                for horizon, result in horizon_results.items():
                    print(f"  步长 {horizon}: {result}")
            else:
                # 训练单个模型
                if not train_model_optimized(dataset, gpu_id, fast_mode=fast_mode):
                    print(f"训练失败: {dataset}. 跳过评估...")
                    results[dataset] = "训练失败"
                    continue
                else:
                    results[dataset] = "训练成功"
        
        # 4. Evaluate model
        if not skip_evaluation:
            if not evaluate_model(dataset):
                print(f"评估失败: {dataset}.")
                results[dataset] = "评估失败"
            else:
                results[dataset] = "完成成功"
        else:
            results[dataset] = "训练完成"
        
        dataset_end_time = time.time()
        elapsed_time = dataset_end_time - dataset_start_time
        print(f"\n{dataset.upper()} 数据集处理完成，耗时 {elapsed_time:.2f} 秒")
    
    # Print summary
    print(f"\n{'='*60}")
    print("汇总结果")
    print(f"{'='*60}")
    for dataset, result in results.items():
        if isinstance(result, dict):
            # 多步长训练结果
            print(f"{dataset.upper():12}: 多步长训练")
            for horizon, horizon_result in result.items():
                print(f"{' ':14}步长 {horizon}: {horizon_result}")
        else:
            print(f"{dataset.upper():12}: {result}")
    
    print(f"\n所有数据集处理完成!")
    return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='TimesCLIP - 增强版一键运行脚本，支持优化训练和多种步长配置')
    parser.add_argument('--gpu', type=int, default=0, help='GPU设备ID (默认: 0)')
    parser.add_argument('--skip-validation', action='store_true', help='跳过数据集验证')
    parser.add_argument('--skip-preprocessing', action='store_true', help='跳过数据预处理')
    parser.add_argument('--skip-training', action='store_true', help='跳过模型训练')
    parser.add_argument('--skip-evaluation', action='store_true', help='跳过模型评估')
    parser.add_argument('--datasets', type=str, help='逗号分隔的数据集列表 (例如: "ettm1,ettm2,pems")')
    parser.add_argument('--optimized', action='store_true', help='使用优化训练(train_final_optimized.py)')
    parser.add_argument('--all-horizons', action='store_true', help='训练所有四种步长(96, 192, 336, 720)')
    parser.add_argument('--fast-mode', action='store_true', help='启用快速训练模式')
    
    args = parser.parse_args()
    
    # Get datasets to run
    datasets_to_run = get_datasets_to_run(args.datasets)
    print(f"Running on datasets: {', '.join(datasets_to_run)}")
    
    # 根据参数选择运行模式
    if args.optimized or args.all_horizons:
        # 使用优化版本
        success = run_all_datasets_optimized(
            datasets=datasets_to_run,
            gpu_id=args.gpu,
            skip_validation=args.skip_validation,
            skip_preprocessing=args.skip_preprocessing,
            skip_training=args.skip_training,
            skip_evaluation=args.skip_evaluation,
            fast_mode=args.fast_mode,
            all_horizons=args.all_horizons
        )
    else:
        # 使用原始版本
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