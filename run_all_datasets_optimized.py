#!/usr/bin/env python3
"""
TimesCLIP优化版一键运行脚本
支持多步长训练、模型管理和配置整合
"""
import os
import subprocess
import argparse
import sys
import time
import yaml
import shutil
from pathlib import Path

# 数据集列表
DATASETS = ["ettm1", "ettm2", "pems", "traffic", "weather", "exchange", "epf"]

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
    "epf": "configs/epf.yaml"
}

# 多步长配置模板
HORIZON_CONFIG_TEMPLATE = {
    "data": {
        "seq_len": 96,
        "patch_len": 16,
        "stride": 8,
        "history": 336,
        "window_norm": True,
        "window_size": 96
    },
    "model": {
        "d_model": 512,
        "n_heads": 8,
        "num_layers": 6,
        "d_ff": 2048,
        "dropout": 0.1,
        "activation": "gelu",
        "vit_model": "./local_models/clip-vit-base-patch32",
        "text_model": "./local_models/clip-text-vit-base-patch32",
        "freeze_vision": False,
        "freeze_text": False,
        "use_variate_selector": True,
        "variate_selector_type": "cross_attention",
        "generator_type": "direct",
        "contrastive_loss_mode": "bidirectional",
        "contrastive_weight": 0.0001
    },
    "training": {
        "batch_size": 32,
        "learning_rate": 5e-4,
        "weight_decay": 1e-5,
        "num_epochs": 100,
        "patience": 15,
        "lr_scheduler": "cosine",
        "warmup_steps": 500,
        "loss_weights": {
            "forecast": 1.0,
            "contrastive": 0.05
        },
        "save_dir": "./checkpoints"
    },
    "evaluation": {
        "eval_batch_size": 32
    },
    "performance": {
        "mixed_precision": True,
        "num_workers": 4
    }
}


def run_command(command, cwd=None, env=None):
    """运行命令并返回结果"""
    print(f"执行命令: {command}")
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
        print(f"命令执行失败: {command}")
        print(f"错误输出: {e.stderr}")
        return False


def check_file_exists(file_path):
    """检查文件是否存在"""
    if os.path.exists(file_path):
        print(f"✓ 找到文件 {file_path}")
        return True
    else:
        print(f"✗ 文件不存在 {file_path}")
        return False


def cleanup_old_models(dataset_name, horizon):
    """清理旧的模型文件"""
    checkpoint_dir = Path("checkpoints")
    if not checkpoint_dir.exists():
        return
    
    # 查找并删除旧的模型文件
    pattern = f"*{dataset_name}*horizon*{horizon}*"
    for file_path in checkpoint_dir.glob(pattern):
        if file_path.is_file():
            print(f"删除旧模型: {file_path}")
            file_path.unlink()


def create_multi_horizon_config(dataset_name):
    """为数据集创建多步长配置文件"""
    config_file = f"configs/{dataset_name}_multi_horizon.yaml"
    
    # 如果配置文件已存在，直接返回
    if os.path.exists(config_file):
        print(f"多步长配置文件已存在: {config_file}")
        return config_file
    
    # 创建配置
    config = HORIZON_CONFIG_TEMPLATE.copy()
    config["data"]["dataset_name"] = dataset_name
    config["data"]["data_file"] = f"{dataset_name.upper()}.csv"
    config["training"]["model_name"] = f"timesclip_{dataset_name}_multi_horizon"
    
    # 保存配置
    with open(config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"创建多步长配置: {config_file}")
    return config_file


def train_with_horizon(dataset_name, horizon, gpu_id=0, fast_mode=False):
    """使用特定步长训练模型"""
    print(f"\n{'='*50}")
    print(f"训练 {dataset_name.upper()} - 步长 {horizon}")
    print(f"{'='*50}")
    
    # 清理旧模型
    cleanup_old_models(dataset_name, horizon)
    
    # 使用多步长配置文件
    config_file = f"configs/{dataset_name}_multi_horizon.yaml"
    if not os.path.exists(config_file):
        config_file = create_multi_horizon_config(dataset_name)
    
    # 创建临时配置文件（包含特定步长）
    temp_config_file = f"configs/{dataset_name}_horizon_{horizon}_temp.yaml"
    
    # 加载基础配置
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # 更新步长配置
    config["data"]["pred_len"] = horizon
    config["data"]["horizon"] = horizon
    config["data"]["window_size"] = horizon
    config["training"]["model_name"] = f"timesclip_{dataset_name}_horizon_{horizon}"
    
    # 保存临时配置
    with open(temp_config_file, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    # 构建训练命令
    cmd = f"python train_final_optimized.py --config {temp_config_file}"
    if fast_mode:
        cmd += " --fast_mode"
    
    print(f"训练命令: {cmd}")
    
    # 设置GPU环境变量
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    # 执行训练
    success = run_command(cmd, env=env)
    
    # 删除临时配置文件
    if os.path.exists(temp_config_file):
        os.remove(temp_config_file)
    
    return success


def train_all_horizons(dataset_name, gpu_id=0, fast_mode=False):
    """训练所有四种步长的模型"""
    print(f"\n{'#'*60}")
    print(f"开始训练 {dataset_name.upper()} 的四种步长模型")
    print(f"{'#'*60}")
    
    results = {}
    for horizon in PREDICTION_HORIZONS:
        success = train_with_horizon(dataset_name, horizon, gpu_id, fast_mode)
        if success:
            results[horizon] = "训练成功"
        else:
            results[horizon] = "训练失败"
    
    return results


def run_all_datasets_optimized(datasets=None, gpu_id=0, skip_validation=False, 
                              skip_preprocessing=False, skip_training=False, 
                              skip_evaluation=False, fast_mode=False, all_horizons=False):
    """运行TimesCLIP优化版本"""
    print("TimesCLIP - 优化版一键运行器")
    print("="*60)
    print("功能特性:")
    print("  ✓ 使用train_final_optimized.py进行优化训练")
    print("  ✓ 支持四种预测步长(96, 192, 336, 720)")
    print("  ✓ 自动清理旧模型文件")
    print("  ✓ 多步长配置整合到单一文件")
    print("  ✓ 快速模式支持")
    print("="*60)
    
    # 切换到项目目录
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    print(f"工作目录: {project_dir}")
    
    # 检查必需目录
    required_dirs = ["configs", "data", "src"]
    for dir_name in required_dirs:
        if not os.path.exists(dir_name):
            print(f"必需目录 '{dir_name}' 不存在!")
            return False
    
    # 使用提供的数据集或默认数据集
    if datasets is None:
        datasets = DATASETS
    
    # 处理每个数据集
    results = {}
    for dataset in datasets:
        print(f"\n{'#'*60}")
        print(f"处理 {dataset.upper()} 数据集")
        print(f"{'#'*60}")
        
        dataset_start_time = time.time()
        
        # 1. 验证数据集
        if not skip_validation:
            if not validate_dataset(dataset):
                print(f"数据集验证失败: {dataset}. 跳过...")
                results[dataset] = "验证失败"
                continue
        
        # 2. 预处理数据
        if not skip_preprocessing:
            if not preprocess_dataset(dataset):
                print(f"数据预处理失败: {dataset}. 跳过...")
                results[dataset] = "预处理失败"
                continue
        
        # 3. 训练模型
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
                if not train_with_horizon(dataset, 96, gpu_id, fast_mode):
                    print(f"训练失败: {dataset}. 跳过评估...")
                    results[dataset] = "训练失败"
                    continue
                else:
                    results[dataset] = "训练成功"
        
        # 4. 评估模型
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
    
    # 打印汇总结果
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


def validate_dataset(dataset_name):
    """验证数据集"""
    print(f"\n{'='*50}")
    print(f"验证 {dataset_name} 数据集")
    print(f"{'='*50}")
    
    config_file = f"configs/{dataset_name}.yaml"
    if not check_file_exists(config_file):
        print(f"配置文件不存在: {config_file}. 跳过...")
        return False
    
    # 运行验证脚本
    cmd = f"python validate_datasets.py --dataset {dataset_name} --config {config_file}"
    return run_command(cmd)


def preprocess_dataset(dataset_name):
    """预处理数据集"""
    print(f"\n{'='*50}")
    print(f"预处理 {dataset_name} 数据集")
    print(f"{'='*50}")
    
    config_file = f"configs/{dataset_name}.yaml"
    if not check_file_exists(config_file):
        print(f"配置文件不存在: {config_file}. 跳过...")
        return False
    
    # 运行预处理脚本
    cmd = f"python preprocess.py --config {config_file}"
    return run_command(cmd)


def evaluate_model(dataset_name):
    """评估训练好的模型"""
    print(f"\n{'='*50}")
    print(f"评估 {dataset_name} 模型")
    print(f"{'='*50}")
    
    config_file = f"configs/{dataset_name}.yaml"
    if not check_file_exists(config_file):
        print(f"配置文件不存在: {config_file}. 跳过...")
        return False
    
    # 运行评估脚本
    cmd = f"python eval.py --config {config_file}"
    return run_command(cmd)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='TimesCLIP优化版一键运行脚本')
    parser.add_argument('--datasets', nargs='+', help='要处理的数据集列表 (例如: ettm1 ettm2 pems)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU设备ID (默认: 0)')
    parser.add_argument('--skip-validation', action='store_true', help='跳过数据集验证')
    parser.add_argument('--skip-preprocessing', action='store_true', help='跳过数据预处理')
    parser.add_argument('--skip-training', action='store_true', help='跳过模型训练')
    parser.add_argument('--skip-evaluation', action='store_true', help='跳过模型评估')
    parser.add_argument('--all-horizons', action='store_true', help='训练所有四种步长(96, 192, 336, 720)')
    parser.add_argument('--fast-mode', action='store_true', help='启用快速训练模式')
    
    args = parser.parse_args()
    
    # 获取要运行的数据集
    datasets_to_run = args.datasets if args.datasets else DATASETS
    print(f"运行数据集: {', '.join(datasets_to_run)}")
    
    # 运行优化版本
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
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()