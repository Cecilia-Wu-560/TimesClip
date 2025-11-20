#!/usr/bin/env python3
"""
TimesCLIP 模型管理器
功能：自动清理旧模型，管理模型文件
"""
import os
import shutil
import glob
from pathlib import Path
import re


class ModelManager:
    """模型管理器类"""
    
    def __init__(self, checkpoint_dir="checkpoints"):
        """初始化模型管理器"""
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
    
    def get_model_files(self, dataset_name=None, horizon=None, model_type=None):
        """获取符合条件的模型文件"""
        # 获取所有.pth文件
        all_files = list(self.checkpoint_dir.glob("*.pth"))
        
        # 根据条件过滤文件
        filtered_files = []
        for file_path in all_files:
            filename = file_path.name.lower()
            
            # 检查数据集名称
            if dataset_name and dataset_name.lower() not in filename:
                continue
                
            # 检查步长
            if horizon:
                horizon_str = str(horizon)
                if f"horizon{horizon_str}" not in filename and f"horizon_{horizon_str}" not in filename:
                    continue
                    
            # 检查模型类型
            if model_type and model_type.lower() not in filename:
                continue
                
            filtered_files.append(file_path)
        
        return filtered_files
    
    def cleanup_old_models(self, dataset_name, horizon, keep_best=True):
        """清理指定数据集和步长的旧模型"""
        print(f"清理 {dataset_name} 数据集步长 {horizon} 的旧模型...")
        
        # 获取所有相关模型文件
        model_files = self.get_model_files(dataset_name, horizon)
        
        if not model_files:
            print("未找到相关模型文件")
            return
        
        # 按修改时间排序（最新的在前）
        model_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # 保留最佳模型（如果有）
        best_model = None
        if keep_best:
            best_model = self.find_best_model(model_files)
        
        # 删除旧模型
        deleted_count = 0
        for model_file in model_files:
            if model_file != best_model:
                print(f"删除旧模型: {model_file.name}")
                model_file.unlink()
                deleted_count += 1
        
        print(f"清理完成，删除了 {deleted_count} 个旧模型")
        if best_model:
            print(f"保留最佳模型: {best_model.name}")
    
    def find_best_model(self, model_files):
        """从模型文件中找出最佳模型"""
        # 优先选择包含"best"或"final"的模型
        for model_file in model_files:
            if "best" in model_file.name.lower() or "final" in model_file.name.lower():
                return model_file
        
        # 如果没有最佳模型标记，选择最新的
        return model_files[0] if model_files else None
    
    def cleanup_all_old_models(self, keep_best=True):
        """清理所有数据集的旧模型"""
        print("清理所有数据集的旧模型...")
        
        # 获取所有模型文件
        all_model_files = self.get_model_files()
        
        if not all_model_files:
            print("未找到任何模型文件")
            return
        
        # 按数据集和步长分组
        model_groups = {}
        for model_file in all_model_files:
            dataset, horizon = self.parse_model_info(model_file.name)
            if dataset and horizon:
                key = (dataset, horizon)
                if key not in model_groups:
                    model_groups[key] = []
                model_groups[key].append(model_file)
        
        # 清理每个组
        total_deleted = 0
        for (dataset, horizon), files in model_groups.items():
            print(f"\n处理 {dataset} - 步长 {horizon}:")
            
            # 按修改时间排序
            files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            # 保留最佳模型
            best_model = self.find_best_model(files) if keep_best else None
            
            # 删除旧模型
            deleted_count = 0
            for model_file in files:
                if model_file != best_model:
                    print(f"  删除: {model_file.name}")
                    model_file.unlink()
                    deleted_count += 1
            
            total_deleted += deleted_count
            if best_model:
                print(f"  保留: {best_model.name}")
        
        print(f"\n清理完成，总共删除了 {total_deleted} 个旧模型")
    
    def parse_model_info(self, filename):
        """从文件名解析数据集和步长信息"""
        # 常见数据集名称
        datasets = ["ettm1", "ettm2", "pems", "traffic", "weather", "exchange", "epf"]
        
        dataset = None
        horizon = None
        
        # 查找数据集名称
        for ds in datasets:
            if ds in filename.lower():
                dataset = ds
                break
        
        # 查找步长信息
        horizon_pattern = r'horizon[_-]?(\d+)'
        match = re.search(horizon_pattern, filename.lower())
        if match:
            horizon = int(match.group(1))
        
        return dataset, horizon
    
    def get_model_stats(self):
        """获取模型统计信息"""
        all_model_files = self.get_model_files()
        
        if not all_model_files:
            print("模型目录为空")
            return
        
        # 按数据集和步长统计
        stats = {}
        total_size = 0
        
        for model_file in all_model_files:
            dataset, horizon = self.parse_model_info(model_file.name)
            if dataset and horizon:
                key = f"{dataset}_horizon_{horizon}"
                if key not in stats:
                    stats[key] = {
                        'count': 0,
                        'total_size': 0,
                        'files': []
                    }
                
                file_size = model_file.stat().st_size
                stats[key]['count'] += 1
                stats[key]['total_size'] += file_size
                stats[key]['files'].append({
                    'name': model_file.name,
                    'size': file_size,
                    'mtime': model_file.stat().st_mtime
                })
                total_size += file_size
        
        # 打印统计信息
        print(f"模型目录: {self.checkpoint_dir}")
        print(f"总模型文件数: {len(all_model_files)}")
        print(f"总占用空间: {total_size / (1024**3):.2f} GB")
        print("\n按数据集和步长统计:")
        
        for key, info in stats.items():
            print(f"\n{key}:")
            print(f"  文件数量: {info['count']}")
            print(f"  占用空间: {info['total_size'] / (1024**3):.2f} GB")
            
            # 按修改时间排序
            info['files'].sort(key=lambda x: x['mtime'], reverse=True)
            print(f"  最新文件: {info['files'][0]['name']}")
    
    def backup_models(self, backup_dir="model_backup"):
        """备份模型文件"""
        backup_path = Path(backup_dir)
        backup_path.mkdir(exist_ok=True)
        
        model_files = self.get_model_files()
        
        if not model_files:
            print("没有模型文件需要备份")
            return
        
        print(f"备份模型文件到 {backup_dir}...")
        
        for model_file in model_files:
            backup_file = backup_path / model_file.name
            shutil.copy2(model_file, backup_file)
            print(f"备份: {model_file.name}")
        
        print(f"备份完成，共备份 {len(model_files)} 个文件")


def main():
    """主函数 - 命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='TimesCLIP 模型管理器')
    parser.add_argument('--cleanup', action='store_true', help='清理旧模型')
    parser.add_argument('--dataset', type=str, help='指定数据集名称')
    parser.add_argument('--horizon', type=int, help='指定预测步长')
    parser.add_argument('--stats', action='store_true', help='显示模型统计信息')
    parser.add_argument('--backup', action='store_true', help='备份模型文件')
    parser.add_argument('--keep-best', action='store_true', default=True, 
                        help='清理时保留最佳模型（默认启用）')
    
    args = parser.parse_args()
    
    manager = ModelManager()
    
    if args.stats:
        manager.get_model_stats()
    elif args.backup:
        manager.backup_models()
    elif args.cleanup:
        if args.dataset and args.horizon:
            manager.cleanup_old_models(args.dataset, args.horizon, args.keep_best)
        else:
            manager.cleanup_all_old_models(args.keep_best)
    else:
        print("请指定操作类型：--stats, --backup, 或 --cleanup")


if __name__ == "__main__":
    main()