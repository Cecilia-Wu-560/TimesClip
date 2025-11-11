# TimesCLIP 使用指南

本文档详细介绍了如何在服务器上安装、配置和运行 TimesCLIP 项目。

## 系统要求

- Python 3.7 或更高版本
- CUDA 兼容 GPU（推荐）
- 至少 16GB RAM
- 至少 20GB 可用磁盘空间

## 安装步骤

### 1. 克隆项目代码

```bash
git clone <repository-url>
cd TimesCLIP
```

### 2. 创建虚拟环境（推荐）

```bash
# 使用 conda
conda create -n timesclip python=3.8
conda activate timesclip

# 或者使用 venv
python -m venv timesclip_env
source timesclip_env/bin/activate  # Linux/Mac
# 或
timesclip_env\Scripts\activate     # Windows
```

### 3. 安装依赖包

```bash
pip install -r requirements.txt
```

如果遇到网络问题，可以使用国内镜像源：
```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 数据准备

### 1. 下载数据集

对于 M4 数据集：
```bash
./scripts/download_data.sh
```

或者手动下载数据集并放置在以下目录结构中：
```
data/
└── raw/
    └── m4/
        ├── train/
        ├── test/
        └── info.txt
```

### 2. 数据预处理

```bash
./scripts/preprocess.sh configs/m4_shortterm.yaml
```

这将执行以下操作：
- 将时间序列转换为图像
- 对时间序列进行分块处理
- 生成模型训练所需的格式

## 模型训练

### 1. 基本训练

```bash
./scripts/train.sh configs/m4_shortterm.yaml
```

这将使用默认配置开始训练模型。

### 2. 自定义训练参数

您可以通过修改配置文件或直接在命令行中指定参数来调整训练过程：

```bash
python train.py --config configs/m4_shortterm.yaml --gpu 0
```

### 3. 训练监控

训练过程中会自动记录以下信息：
- 损失值变化
- 验证集性能
- 学习率调整
- 最佳模型检查点

日志文件保存在 `logs/` 目录中。

## 模型评估

### 1. 基本评估

训练完成后，可以使用以下命令评估模型性能：

```bash
./scripts/eval.sh configs/m4_shortterm.yaml checkpoints/best_model.pth
```

### 2. 自定义评估

```bash
python eval.py --config configs/m4_shortterm.yaml --checkpoint checkpoints/best_model.pth --gpu 0
```

## 模型推理

### 1. 使用预训练模型进行预测

```bash
python predict.py --config configs/m4_shortterm.yaml --model checkpoints/best_model.pth --input data/sample_input.npy --output predictions.npy
```

### 2. 可视化结果

```bash
python visualize_results.py --input data/sample_input.npy --predictions predictions.npy --output results.png
```

## 配置文件说明

配置文件位于 `configs/` 目录中，主要参数包括：

### 数据参数
- `history`: 输入序列长度
- `horizon`: 预测序列长度
- `patch_len`: 时间序列分块长度

### 模型参数
- `d_model`: 模型维度
- `vit_model`: Vision Transformer 模型名称

### 训练参数
- `batch_size`: 批次大小
- `learning_rate`: 学习率
- `epochs`: 训练轮数

## 性能优化建议

### 1. GPU 设置
确保 CUDA 可用并正确配置：
```bash
nvidia-smi
```

### 2. 内存优化
如果显存不足，可以调整：
- 减小 batch_size
- 启用梯度累积
- 使用混合精度训练

### 3. 分布式训练
对于大规模数据集，可以启用多 GPU 训练：
```bash
python train.py --config configs/m4_shortterm.yaml --gpu 0,1,2,3
```

## 故障排除

### 1. 依赖安装问题
如果遇到依赖安装问题，尝试：
```bash
pip install --upgrade pip
pip install -r requirements.txt --no-cache-dir
```

### 2. CUDA 相关错误
确保 CUDA 版本与 PyTorch 兼容：
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. 内存不足
减小批次大小或启用梯度裁剪：
```yaml
training:
  batch_size: 32  # 减小批次大小
  clip_grad_norm: 1.0  # 启用梯度裁剪
```

## 结果可视化

训练完成后，可以使用可视化工具查看结果：

```bash
python visualize_results.py --input sample_data/input.npy --predictions sample_data/predictions.npy --true sample_data/true.npy
```

这将生成时间序列预测结果图，便于分析模型性能。

## 项目结构说明

```
TimesCLIP/
├── configs/          # 配置文件
├── data/             # 数据目录
├── scripts/          # 脚本文件
├── src/              # 源代码
│   ├── models/       # 模型定义
│   ├── preprocess/   # 数据预处理
│   ├── losses/       # 损失函数
│   ├── engine/       # 训练引擎
│   └── utils/        # 工具函数
├── checkpoints/      # 模型检查点
└── logs/             # 日志文件
```

## 联系方式

如有问题，请联系项目维护者或提交 GitHub issue。