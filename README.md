# TimesCLIP: Time Series Forecasting with Vision-Language Alignment

这是一个基于PyTorch实现的TimesCLIP模型，用于时间序列预测，通过视觉和语言模态的对齐来提升预测性能。

## 项目特色

- **多模态对齐**: 结合视觉和语言编码器，实现时间序列的双重表示学习
- **变量选择机制**: 基于交叉注意力的变量选择器，自动识别关键变量
- **高效预处理**: 支持快速图像生成和滑动窗口归一化
- **多数据集支持**: 支持ETT、M4、Exchange、Traffic等多个时间序列数据集
- **优化训练**: 包含对比学习损失、早停机制和模型优化策略

## 项目结构

```
TimesCLIP/
├── README.md                    # 项目说明文档
├── requirements.txt             # Python依赖包列表
├── setup.py                    # 安装脚本
├── configs/                    # 配置文件目录
├── data/                       # 数据目录
├── src/                        # 源代码目录
│   ├── preprocess/             # 预处理模块
│   │   ├── visualize.py        # 时间序列转图像（快速/慢速转换）
│   │   ├── tokenize.py         # 时间序列分词
│   │   ├── dataset.py          # 数据集类
│   │   ├── optimized_dataset.py # 优化数据集类
│   │   └── window_norm.py      # 滑动窗口归一化
│   ├── models/                 # 模型模块
│   │   ├── timesclip.py        # 主模型类
│   │   ├── vision_encoder.py   # 视觉编码器（基于CLIP ViT）
│   │   ├── language_encoder.py # 语言编码器
│   │   ├── generator.py        # 预测生成器
│   │   └── variate_selector.py # 变量选择器
│   ├── losses/                 # 损失函数模块
│   │   └── contrastive.py      # 对比学习损失（双向InfoNCE）
│   ├── engine/                 # 训练引擎
│   │   └── trainer.py          # 训练器类
│   ├── data/                   # 数据加载模块
│   │   ├── load_ett.py         # ETT数据加载
│   │   ├── load_ett_optimized.py # 优化ETT数据加载
│   │   └── load_ett_final.py   # 最终ETT数据加载
│   └── utils/                  # 工具模块
│       ├── metrics.py          # 评估指标
│       └── model_manager.py    # 模型管理
├── local_models/               # 本地预训练模型
│   ├── clip-vit-base-patch32/  # CLIP视觉模型
│   └── clip-text-vit-base-patch32/ # CLIP文本模型
├── checkpoints/                # 模型检查点
│   ├── timesclip_*.pth         # 训练模型文件
│   └── optimized_model.pth     # 优化模型
├── train.py                    # 训练脚本
├── eval.py                     # 评估脚本
├── predict.py                  # 预测脚本
├── preprocess.py               # 预处理脚本
└── run_all_datasets_optimized.py # 优化全数据集运行脚本
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 数据预处理
```bash
python preprocess.py --dataset ettm1 --horizon 96
```

### 2. 模型训练
```bash
python train.py --config configs/ettm1.yaml --gpu 0
```

### 3. 模型评估
```bash
python eval.py --dataset ettm1 --horizon 96 --model-path checkpoints/timesclip_best.pth
```

### 4. 批量运行
```bash
python run_all_datasets_optimized.py --datasets ettm1 --all-horizons --fast-mode
```

## 核心模块说明

### 数据预处理模块 (`src/preprocess/`)
- **visualize.py**: 实现时间序列到图像的转换，支持快速OpenCV生成和高质量matplotlib生成
- **window_norm.py**: 滑动窗口归一化处理，确保数据稳定性
- **tokenize.py**: 时间序列分词，为语言编码器准备输入

### 模型架构模块 (`src/models/`)
- **timesclip.py**: 主模型类，整合视觉编码器、语言编码器、变量选择器和预测生成器
- **vision_encoder.py**: 基于CLIP ViT的视觉编码器，支持多变量输入
- **language_encoder.py**: 修改CLIP文本模型，处理连续时间序列输入
- **variate_selector.py**: 交叉注意力变量选择器，自动识别关键变量

### 对比学习模块 (`src/losses/contrastive.py`)
- **BidirectionalInfoNCE**: 双向InfoNCE损失，对齐视觉和语言特征
- **VariableAlignedInfoNCE**: 变量对齐InfoNCE损失，增强变量选择能力

### 训练引擎 (`src/engine/trainer.py`)
- 支持多GPU训练
- 早停机制和模型保存
- 学习率调度和梯度裁剪

## 模型架构

TimesCLIP通过以下流程处理时间序列数据：

1. **视觉通路**: 时间序列 → 线图图像 → ViT编码器 → 视觉特征
2. **语言通路**: 时间序列 → 补丁分词 → 文本编码器 → 语言特征  
3. **对比对齐**: 使用双向InfoNCE损失对齐两种模态的特征
4. **变量选择**: 基于交叉注意力机制选择最相关的变量
5. **预测生成**: 通过Transformer解码器生成最终预测结果

## 支持的预测范围

- **短期预测**: 96步 (1天)
- **中期预测**: 192步 (2天)  
- **长期预测**: 336步 (3.5天), 720步 (7.5天)

## 性能优化特性

- **快速模式**: 支持快速图像生成和数据处理
- **缓存机制**: 预处理结果缓存，避免重复计算
- **内存优化**: 分批处理和梯度累积
- **并行计算**: 多GPU训练支持

## 引用

如果您使用了此代码，请引用原始TimesCLIP论文。