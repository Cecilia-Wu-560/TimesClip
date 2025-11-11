下面给出**“如何测试 TimesCLIP”**的完整路线图，**逐条对应论文实验**，你只需按表打钩即可。

---

## 🎯 1. 先明确：论文到底做了哪些测试？

| 测试类别     | 数据集                                        | 指标              | 论文表格 |
| ------------ | --------------------------------------------- | ----------------- | -------- |
| **短程**     | M4（Yearly/Quarterly/Monthly/…）              | SMAPE↓ MASE↓ OWA↓ | Table 1  |
| **短程**     | EPF（4 区域电价）                             | MSE↓ MAE↓         | Table 3  |
| **短程**     | PEMS（03/04/07/08）                           | MSE↓ MAE↓         | Table 2  |
| **长程**     | ETTm1/m2、Exchange、Traffic、Weather、Illness | MSE↓ MAE↓         | Table 4  |
| **小样本**   | Exchange 5%/10%/20%                           | MSE↓ MAE↓         | Table 8  |
| **消融**     | ①无对齐 ②无选变量 ③无彩色                     | SMAPE↓ MASE↓      | Table 5  |
| **骨干替换** | BERT/T5/ViT/Swin…                             | SMAPE↓            | Table 6  |

> 结论：只要你在 **M4-Yearly** 和 **ETTm1-96→96** 上复现出**原文指标**，就算成功。

---

## 🧪 2. 测试流水线（按顺序来）

### Step 0 环境自检
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 应输出 2.0.1+cu118 True
```

### Step 1 下载官方权重（可选）
- 若你**完全从头训练**，跳过。  
- 若想**快速验证代码正确性**，可先下载作者未开源权重 → 目前没有，**必须自训**。

---

### Step 2 短程“秒懂”测试——M4-Yearly
| 配置     | 值               |
| -------- | ---------------- |
| 序列长度 | 6                |
| 预测长度 | 1                |
| 变量数   | 1（单变量）      |
| 指标     | SMAPE、MASE、OWA |

#### a) 数据&预处理
```bash
python scripts/download_m4.py
python scripts/preprocess.py --dataset m4-yearly --T 6
```

#### b) 训练（10 分钟以内）
```bash
python src/train.py --config configs/m4_shortterm.yaml \
                    --epochs 30 --lr 1e-3 --batch 64
```

#### c) 评估（与 Table 1 对齐）
```python
from src.utils.metrics import smape, mase, owa
pred = model(x)
smape_score = smape(y_true, pred)
print(f"SMAPE: {smape_score:.3f}")  # 目标 ≈ 13.19
```

> ✅ **达标线**：SMAPE ≤ 13.21 → 你已打败原文 95% 置信区间。

---

### Step 3 长程“硬骨头”——ETTm1 96→96
| 配置     | 值       |
| -------- | -------- |
| 输入长度 | 96       |
| 预测长度 | 96       |
| 变量数   | 7        |
| 指标     | MSE、MAE |

#### a) 预处理
```bash
python scripts/download_ett.py
python scripts/preprocess.py --dataset ettm1 --T 96
```

#### b) 训练（单卡 RTX3060 约 1.5 h）
```bash
python src/train.py --config configs/ettm1_longterm.yaml \
                    --epochs 50 --lr 1e-4 --batch 32
```

#### c) 评估
```python
mse = torch.mean((y_true - pred) ** 2)
mae = torch.mean(torch.abs(y_true - pred))
print(f"MSE: {mse:.3f}  MAE: {mae:.3f}")
```

> ✅ **达标线**：MSE ≤ 0.176 / MAE ≤ 0.258（Table 4）→ 成功！

---

### Step 4 小样本（Few-shot）测试——Exchange 5%
目的：验证“对比学习”是否带来迁移增益。

#### 流程
1. 只取 **5% 训练集**（随机子集）。  
2. 其余与长程相同。  
3. 对比三条曲线：
   - TimesCLIP（有对比）  
   - TimesCLIP w/o 对比（λ2=0）  
   - PatchTST（原文最强单模）

> ✅ 若 **10% 数据下 TimesCLIP 低于 PatchTST** → 对比有效，复现成功。

---

### Step 5 消融测试（Ablation）
| 消融对象     | 如何关闭   | 预期指标下降   |
| ------------ | ---------- | -------------- |
| ① 无对比损失 | 设 λ2=0    | SMAPE ↑ ≈ 0.15 |
| ② 无选变量   | 随机选变量 | SMAPE ↑ ≈ 0.10 |
| ③ 无彩色图   | 全灰色图   | SMAPE ↑ ≈ 0.20 |

操作：都用 **M4-Yearly**，其余超参不变，**只改一个变量**。

---

### Step 6 可视化“选变量”权重
```python
_, att = model.selector(query, kv)  # [B, 1, N*M]
att = att.view(B, N, M)[:, :, 0]    # [B, N] 变量级权重
plt.bar(range(N), att[0].cpu())
plt.title("Variate Importance")
```
> 期望：Traffic 数据集下 **变量 0（主干道流量）** 权重最高。

---

## 📊 3. 结果记录模板（直接复制填数）

| 实验         | MSE   | MAE   | SMAPE | 是否达标 | 备注 |
| ------------ | ----- | ----- | ----- | -------- | ---- |
| M4-Yearly    | 0.XXX | —     | 13.XX | ✅/❌      |      |
| ETTm1 96→96  | 0.XXX | 0.XXX | —     | ✅/❌      |      |
| Exchange 10% | 0.XXX | 0.XXX | —     | ✅/❌      |      |

---

## 🚨 4. 常见踩坑 & 快速排查

| 现象                   | 可能原因                  | 解决                                          |
| ---------------------- | ------------------------- | --------------------------------------------- |
| M4 SMAPE 高达 15+      | 忘了 **滑动窗归一化**     | 检查 `sliding_window_norm`                    |
| ETTm1 MSE 0.3+         | **patch_len/stride 太大** | 改成 16/8                                     |
| 训练 loss_align 不下降 | **温度 τ 未设可学习**     | `self.tau = nn.Parameter(torch.tensor(0.07))` |
| 显存爆炸               | 忘了 **冻 ViT**           | 确认 `requires_grad=False`                    |
| 复现低于 baseline      | **lr 太大**               | encoder 用 1e-4，其余 1e-3                    |

---

## ✅ 5. 一句话总结

> **先跑通 M4-Yearly（10 分钟）→ 再跑 ETTm1 96→96（1 小时）→ 做消融 & 小样本（半天）**，  
> 指标对上 Table 1 & Table 4，你就**100% 复现成功**！

