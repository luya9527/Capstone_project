# Fundus Classifier - 眼底图像分类模型训练框架

眼底图像分类模型训练框架，用于训练和评估眼底图像的多病种分类模型。

## 📋 概述

本模块提供眼底图像分类模型的训练和评估功能，支持多种深度学习模型架构，包括Swin、EfficientNetV2和ConvNeXt等。

## 📁 目录结构

```
fundus_classifier/
├── EDDFS/                 # EDFS数据集
│   ├── Annotation/        # 标注文件
│   │   ├── test.csv       # 测试集标注
│   │   └── train.csv      # 训练集标注
│   ├── OriginalImages/    # 原始图像
│   ├── split2/            # 数据集分割
│   │   ├── test.csv       # 测试集分割
│   │   ├── train.csv      # 训练集分割
│   │   └── val.csv        # 验证集分割
│   ├── dr_amd.py          # DR/AMD分析脚本
│   └── eddfs_look.py      # 数据集查看脚本
├── configs/               # 配置文件
├── datasets/              # 数据集定义
├── models/                # 模型定义
├── scripts/               # 训练脚本
│   └── train_swin.py      # Swin模型训练脚本
├── trainers/              # 训练器
├── utils/                 # 工具函数
│   ├── ema.py             # EMA（指数移动平均）
│   ├── loss.py            # 损失函数
│   ├── metrics.py         # 评估指标
│   └── train_utils.py     # 训练工具
├── cache/                 # 缓存目录
├── test.py                # 模型测试脚本
└── README.md              # 说明文档
```

## 📊 数据集说明

本项目使用**EDFS（Eye Fundus Disease Screening）**数据集，包含多种眼底疾病的图像和标注。

### 数据格式
- **图像格式**: JPG/JPEG/PNG
- **标注格式**: CSV文件，包含图像路径和对应的疾病标签

### 数据集分割
| 数据集 | 用途 | 文件位置 |
|-------|------|---------|
| 训练集 | 模型训练 | `EDFS/split2/train.csv` |
| 验证集 | 模型验证 | `EDFS/split2/val.csv` |
| 测试集 | 模型测试 | `EDFS/split2/test.csv` |

## 🧪 预处理

### 平均亮度计算

使用 `compute_mean_brightness.py` 脚本计算数据集的平均亮度，用于预处理时的亮度归一化。

计算步骤：
1. 遍历数据集中的所有图像
2. 将每个图像转换为灰度图
3. 计算每个图像的平均灰度值
4. 计算所有图像的平均灰度值

### 预处理流程
1. **亮度归一化**：将图像亮度调整到目标平均亮度
2. **对比度增强**：使用CLAHE算法增强图像对比度
3. **降噪处理**：使用非局部均值降噪和双边滤波
4. **尺寸缩放**：统一调整为448×448像素

## 🚀 模型训练

### 支持的模型

| 模型名称 | 类型 | 来源 |
|---------|------|------|
| Swin-Tiny | Transformer | timm库 |
| EfficientNetV2-S | CNN | timm库 |
| ConvNeXt-Tiny | CNN | timm库 |

### 训练配置

| 参数 | 建议值 | 说明 |
|------|--------|------|
| 学习率 | 1e-4 | 初始学习率 |
| 批大小 | 32 | 训练批次大小 |
| epochs | 100 | 训练轮数 |
| 权重衰减 | 1e-5 | L2正则化系数 |
| 图像大小 | 448x448 | 输入图像尺寸 |

### 训练脚本

训练脚本位于 `scripts/` 目录中：
- `train_swin.py` - Swin模型训练

### 模型权重

训练好的模型权重应放置在 `eye_fundus_web/diagnosis/weights/` 目录中，供Web系统调用。

## 🔧 工具函数

### 损失函数
- 支持多标签分类损失
- 支持分级分类损失

### 评估指标
- 准确率（Accuracy）
- F1分数（F1-Score）
- AUC-ROC

## 📈 评估方法

模型评估包括：
1. **多标签分类评估**：使用Hamming Loss、F1-Score等指标
2. **DR分级评估**：使用Kappa系数、准确率
3. **AMD分级评估**：使用Kappa系数、准确率

## 📝 相关文档

- [SYSTEM_DESIGN.md](../SYSTEM_DESIGN.md) - 系统设计文档
- [SYSTEM_IMPLEMENTATION.md](../SYSTEM_IMPLEMENTATION.md) - 系统实现文档
- [MODEL_TRAINING_GUIDE.md](../MODEL_TRAINING_GUIDE.md) - 模型训练指南

## ⚠️ 注意事项

1. 确保EDFS数据集已正确放置在指定目录中
2. 在训练模型前，建议先计算数据集的平均亮度
3. 缓存目录用于存储预处理后的图像，可提高训练和推理速度
4. 训练好的模型权重需复制到Web系统的权重目录

---

**模块状态**: ✅ 已完成模型训练框架开发
