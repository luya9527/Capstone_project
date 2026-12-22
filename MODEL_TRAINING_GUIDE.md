# 眼底图像分类模型训练指南

本指南详细介绍了眼底图像分类模型的训练流程，包括数据准备、模型选择、训练配置和评估方法。

## 1. 数据集准备

### 1.1 数据集介绍

本项目使用**EDFS（Eye Fundus Disease Screening）**数据集，包含多种眼底疾病的图像和标注。

**数据集位置**：`fundus_classifier/EDFS/`

**数据集结构**：

```
EDFS/
├── Annotation/        # 标注文件
│   ├── test.csv       # 测试集标注
│   └── train.csv      # 训练集标注
├── OriginalImages/    # 原始图像
├── split2/            # 数据集分割
│   ├── test.csv       # 测试集分割
│   ├── train.csv      # 训练集分割
│   └── val.csv        # 验证集分割
└── eddfs_look.py      # 数据集查看脚本
```

### 1.2 数据格式

**图像格式**：JPG/JPEG/PNG

**标注格式**：CSV文件，包含图像路径和对应的疾病标签。

### 1.3 数据预处理

**平均亮度计算**：
1. 运行`compute_mean_brightness.py`脚本计算数据集的平均亮度
2. 命令：`python compute_mean_brightness.py`
3. 输出：数据集的平均亮度值，用于预处理时的亮度归一化

**预处理步骤**：
1. **亮度归一化**：将图像亮度调整到目标平均亮度
2. **对比度增强**：使用CLAHE算法增强图像对比度
3. **降噪处理**：使用非局部均值降噪和双边滤波

## 2. 模型选择

### 2.1 模型架构

本项目使用以下模型进行训练和推理：

| 模型名称 | 类型 | 用途 | 来源 |
|---------|------|------|------|
| Swin-Tiny | Transformer | 特征提取 | timm库 |
| EfficientNetV2-S | CNN | 特征提取 | timm库 |
| ConvNeXt-Tiny | CNN | 特征提取 | timm库 |
| 融合模型 | 自定义 | 结果融合 | 自定义实现 |

### 2.2 模型定义

模型定义位于`eye_fundus_web/diagnosis/models/`目录中：

- **SwinModel**：基于Swin-Tiny的模型实现
- **EfficientNetV2Model**：基于EfficientNetV2-S的模型实现
- **ConvNeXtModel**：基于ConvNeXt-Tiny的模型实现
- **GradingFusionModel**：用于DR和AMD分级的融合模型

## 3. 训练配置

### 3.1 环境配置

**依赖项**：
- Python 3.12+
- PyTorch 2.0+
- OpenCV 4.8+
- timm 0.9+
- NumPy
- Pillow

**安装依赖**：
```bash
pip install -r requirements.txt
```

### 3.2 训练参数

| 参数 | 建议值 | 说明 |
|------|--------|------|
| 学习率 | 1e-4 | 初始学习率 |
| 批大小 | 32 | 训练批次大小 |
|  epochs | 100 | 训练轮数 |
| 权重衰减 | 1e-5 | L2正则化系数 |
| 图像大小 | 448x448 | 输入图像尺寸 |
| 预训练 | True | 使用预训练权重 |

### 3.3 数据增强

**增强策略**：
- 随机水平翻转
- 随机垂直翻转
- 随机旋转（±15度）
- 随机缩放（0.9-1.1倍）
- 随机亮度调整
- 随机对比度调整

## 4. 训练流程

### 4.1 数据加载

1. **加载数据集**：从EDFS数据集加载图像和标注
2. **数据分割**：使用`split2/`目录中的分割文件将数据分为训练集、验证集和测试集
3. **数据加载器**：创建PyTorch数据加载器，支持批量加载和数据增强

### 4.2 模型训练

1. **初始化模型**：加载预训练模型或初始化新模型
2. **设置优化器**：使用AdamW优化器
3. **设置损失函数**：使用二元交叉熵损失（多标签分类）
4. **训练循环**：
   - 前向传播
   - 计算损失
   - 反向传播
   - 更新参数
   - 验证模型
5. **保存模型**：保存最佳模型权重

### 4.3 模型评估

1. **测试集评估**：在测试集上评估模型性能
2. **指标计算**：
   - 准确率（Accuracy）
   - 精确率（Precision）
   - 召回率（Recall）
   - F1分数（F1-Score）
   - AUC-ROC
3. **混淆矩阵**：生成混淆矩阵分析模型性能

## 5. 模型融合

### 5.1 融合策略

本项目采用**平均融合**策略，将多个模型的预测结果进行平均：

1. **独立训练**：分别训练Swin、EfficientNetV2和ConvNeXt模型
2. **模型推理**：使用每个模型对测试图像进行推理
3. **结果融合**：计算多个模型预测概率的平均值
4. **阈值处理**：使用阈值（0.5）将概率转换为二分类结果

### 5.2 融合模型实现

融合模型实现位于`diagnosis/utils/model_loader.py`文件中的`ensemble_predict`函数：

```python
def ensemble_predict(images, transform):
    # 加载多个模型
    model_swin = load_model('swin', len(DISEASE_LABELS))
    model_effnet = load_model('efficientnetv2', len(DISEASE_LABELS))
    model_convnext = load_model('convnext', len(DISEASE_LABELS))
    
    # 预测
    all_probs = []
    for image in images:
        # 每个模型的预测
        prob_swin = torch.sigmoid(model_swin(image_tensor)).squeeze().cpu().numpy()
        prob_effnet = torch.sigmoid(model_effnet(image_tensor)).squeeze().cpu().numpy()
        prob_convnext = torch.sigmoid(model_convnext(image_tensor)).squeeze().cpu().numpy()
        
        # 融合概率
        ensemble_prob = (prob_swin + prob_effnet + prob_convnext) / 3.0
        all_probs.append(ensemble_prob)
    
    return all_probs, None
```

## 6. 分级模型训练

### 6.1 DR分级模型

**任务**：将糖尿病视网膜病变分为5个等级

**标签**：
- 0级：无糖尿病视网膜病变
- 1级：轻度非增殖性病变
- 2级：中度非增殖性病变
- 3级：重度非增殖性病变
- 4级：增殖性病变

**模型**：使用`GradingFusionModel`，结合EfficientNetV2和Swin模型的特征

### 6.2 AMD分级模型

**任务**：将年龄相关性黄斑变性分为4个等级

**标签**：
- 0级：无年龄相关性黄斑变性
- 1级：早期/中期变性
- 2级：晚期干性变性
- 3级：晚期湿性变性

**模型**：使用`GradingFusionModel`，结合EfficientNetV2和Swin模型的特征

## 7. 模型部署

### 7.1 模型权重保存

训练完成后，将模型权重保存到`diagnosis/weights/`目录：

```
diagnosis/weights/
├── convnext/            # ConvNeXt模型权重
│   ├── best_model.pth   # 最佳模型权重
│   ├── best_thresholds.npy  # 最佳阈值
│   └── pos_weight.npy   # 正样本权重
├── swin/                # Swin模型权重
│   ├── best_model.pth
│   ├── best_thresholds.npy
│   └── pos_weight.npy
├── efficientnetv2/      # EfficientNetV2模型权重
│   ├── best_model.pth
│   ├── best_thresholds.npy
│   └── pos_weight.npy
├── dr_grading_fusion/   # DR分级融合模型权重
│   └── best_model.pth
└── amd_grading_fusion/  # AMD分级融合模型权重
    └── best_model.pth
```

### 7.2 模型加载

使用`model_loader.py`中的`load_model`函数加载模型：

```python
def load_model(model_name, num_classes):
    # 根据模型名称选择模型
    if model_name == 'convnext':
        model = ConvNeXtModel(num_classes).to(device)
    elif model_name == 'swin':
        model = SwinModel(num_classes).to(device)
    elif model_name == 'efficientnetv2':
        model = EfficientNetV2Model(num_classes).to(device)
    elif model_name == 'dr_grading' or model_name == 'amd_grading':
        model = GradingFusionModel(num_classes).to(device)
    
    # 加载权重
    weight_path = MODEL_WEIGHTS[model_name]
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint)
    model.eval()
    
    return model
```

## 8. 推理流程

### 8.1 单模型推理

1. **图像预处理**：使用`preprocess_image`函数处理输入图像
2. **模型加载**：使用`load_model`函数加载模型
3. **数据变换**：使用`get_transform`函数对图像进行变换
4. **模型推理**：使用`predict_image`函数进行推理
5. **结果处理**：处理模型输出，生成诊断结果

### 8.2 模型融合推理

1. **图像预处理**：使用`preprocess_image`函数处理输入图像
2. **模型加载**：加载多个模型
3. **数据变换**：使用`get_transform`函数对图像进行变换
4. **模型推理**：使用`ensemble_predict`函数进行融合推理
5. **结果处理**：处理融合结果，生成诊断结果

### 8.3 分级模型推理

1. **图像预处理**：使用`preprocess_image`函数处理输入图像
2. **模型加载**：使用`load_model`函数加载分级模型
3. **数据变换**：使用`get_transform`函数对图像进行变换
4. **模型推理**：使用`grading_predict`函数进行分级推理
5. **结果处理**：处理模型输出，生成分级结果

## 9. 性能评估

### 9.1 评估指标

**多标签分类评估指标**：
- **准确率**：正确预测的样本数占总样本数的比例
- **精确率**：预测为正的样本中实际为正的比例
- **召回率**：实际为正的样本中被预测为正的比例
- **F1分数**：精确率和召回率的调和平均值
- **AUC-ROC**：受试者工作特征曲线下面积

**分级分类评估指标**：
- **准确率**：正确预测的样本数占总样本数的比例
- **混淆矩阵**：分析模型在各个等级上的表现
- **Kappa系数**：衡量模型预测与实际标签的一致性

### 9.2 评估方法

1. **测试集评估**：在独立的测试集上评估模型性能
2. **交叉验证**：使用k折交叉验证评估模型稳定性
3. **模型比较**：比较不同模型和融合策略的性能

## 10. 常见问题和解决方案

### 10.1 数据问题

**问题**：数据集不平衡
**解决方案**：
- 使用加权损失函数
- 数据重采样
- 数据增强

**问题**：图像质量差
**解决方案**：
- 增加图像预处理步骤
- 过滤低质量图像
- 使用数据增强提高模型鲁棒性

### 10.2 训练问题

**问题**：过拟合
**解决方案**：
- 增加数据增强
- 使用正则化技术
- 早停策略

**问题**：训练速度慢
**解决方案**：
- 使用GPU加速
- 批量处理
- 模型量化

### 10.3 推理问题

**问题**：推理速度慢
**解决方案**：
- 使用模型量化
- 批量推理
- 模型压缩

**问题**：内存不足
**解决方案**：
- 减小批大小
- 使用混合精度推理
- 模型量化

## 11. 总结

本指南详细介绍了眼底图像分类模型的训练流程，包括数据准备、模型选择、训练配置和评估方法。通过使用EDFS数据集和多种深度学习模型，我们可以构建一个准确的眼底疾病诊断系统。

模型融合策略可以提高诊断的准确性，而分级模型可以提供更详细的疾病严重程度信息。通过合理的训练配置和评估方法，我们可以确保模型的性能和可靠性。

本指南为眼底图像分类模型的训练提供了全面的参考，希望能够帮助研究者和开发者构建更准确、更高效的眼底疾病诊断系统。