# PyTorch 模型加载安全警告解决方案

## 问题说明

### 警告信息

```
WARNING 2026-05-20 weights_only=True 加载失败: Weights only load failed.
WeightsUnpickler error: Unsupported global: GLOBAL numpy._core.multiarray.scalar
was not an allowed global by default.
请考虑将权重文件转换为安全格式。
```

### 问题原因

1. **权重文件包含numpy对象**：模型权重文件中包含了numpy数组（如`best_thresholds.npy`、`pos_weight.npy`）
2. **PyTorch 2.x安全策略**：PyTorch 2.0+默认禁止加载包含numpy对象的权重文件（`weights_only=True`）
3. **当前回退机制**：代码已回退到`weights_only=False`，这会带来潜在的安全风险

## 解决方案

### 方案1：自动处理（推荐）

我已经优化了`model_loader.py`，添加了自动numpy转换功能：

```python
def convert_numpy_to_tensor(data):
    """递归地将numpy数组转换为torch tensor"""
    if isinstance(data, np.ndarray):
        if data.dtype == np.float64:
            data = data.astype(np.float32)
        return torch.from_numpy(data)
    elif isinstance(data, dict):
        return {k: convert_numpy_to_tensor(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(convert_numpy_to_tensor(x) for x in data)
    return data
```

**优势**：
- ✅ 自动处理，无需手动转换
- ✅ 保留原始权重文件
- ✅ 运行时动态转换
- ⚠️ 仍然使用`weights_only=False`加载（安全警告仍会出现）

### 方案2：永久转换权重文件（彻底解决）

使用提供的转换脚本将权重文件永久转换为安全格式：

```bash
cd eye_fundus_web
python convert_weights_to_safe_format.py
```

**优势**：
- ✅ 彻底消除安全警告
- ✅ 支持`weights_only=True`安全加载
- ✅ 性能略有提升（无需动态转换）

**劣势**：
- 需要手动操作
- 需要备份原始文件

## 使用说明

### 运行转换脚本

```bash
cd eye_fundus_web
python convert_weights_to_safe_format.py
```

脚本将：
1. 自动备份原始权重文件到`diagnosis/weights_backup/`
2. 检测并转换包含numpy对象的权重
3. 替换原权重文件为安全版本

### 恢复备份

如果转换后出现问题，可以恢复备份：

```bash
python convert_weights_to_safe_format.py
# 选择选项3：从备份恢复
```

### 验证转换结果

转换后，重新启动Django服务器，观察日志：

**转换前**：
```
WARNING weights_only=True 加载失败，回退到 weights_only=False
```

**转换后**：
```
使用 weights_only=True 安全加载权重
```

## 安全说明

### 为什么使用weights_only=True？

1. **防止恶意代码**：阻止权重文件中可能包含的恶意Python对象
2. **数据完整性**：只加载模型权重，不加载任意对象
3. **最佳实践**：PyTorch官方推荐的安全加载方式

### 为什么需要回退到weights_only=False？

1. **兼容性**：你的权重文件包含numpy对象，这是训练时的中间结果
2. **实际风险**：你的权重文件来自可信来源（你自己训练的模型）
3. **建议**：转换权重文件后使用`weights_only=True`

## 权限文件结构

```
diagnosis/weights/
├── convnext/
│   ├── best_model.pth        # 分类模型权重
│   ├── best_thresholds.npy   # 阈值（numpy格式）
│   └── pos_weight.npy        # 正样本权重（numpy格式）
├── swin/
│   ├── best_model.pth
│   ├── best_thresholds.npy
│   └── pos_weight.npy
├── efficientnetv2/
│   ├── best_model.pth
│   ├── best_thresholds.npy
│   └── pos_weight.npy
├── dr_grading_fusion/
│   └── best_model.pth
└── amd_grading_fusion/
    └── best_model.pth
```

## 转换脚本功能

脚本`convert_weights_to_safe_format.py`提供以下功能：

| 功能 | 说明 |
|------|------|
| 备份原始文件 | 自动备份到`weights_backup/`目录 |
| 检测numpy对象 | 扫描权重文件中的numpy数组 |
| 格式转换 | 将numpy数组转换为torch tensor |
| 安全保存 | 使用torch.save保存为.pt格式 |
| 恢复备份 | 支持从备份恢复原始文件 |

## 技术细节

### 为什么会出现这个警告？

PyTorch 2.0+引入了`weights_only=True`作为默认安全策略：

```python
# PyTorch 2.0+ 的安全策略
torch.load(weight_path, weights_only=True)  # 默认禁止numpy等对象

# 传统加载方式
torch.load(weight_path, weights_only=False)  # 允许任意对象
```

### 权重文件中的numpy对象

你的模型权重文件中包含：

1. **best_thresholds.npy**：最佳阈值（用于后处理）
2. **pos_weight.npy**：正样本权重（用于损失函数）

这些是训练过程中的辅助数据，在推理时可能不需要，但保存在了模型权重文件中。

## 建议

### 短期方案（立即生效）

无需任何操作，当前代码已自动处理：
- ✅ 模型可以正常加载和推理
- ⚠️ 警告信息仍会出现
- ⚠️ 潜在安全风险（但你的文件来自可信来源）

### 长期方案（推荐）

运行转换脚本，一劳永逸：

```bash
python convert_weights_to_safe_format.py
```

**优势**：
- ✅ 消除所有安全警告
- ✅ 支持安全的`weights_only=True`加载
- ✅ 保持备份，安全可恢复
- ✅ 性能略有提升

## 总结

| 方案 | 操作 | 效果 | 风险 |
|------|------|------|------|
| 当前状态 | 无需操作 | 模型正常运行 | ⚠️ 警告，安全风险 |
| 转换脚本 | `python convert_weights_to_safe_format.py` | 完全消除警告和风险 | ✅ 安全可恢复 |

**推荐操作**：运行转换脚本，彻底解决安全问题。
