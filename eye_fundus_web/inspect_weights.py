#!/usr/bin/env python
"""
深入检查权重文件格式和警告原因
"""
import os
import sys
import torch
from pathlib import Path

# 添加项目路径
BASE_DIR = Path(__file__).parent / 'diagnosis' / 'weights'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def inspect_weight_file(weight_path):
    """深入检查权重文件"""
    print(f"\n检查文件: {weight_path.name}")
    print("-" * 60)

    if not os.path.exists(weight_path):
        print("  ❌ 文件不存在")
        return

    # 文件大小
    size_mb = os.path.getsize(weight_path) / (1024 * 1024)
    print(f"  文件大小: {size_mb:.2f} MB")

    # 加载文件（使用pickle）
    try:
        checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)
        print(f"  ✅ 文件可加载")

        if isinstance(checkpoint, dict):
            print(f"  类型: dict")
            print(f"  键数量: {len(checkpoint)}")

            # 显示前5个键
            keys = list(checkpoint.keys())[:5]
            print(f"  前5个键:")
            for key in keys:
                value = checkpoint[key]
                if isinstance(value, torch.Tensor):
                    print(f"    {key}: tensor {list(value.shape)} {value.dtype}")
                else:
                    print(f"    {key}: {type(value).__name__} = {value}")
        else:
            print(f"  类型: {type(checkpoint).__name__}")

    except Exception as e:
        print(f"  ❌ 加载失败: {e}")
        import traceback
        traceback.print_exc()

    # 尝试weights_only=True
    print("\n  尝试weights_only=True:")
    try:
        checkpoint = torch.load(weight_path, map_location='cpu', weights_only=True)
        print(f"  ✅ 成功")
    except Exception as e:
        print(f"  ❌ 失败: {type(e).__name__}")
        error_msg = str(e)
        if "numpy" in error_msg.lower():
            print(f"     原因: 包含numpy对象")
        elif "GLOBAL" in error_msg:
            print(f"     原因: 包含不支持的全局对象")
            # 提取 GLOBAL 后面的内容
            if "GLOBAL" in error_msg:
                global_part = error_msg.split("GLOBAL")[1].split("was")[0].strip()
                print(f"           {global_part}")
        else:
            # 显示错误信息的前100个字符
            print(f"     原因: {error_msg[:100]}...")

def check_thresholds_file(model_dir, filename):
    """检查阈值文件"""
    threshold_path = Path(model_dir) / filename
    if threshold_path.exists():
        print(f"\n阈值文件: {filename}")
        print("-" * 60)

        # 尝试加载为numpy
        try:
            import numpy as np
            data = np.load(threshold_path)
            print(f"  格式: numpy.ndarray")
            print(f"  数据类型: {data.dtype}")
            print(f"  形状: {data.shape if hasattr(data, 'shape') else 'N/A'}")

            # 尝试加载为torch
            try:
                tensor = torch.load(threshold_path, weights_only=True)
                print(f"  torch加载(weights_only=True): ✅ 成功")
            except:
                print(f"  torch加载(weights_only=True): ❌ 失败")

        except Exception as e:
            print(f"  ❌ 加载失败: {e}")

def main():
    print("=" * 60)
    print("权重文件详细检查")
    print("=" * 60)

    # 检查所有模型权重
    model_dirs = [
        'convnext',
        'swin',
        'efficientnetv2',
        'dr_grading_fusion',
        'amd_grading_fusion',
    ]

    weights_base = Path(__file__).parent / 'diagnosis' / 'weights'

    for model_dir in model_dirs:
        model_path = weights_base / model_dir
        if not model_path.exists():
            continue

        # 检查主权重文件
        pth_files = list(model_path.glob('*.pth')) + list(model_path.glob('*.pt'))
        for pth_file in pth_files:
            inspect_weight_file(pth_file)

        # 检查阈值文件
        check_thresholds_file(model_path, 'best_thresholds.npy')
        check_thresholds_file(model_path, 'pos_weight.npy')

        print("\n" + "=" * 60)

if __name__ == '__main__':
    main()
