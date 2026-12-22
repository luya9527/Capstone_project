#!/usr/bin/env python
"""
测试阈值文件加载和使用
"""
import os
import sys
import numpy as np
from pathlib import Path

# 添加项目路径
BASE_DIR = Path(__file__).parent / 'diagnosis' / 'weights'

def check_threshold_files():
    """检查阈值文件"""
    print("=" * 60)
    print("阈值文件检查")
    print("=" * 60)

    model_dirs = ['convnext', 'swin', 'efficientnetv2']

    for model_dir in model_dirs:
        print(f"\n{model_dir}:")
        print("-" * 60)

        model_path = BASE_DIR / model_dir

        # 检查阈值文件
        threshold_file = model_path / 'best_thresholds.npy'
        if threshold_file.exists():
            try:
                thresholds = np.load(threshold_file)
                print(f"  ✅ best_thresholds.npy")
                print(f"     类型: {type(thresholds)}")
                print(f"     形状: {thresholds.shape if hasattr(thresholds, 'shape') else 'N/A'}")
                print(f"     数据类型: {thresholds.dtype}")
                print(f"     值: {thresholds}")
                print(f"     疾病标签: {['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']}")
                print(f"     阈值: {[f'{t:.4f}' for t in thresholds]}")
            except Exception as e:
                print(f"  ❌ best_thresholds.npy 加载失败: {e}")
        else:
            print(f"  ⚠️  best_thresholds.npy 不存在")

        # 检查pos_weight文件
        pos_weight_file = model_path / 'pos_weight.npy'
        if pos_weight_file.exists():
            try:
                pos_weight = np.load(pos_weight_file)
                print(f"\n  ✅ pos_weight.npy")
                print(f"     类型: {type(pos_weight)}")
                print(f"     形状: {pos_weight.shape if hasattr(pos_weight, 'shape') else 'N/A'}")
                print(f"     数据类型: {pos_weight.dtype}")
                print(f"     值: {[f'{w:.4f}' for w in pos_weight]}")
                print(f"     说明: 正样本权重，用于处理类别不平衡")
            except Exception as e:
                print(f"  ❌ pos_weight.npy 加载失败: {e}")
        else:
            print(f"\n  ⚠️  pos_weight.npy 不存在")

def test_threshold_application():
    """测试阈值应用"""
    print("\n" + "=" * 60)
    print("阈值应用测试")
    print("=" * 60)

    # 模拟预测概率
    probs = np.array([0.3, 0.6, 0.4, 0.2, 0.1, 0.05, 0.15, 0.25, 0.35])
    labels = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']

    print(f"\n原始概率: {[f'{p:.4f}' for p in probs]}")
    print(f"疾病标签: {labels}")

    # 使用默认阈值 0.5
    default_labels = [labels[i] for i, p in enumerate(probs) if p > 0.5]
    print(f"\n使用默认阈值 0.5:")
    print(f"  预测标签: {default_labels if default_labels else '无'}")

    # 尝试加载最佳阈值
    threshold_file = BASE_DIR / 'convnext' / 'best_thresholds.npy'
    if threshold_file.exists():
        thresholds = np.load(threshold_file)
        print(f"\n使用最佳阈值: {[f'{t:.4f}' for t in thresholds]}")

        # 应用阈值
        optimized_labels = [labels[i] for i, p in enumerate(probs) if p > thresholds[i]]
        print(f"  预测标签: {optimized_labels if optimized_labels else '无'}")

        # 显示哪些标签被阈值影响
        print(f"\n  阈值影响分析:")
        for i, (label, prob, thresh) in enumerate(zip(labels, probs, thresholds)):
            if prob > 0.5 and prob <= thresh:
                print(f"    {label}: 概率={prob:.4f} > 0.5 但 ≤ 阈值={thresh:.4f} (会被过滤)")
            elif prob <= 0.5 and prob > thresh:
                print(f"    {label}: 概率={prob:.4f} ≤ 0.5 但 > 阈值={thresh:.4f} (会被保留)")

def verify_model_files():
    """验证模型文件"""
    print("\n" + "=" * 60)
    print("模型文件验证")
    print("=" * 60)

    models = {
        'convnext': BASE_DIR / 'convnext' / 'best_model.pth',
        'swin': BASE_DIR / 'swin' / 'best_model.pth',
        'efficientnetv2': BASE_DIR / 'efficientnetv2' / 'best_model.pth',
        'dr_grading_fusion': BASE_DIR / 'dr_grading_fusion' / 'best_model.pth',
        'amd_grading_fusion': BASE_DIR / 'amd_grading_fusion' / 'best_model.pth',
    }

    for model_name, model_path in models.items():
        if model_path.exists():
            size_mb = model_path.stat().st_size / (1024 * 1024)
            print(f"  ✅ {model_name}: {size_mb:.2f} MB")
        else:
            print(f"  ❌ {model_name}: 文件不存在")

def main():
    print("眼底影像诊断系统 - 阈值和模型验证")
    print()

    check_threshold_files()
    test_threshold_application()
    verify_model_files()

    print("\n" + "=" * 60)
    print("验证完成!")
    print("=" * 60)

if __name__ == '__main__':
    main()
