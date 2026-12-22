#!/usr/bin/env python
"""
PyTorch 模型加载测试脚本
验证权重文件是否可以安全加载
"""
import os
import sys
import torch
import numpy as np

# 设置Django环境
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'eye_fundus_web.settings')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import django
django.setup()

from diagnosis.utils.model_loader import MODEL_WEIGHTS, load_model

def test_weight_files():
    """测试权重文件加载"""
    print("\n" + "=" * 60)
    print("PyTorch 权重文件安全测试")
    print("=" * 60)

    results = []

    for model_name, weight_path in MODEL_WEIGHTS.items():
        print(f"\n测试模型: {model_name}")
        print(f"路径: {weight_path}")

        if not os.path.exists(weight_path):
            print(f"  ❌ 权重文件不存在")
            results.append((model_name, False, "文件不存在"))
            continue

        try:
            # 测试1: weights_only=True
            try:
                checkpoint = torch.load(weight_path, map_location='cpu', weights_only=True)
                print(f"  ✅ weights_only=True 成功")
                weights_only_ok = True
            except Exception as e:
                print(f"  ⚠️ weights_only=True 失败: {type(e).__name__}")
                weights_only_ok = False

            # 测试2: weights_only=False
            try:
                checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)

                # 检查是否包含numpy对象
                has_numpy = False
                if isinstance(checkpoint, dict):
                    for key, value in checkpoint.items():
                        if isinstance(value, np.ndarray):
                            has_numpy = True
                            print(f"  ⚠️ 发现numpy数组: {key}")
                            break

                if has_numpy:
                    print(f"  ⚠️ 包含numpy对象，需要转换")
                    results.append((model_name, False, "包含numpy对象"))
                else:
                    print(f"  ✅ 不包含numpy对象")
                    results.append((model_name, True, "安全"))
            except Exception as e:
                print(f"  ❌ weights_only=False 失败: {e}")
                results.append((model_name, False, str(e)))

        except Exception as e:
            print(f"  ❌ 测试失败: {e}")
            results.append((model_name, False, str(e)))

    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)

    safe_count = sum(1 for _, safe, _ in results if safe)
    unsafe_count = len(results) - safe_count

    print(f"\n总模型数: {len(results)}")
    print(f"✅ 安全: {safe_count}")
    print(f"⚠️  不安全: {unsafe_count}")

    if unsafe_count > 0:
        print("\n⚠️  不安全的模型:")
        for model_name, safe, reason in results:
            if not safe:
                print(f"  - {model_name}: {reason}")

        print("\n" + "=" * 60)
        print("建议操作")
        print("=" * 60)
        print("\n运行以下命令转换权重文件:")
        print("  python convert_weights_to_safe_format.py")
        print("\n或查看文档:")
        print("  PYTORCH_WEIGHTS_WARNING_SOLUTION.md")
    else:
        print("\n✅ 所有权重文件都可以安全加载!")

    print()
    return unsafe_count == 0

def test_model_loading():
    """测试模型实际加载"""
    print("\n" + "=" * 60)
    print("模型加载测试")
    print("=" * 60)

    from diagnosis.utils.model_loader import load_model, _MODEL_CACHE

    # 清除缓存
    _MODEL_CACHE.clear()

    models_to_test = [
        ('swin', 9),
        ('efficientnetv2', 9),
    ]

    for model_name, num_classes in models_to_test:
        print(f"\n加载模型: {model_name}")
        try:
            model = load_model(model_name, num_classes)
            print(f"  ✅ 模型加载成功")
            print(f"  模型类型: {type(model).__name__}")
        except Exception as e:
            print(f"  ❌ 模型加载失败: {e}")

    print(f"\n缓存中的模型: {list(_MODEL_CACHE.keys())}")

if __name__ == '__main__':
    try:
        all_safe = test_weight_files()
        if not all_safe:
            print("\n是否继续测试模型加载? (y/n)")
            response = input("> ").strip().lower()
            if response == 'y' or response == 'Y':
                test_model_loading()
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
