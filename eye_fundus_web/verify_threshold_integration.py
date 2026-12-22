#!/usr/bin/env python
"""
详细验证阈值功能集成
"""
import os
import sys
import numpy as np
from pathlib import Path

# 设置Django环境
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'eye_fundus_web.settings')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import django
django.setup()

def test_threshold_loading():
    """测试阈值文件加载"""
    print("=" * 70)
    print("1. 测试阈值文件加载")
    print("=" * 70)

    from diagnosis.utils.model_loader import BASE_DIR

    model_dirs = ['convnext', 'swin', 'efficientnetv2']
    loaded_thresholds = {}

    # 将BASE_DIR转换为Path对象
    base_path = Path(BASE_DIR)

    for model_dir in model_dirs:
        print(f"\n{model_dir}:")
        threshold_file = base_path / model_dir / 'best_thresholds.npy'

        if threshold_file.exists():
            try:
                thresholds = np.load(threshold_file)
                loaded_thresholds[model_dir] = thresholds
                print(f"  ✅ 成功加载: {threshold_file}")
                print(f"     形状: {thresholds.shape}")
                print(f"     数据类型: {thresholds.dtype}")
                print(f"     值: {thresholds}")
            except Exception as e:
                print(f"  ❌ 加载失败: {e}")
        else:
            print(f"  ⚠️  文件不存在: {threshold_file}")

    return loaded_thresholds

def test_ensemble_predict_function():
    """测试ensemble_predict函数"""
    print("\n" + "=" * 70)
    print("2. 测试ensemble_predict函数")
    print("=" * 70)

    from diagnosis.utils.model_loader import ensemble_predict, get_transform
    from PIL import Image

    # 创建一个简单的测试图像
    print("\n创建测试图像...")
    test_img = Image.new('RGB', (448, 448), color='red')
    transform = get_transform(448)

    print("调用ensemble_predict...")
    result = ensemble_predict([test_img], transform)

    print(f"\n返回值数量: {len(result)}")
    print(f"返回值类型: {type(result)}")

    if len(result) == 3:
        probs, error, thresholds = result
        print(f"  ✅ 返回3个值")

        print(f"\n概率 (probs):")
        if probs is not None:
            print(f"     类型: {type(probs)}")
            print(f"     长度: {len(probs)}")
            if len(probs) > 0:
                print(f"     第一个概率: {probs[0]}")

        print(f"\n错误 (error): {error}")

        print(f"\n阈值 (thresholds):")
        if thresholds is not None:
            print(f"     类型: {type(thresholds)}")
            print(f"     形状: {thresholds.shape if hasattr(thresholds, 'shape') else 'N/A'}")
            print(f"     值: {thresholds}")
            print(f"     数据类型: {thresholds.dtype}")

            # 显示每个类别的阈值
            disease_labels = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
            print(f"\n     各类别阈值:")
            for i, (label, thresh) in enumerate(zip(disease_labels, thresholds)):
                print(f"       {i+1}. {label}: {thresh:.4f}")
        else:
            print(f"     ⚠️ 阈值为None")

        return thresholds is not None
    else:
        print(f"  ❌ 返回值数量不正确: 期望3个，实际{len(result)}个")
        return False

def test_threshold_application():
    """测试阈值应用逻辑"""
    print("\n" + "=" * 70)
    print("3. 测试阈值应用逻辑")
    print("=" * 70)

    # 模拟预测概率
    probs = np.array([0.3, 0.6, 0.4, 0.2, 0.1, 0.05, 0.15, 0.25, 0.35])
    thresholds = np.array([0.16, 0.88, 0.47, 0.59, 0.8, 0.72, 0.67, 0.89, 0.83])

    disease_labels = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
    disease_names = ["健康样本", "糖尿病视网膜病变(DR)", "年龄相关性黄斑变性(AMD)", "青光眼", "近视", "视网膜静脉阻塞(RVO)", "LASIK斑", "高血压视网膜病变", "其他疾病"]

    print(f"\n模拟预测概率: {[f'{p:.4f}' for p in probs]}")
    print(f"最佳阈值: {[f'{t:.4f}' for t in thresholds]}")

    # 构建疾病概率列表
    disease_probs = []
    for i, prob in enumerate(probs):
        disease_probs.append((disease_names[i], prob))

    disease_probs.sort(key=lambda x: x[1], reverse=True)

    # 应用阈值
    detected_diseases = []
    for i, (name, prob) in enumerate(disease_probs):
        if prob > thresholds[i]:
            detected_diseases.append((name, prob))
            print(f"\n  ✅ {name}: 概率={prob:.4f} > 阈值={thresholds[i]:.4f}")
        else:
            print(f"     {name}: 概率={prob:.4f} ≤ 阈值={thresholds[i]:.4f} (过滤)")

    print(f"\n检测到的疾病: {[d[0] for d in detected_diseases] if detected_diseases else '无'}")

    return len(detected_diseases) > 0

def test_integration():
    """测试完整集成"""
    print("\n" + "=" * 70)
    print("4. 测试完整集成")
    print("=" * 70)

    try:
        from diagnosis.utils.model_loader import ensemble_predict, get_transform, BASE_DIR

        # 检查阈值文件
        threshold_file = BASE_DIR / 'convnext' / 'best_thresholds.npy'
        if not threshold_file.exists():
            print(f"❌ 阈值文件不存在: {threshold_file}")
            return False

        # 加载阈值
        thresholds = np.load(threshold_file)
        print(f"✅ 阈值文件存在并可加载")
        print(f"   阈值: {thresholds}")

        # 创建测试图像
        from PIL import Image
        test_img = Image.new('RGB', (448, 448), color='blue')
        transform = get_transform(448)

        # 调用推理函数
        print(f"\n调用ensemble_predict...")
        probs, error, returned_thresholds = ensemble_predict([test_img], transform)

        if error:
            print(f"❌ 推理失败: {error}")
            return False

        print(f"✅ 推理成功")
        print(f"   概率范围: [{min(probs[0]):.4f}, {max(probs[0]):.4f}]")
        print(f"   返回阈值: {returned_thresholds is not None}")

        if returned_thresholds is not None:
            print(f"✅ 阈值正确返回")
            return True
        else:
            print(f"⚠️  阈值未返回")
            return False

    except Exception as e:
        print(f"❌ 集成测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("眼底影像诊断系统 - 阈值功能集成验证")
    print("=" * 70)

    results = {}

    # 测试1: 阈值文件加载
    results['threshold_loading'] = test_threshold_loading()

    # 测试2: ensemble_predict函数
    results['ensemble_predict'] = test_ensemble_predict_function()

    # 测试3: 阈值应用逻辑
    results['threshold_application'] = test_threshold_application()

    # 测试4: 完整集成
    results['integration'] = test_integration()

    # 总结
    print("\n" + "=" * 70)
    print("验证总结")
    print("=" * 70)

    all_passed = all(results.values())
    for test_name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"  {test_name}: {status}")

    print("\n" + "=" * 70)
    if all_passed:
        print("🎉 所有测试通过！阈值功能已正确集成！")
    else:
        print("⚠️  部分测试失败，请检查上述错误信息")
    print("=" * 70)

if __name__ == '__main__':
    main()
