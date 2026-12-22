#!/usr/bin/env python
"""验证阈值修复逻辑"""
import numpy as np

def test_threshold_matching():
    """测试阈值与疾病类别的正确匹配"""
    
    # 原始阈值（固定顺序）
    thresholds = np.array([0.16, 0.88, 0.47, 0.59, 0.8, 0.72, 0.67, 0.89, 0.83])
    
    # 疾病标签和名称（与阈值一一对应）
    disease_labels = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
    disease_names = [
        "健康样本",
        "糖尿病视网膜病变(DR)",
        "年龄相关性黄斑变性(AMD)",
        "青光眼",
        "近视",
        "视网膜静脉阻塞(RVO)",
        "LASIK斑",
        "高血压视网膜病变",
        "其他疾病"
    ]
    
    # 创建标签到阈值的映射（修复后的正确方式）
    label_to_threshold = dict(zip(disease_labels, thresholds))
    label_to_name = dict(zip(disease_labels, disease_names))
    
    # 模拟预测概率（假设DR概率最高）
    pred_prob = np.array([0.3, 0.9, 0.4, 0.2, 0.1, 0.05, 0.15, 0.25, 0.35])
    
    # 构建疾病概率列表，保留标签信息
    disease_probs = []
    for i, prob in enumerate(pred_prob):
        if i < len(disease_labels):
            label = disease_labels[i]
            name = label_to_name.get(label, label)
            disease_probs.append((label, name, prob))
    
    # 按概率排序
    disease_probs.sort(key=lambda x: x[2], reverse=True)
    
    print("=== 修复后的阈值匹配测试 ===")
    print(f"\n原始阈值数组: {[f'{t:.4f}' for t in thresholds]}")
    print(f"阈值对应疾病: {disease_labels}")
    print("\n" + "="*60)
    
    # 应用阈值（修复后的逻辑）
    detected_diseases = []
    print("\n排序后的疾病概率及阈值匹配:")
    print("-" * 70)
    print(f"{'排序':<6} {'疾病名称':<25} {'概率':<10} {'对应阈值':<10} {'结果'}")
    print("-" * 70)
    
    for idx, (label, name, prob) in enumerate(disease_probs):
        threshold = label_to_threshold.get(label, 0.5)
        is_detected = prob > threshold
        status = "✅ 检测到" if is_detected else "❌ 过滤"
        print(f"{idx+1:<6} {name:<25} {prob:.4f}       {threshold:.4f}       {status}")
        
        if is_detected:
            detected_diseases.append((name, prob))
    
    print("\n" + "="*60)
    print(f"\n检测到的疾病: {[d[0] for d in detected_diseases]}")
    
    # 验证DR的阈值是否正确应用
    dr_prob = pred_prob[disease_labels.index('DR')]
    dr_threshold = thresholds[disease_labels.index('DR')]
    print(f"\n验证DR阈值匹配:")
    print(f"  DR概率: {dr_prob:.4f}")
    print(f"  DR阈值: {dr_threshold:.4f}")
    print(f"  是否检测到: {'是' if dr_prob > dr_threshold else '否'}")
    
    # 验证normal的阈值是否正确应用
    normal_prob = pred_prob[disease_labels.index('normal')]
    normal_threshold = thresholds[disease_labels.index('normal')]
    print(f"\n验证normal阈值匹配:")
    print(f"  normal概率: {normal_prob:.4f}")
    print(f"  normal阈值: {normal_threshold:.4f}")
    print(f"  是否检测到: {'是' if normal_prob > normal_threshold else '否'}")
    
    return True

if __name__ == "__main__":
    test_threshold_matching()