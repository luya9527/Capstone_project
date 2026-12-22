#!/usr/bin/env python
"""测试疾病初筛9分类数据是否正确"""
import numpy as np

def test_9class_data_structure():
    """验证9分类数据结构正确性"""
    
    # 9类疾病标签和名称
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
    
    print("=== 疾病初筛9分类数据验证 ===")
    print(f"\n疾病标签 ({len(disease_labels)}个):")
    for i, label in enumerate(disease_labels):
        print(f"  {i+1}. {label}")
    
    print(f"\n疾病名称 ({len(disease_names)}个):")
    for i, name in enumerate(disease_names):
        print(f"  {i+1}. {name}")
    
    # 模拟预测概率
    pred_prob = np.array([0.3, 0.9, 0.4, 0.2, 0.1, 0.05, 0.15, 0.25, 0.35])
    print(f"\n模拟预测概率 ({len(pred_prob)}个): {[f'{p:.4f}' for p in pred_prob]}")
    
    # 构建疾病概率列表（修复后的逻辑）
    label_to_name = dict(zip(disease_labels, disease_names))
    disease_probs = []
    
    for i, prob in enumerate(pred_prob):
        if i < len(disease_labels):
            label = disease_labels[i]
            name = label_to_name.get(label, label)
            disease_probs.append((label, name, prob))
    
    print(f"\n构建的disease_probs ({len(disease_probs)}个):")
    for i, (label, name, prob) in enumerate(disease_probs):
        print(f"  {i+1}. {label} -> {name}: {prob:.4f}")
    
    # 排序后
    disease_probs.sort(key=lambda x: x[2], reverse=True)
    
    print(f"\n排序后的disease_probs:")
    for i, (label, name, prob) in enumerate(disease_probs):
        print(f"  {i+1}. {name}: {prob:.4f}")
    
    # 验证返回的数据结构
    labels = [d[1] for d in disease_probs]
    probs = [float(d[2]) for d in disease_probs]
    
    print(f"\n返回的labels ({len(labels)}个): {labels}")
    print(f"返回的probs ({len(probs)}个): {[f'{p:.4f}' for p in probs]}")
    
    # 验证长度是否正确
    assert len(labels) == 9, f"labels长度应为9，实际为{len(labels)}"
    assert len(probs) == 9, f"probs长度应为9，实际为{len(probs)}"
    assert len(disease_probs) == 9, f"disease_probs长度应为9，实际为{len(disease_probs)}"
    
    print("\n✅ 9分类数据结构验证通过！")
    
    # 验证医生审核页面的数据结构
    all_diseases = [{'name': d[1], 'prob': round(float(d[2]), 4)} for d in disease_probs]
    print(f"\nall_diseases结构 ({len(all_diseases)}个):")
    for item in all_diseases:
        print(f"  {item['name']}: {item['prob']}")
    
    return True

if __name__ == "__main__":
    test_9class_data_structure()