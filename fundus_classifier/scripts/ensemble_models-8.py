#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
集成三个最优模型：ConvNeXt, Swin, EfficientNetV2
使用概率平均，在验证集上搜索最佳阈值，输出详细指标CSV（同时包含9类和8类数据）。
新增：Kappa系数计算
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import (precision_recall_fscore_support,
                             roc_auc_score, accuracy_score,
                             cohen_kappa_score, average_precision_score,
                             f1_score, confusion_matrix)
import csv
from datetime import datetime

# 添加项目根目录
project_root = r"F:\PythonProject\Capstone_project\fundus_classifier"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets.dataset import MultiLabelDataset
from utils.train_utils import get_transform

# ---------- 导入各模型定义 ----------
from models.baseline.convnext import convnext_tiny
class ConvNeXtModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = convnext_tiny(pretrained=False, num_classes=0)
        self.fc = nn.Linear(768, num_classes)
    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat)

import timm
class SwinModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=0,
                                           img_size=448, patch_size=4, window_size=14)
        self.fc = nn.Linear(768, num_classes)
    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat)

class EfficientNetV2Model(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=0)
        self.fc = nn.Linear(1280, num_classes)
    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat)

# ---------- 工具函数 ----------
def get_probs_and_labels(model, loader):
    """获取预测概率和标签"""
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for batch in tqdm(loader, desc='收集预测'):
            images = batch['image'].to(device)
            labels = batch['labels'].cpu().numpy()
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels)
    return np.concatenate(all_probs), np.concatenate(all_labels)

def find_best_thresholds(probs, labels, step=0.01):
    """在验证集上搜索每个类别的最佳阈值（以宏平均F1为目标）"""
    n_classes = probs.shape[1]
    best_thresholds = []
    thresholds = np.arange(0.1, 0.9, step)
    for i in range(n_classes):
        best_f1_i = 0.0
        best_th_i = 0.5
        for th in thresholds:
            preds_i = (probs[:, i] > th).astype(int)
            f1_i = f1_score(labels[:, i], preds_i, zero_division=0)
            if f1_i > best_f1_i:
                best_f1_i = f1_i
                best_th_i = th
        best_thresholds.append(best_th_i)
    preds_opt = (probs > best_thresholds).astype(int)
    best_f1_macro = f1_score(labels, preds_opt, average='macro', zero_division=0)
    print(f"最佳阈值: {[f'{t:.2f}' for t in best_thresholds]}")
    print(f"对应验证集宏平均F1: {best_f1_macro:.4f}")
    return best_thresholds

def compute_metrics(y_true, y_pred, y_prob, class_names):
    """
    计算指定类别的各项指标，包括Kappa
    返回: 各类别指标、宏平均、加权平均、Exact Match、mAP、Kappa
    """
    n_classes = len(class_names)
    precision_list = []
    recall_list = []
    f1_list = []
    auc_list = []
    kappa_list = []  # 新增：每个类别的Kappa
    support = np.sum(y_true, axis=0).astype(int)

    for i in range(n_classes):
        # 基本指标
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true[:, i], y_pred[:, i], average='binary', zero_division=0)
        precision_list.append(prec)
        recall_list.append(rec)
        f1_list.append(f1)

        # AUC
        try:
            auc = roc_auc_score(y_true[:, i], y_prob[:, i])
        except ValueError:
            auc = 0.0
        auc_list.append(auc)

        # Kappa（Cohen's Kappa，对每个类别单独计算）
        try:
            kappa = cohen_kappa_score(y_true[:, i], y_pred[:, i])
        except ValueError:
            kappa = 0.0
        kappa_list.append(kappa)

    # 宏平均
    macro = {
        'precision': np.mean(precision_list),
        'recall': np.mean(recall_list),
        'f1': np.mean(f1_list),
        'auc': np.mean(auc_list),
        'kappa': np.mean(kappa_list),  # 宏平均Kappa
    }

    # 加权平均
    total_support = np.sum(support)
    if total_support > 0:
        weighted = {
            'precision': np.average(precision_list, weights=support),
            'recall': np.average(recall_list, weights=support),
            'f1': np.average(f1_list, weights=support),
            'auc': np.average(auc_list, weights=support),
            'kappa': np.average(kappa_list, weights=support),
        }
    else:
        weighted = {'precision': 0, 'recall': 0, 'f1': 0, 'auc': 0, 'kappa': 0}

    # Exact Match Accuracy
    exact_match = accuracy_score(y_true, y_pred)

    # mAP
    mAP = average_precision_score(y_true, y_prob, average='macro')

    # 全局Kappa（所有标签展平后计算）
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    global_kappa = cohen_kappa_score(y_true_flat, y_pred_flat)

    return {
        'precision': precision_list,
        'recall': recall_list,
        'f1': f1_list,
        'auc': auc_list,
        'kappa': kappa_list,
        'support': support,
        'macro': macro,
        'weighted': weighted,
        'exact_match': exact_match,
        'mAP': mAP,
        'global_kappa': global_kappa,
    }


# ---------- 主程序 ----------
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = 9
    batch_size = 8
    num_workers = 0
    img_size = 448
    transform = get_transform(img_size)

    test_csv = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/test.csv"
    val_csv  = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/val.csv"
    img_root = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    cache_dir_test = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\test"
    cache_dir_val  = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\val"

    weight_paths = {
        'convnext': r"F:\PythonProject\Capstone_project\fundus_classifier\weights\convnext\best_model.pth",
        'swin':     r"F:\PythonProject\Capstone_project\fundus_classifier\weights\swin\best_model.pth",
        'effnetv2': r"F:\PythonProject\Capstone_project\fundus_classifier\weights\efficientnetv2\best_model.pth",
    }

    label_columns = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
    class_names = label_columns.copy()

    def load_model(model_class, weight_path):
        model = model_class(num_classes).to(device)
        checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        return model

    print("加载 ConvNeXt...")
    model_convnext = load_model(ConvNeXtModel, weight_paths['convnext'])
    print("加载 Swin...")
    model_swin = load_model(SwinModel, weight_paths['swin'])
    print("加载 EfficientNetV2...")
    model_eff = load_model(EfficientNetV2Model, weight_paths['effnetv2'])

    test_dataset = MultiLabelDataset(
        csv_path=test_csv, img_root=img_root, transform=transform,
        label_columns=label_columns, mean_brightness=76.52,
        preprocess_type='7', cliplimit=2.0, gridsize=8,
        cache_dir=cache_dir_test, binary_labels=True
    )
    val_dataset = MultiLabelDataset(
        csv_path=val_csv, img_root=img_root, transform=transform,
        label_columns=label_columns, mean_brightness=76.52,
        preprocess_type='7', cliplimit=2.0, gridsize=8,
        cache_dir=cache_dir_val, binary_labels=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    # 验证集
    print("获取验证集预测...")
    prob_convnext_val, labels_val = get_probs_and_labels(model_convnext, val_loader)
    prob_swin_val, _ = get_probs_and_labels(model_swin, val_loader)
    prob_eff_val, _ = get_probs_and_labels(model_eff, val_loader)

    ensemble_prob_val = (prob_convnext_val + prob_swin_val + prob_eff_val) / 3.0
    best_thresholds = find_best_thresholds(ensemble_prob_val, labels_val)

    # 测试集
    print("\n获取测试集预测...")
    prob_convnext_test, labels_test = get_probs_and_labels(model_convnext, test_loader)
    prob_swin_test, _ = get_probs_and_labels(model_swin, test_loader)
    prob_eff_test, _ = get_probs_and_labels(model_eff, test_loader)

    ensemble_prob_test = (prob_convnext_test + prob_swin_test + prob_eff_test) / 3.0
    y_true = labels_test
    y_prob = ensemble_prob_test
    y_pred = (y_prob > best_thresholds).astype(int)

    # 9类
    print("\n【计算 9 类指标（含 normal）】")
    metrics_9 = compute_metrics(y_true, y_pred, y_prob, class_names)

    # 8类
    print("【计算 8 类指标（不含 normal）】")
    y_true_8 = y_true[:, 1:]
    y_pred_8 = y_pred[:, 1:]
    y_prob_8 = y_prob[:, 1:]
    class_names_8 = class_names[1:]

    metrics_8 = compute_metrics(y_true_8, y_pred_8, y_prob_8, class_names_8)

    # 保存CSV
    output_dir = r"F:\PythonProject\Capstone_project\fundus_classifier\weights\ensemble"
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "ensemble_results_dual_v2.csv")

    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # ===== 9类 =====
        writer.writerow(['=== 9类（含normal） ==='])
        writer.writerow(['Metric', 'Precision', 'Recall', 'F1', 'AUC', 'Kappa', 'Support'])
        for i, name in enumerate(class_names):
            writer.writerow([name,
                             f"{metrics_9['precision'][i]:.4f}",
                             f"{metrics_9['recall'][i]:.4f}",
                             f"{metrics_9['f1'][i]:.4f}",
                             f"{metrics_9['auc'][i]:.4f}",
                             f"{metrics_9['kappa'][i]:.4f}",
                             f"{metrics_9['support'][i]}"])
        writer.writerow(['macro avg',
                         f"{metrics_9['macro']['precision']:.4f}",
                         f"{metrics_9['macro']['recall']:.4f}",
                         f"{metrics_9['macro']['f1']:.4f}",
                         f"{metrics_9['macro']['auc']:.4f}",
                         f"{metrics_9['macro']['kappa']:.4f}",
                         '-'])
        writer.writerow(['weighted avg',
                         f"{metrics_9['weighted']['precision']:.4f}",
                         f"{metrics_9['weighted']['recall']:.4f}",
                         f"{metrics_9['weighted']['f1']:.4f}",
                         f"{metrics_9['weighted']['auc']:.4f}",
                         f"{metrics_9['weighted']['kappa']:.4f}",
                         '-'])
        writer.writerow(['Exact Match Accuracy', f"{metrics_9['exact_match']:.4f}", '', '', '', '', ''])
        writer.writerow(['mAP', f"{metrics_9['mAP']:.4f}", '', '', '', '', ''])
        writer.writerow(['Global Kappa', f"{metrics_9['global_kappa']:.4f}", '', '', '', '', ''])

        writer.writerow([])

        # ===== 8类 =====
        writer.writerow(['=== 8类（不含normal，用于与EDDFS对比） ==='])
        writer.writerow(['Metric', 'Precision', 'Recall', 'F1', 'AUC', 'Kappa', 'Support'])
        for i, name in enumerate(class_names_8):
            writer.writerow([name,
                             f"{metrics_8['precision'][i]:.4f}",
                             f"{metrics_8['recall'][i]:.4f}",
                             f"{metrics_8['f1'][i]:.4f}",
                             f"{metrics_8['auc'][i]:.4f}",
                             f"{metrics_8['kappa'][i]:.4f}",
                             f"{metrics_8['support'][i]}"])
        writer.writerow(['macro avg',
                         f"{metrics_8['macro']['precision']:.4f}",
                         f"{metrics_8['macro']['recall']:.4f}",
                         f"{metrics_8['macro']['f1']:.4f}",
                         f"{metrics_8['macro']['auc']:.4f}",
                         f"{metrics_8['macro']['kappa']:.4f}",
                         '-'])
        writer.writerow(['weighted avg',
                         f"{metrics_8['weighted']['precision']:.4f}",
                         f"{metrics_8['weighted']['recall']:.4f}",
                         f"{metrics_8['weighted']['f1']:.4f}",
                         f"{metrics_8['weighted']['auc']:.4f}",
                         f"{metrics_8['weighted']['kappa']:.4f}",
                         '-'])
        writer.writerow(['Exact Match Accuracy', f"{metrics_8['exact_match']:.4f}", '', '', '', '', ''])
        writer.writerow(['mAP', f"{metrics_8['mAP']:.4f}", '', '', '', '', ''])
        writer.writerow(['Global Kappa', f"{metrics_8['global_kappa']:.4f}", '', '', '', '', ''])

    print(f"\n集成结果已保存至: {output_csv}")
    print("\n===== 9类指标（含normal）=====")
    print(f"mAP: {metrics_9['mAP']:.4f}")
    print(f"Exact Match: {metrics_9['exact_match']:.4f}")
    print(f"Macro F1: {metrics_9['macro']['f1']:.4f}")
    print(f"Macro Kappa: {metrics_9['macro']['kappa']:.4f}")
    print(f"Global Kappa: {metrics_9['global_kappa']:.4f}")

    print("\n===== 8类指标（不含normal，用于与EDDFS对比）=====")
    print(f"mAP: {metrics_8['mAP']:.4f}")
    print(f"Exact Match: {metrics_8['exact_match']:.4f}")
    print(f"Macro F1: {metrics_8['macro']['f1']:.4f}")
    print(f"Macro Kappa: {metrics_8['macro']['kappa']:.4f}")
    print(f"Global Kappa: {metrics_8['global_kappa']:.4f}")
    print(f"Macro Precision: {metrics_8['macro']['precision']:.4f}")
    print(f"Macro Recall: {metrics_8['macro']['recall']:.4f}")
    print(f"Macro AUC: {metrics_8['macro']['auc']:.4f}")