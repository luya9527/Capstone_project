#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
集成三个最优模型：ConvNeXt, Swin, EfficientNetV2
使用概率平均，在验证集上搜索最佳阈值，输出详细指标CSV（包含 normal 类）。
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
                             f1_score)
import csv
from datetime import datetime

# 添加项目根目录
project_root = r"F:\PythonProject\Capstone_project\fundus_classifier"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from datasets.dataset import MultiLabelDataset
from utils.train_utils import get_transform

# ---------- 导入各模型定义 ----------
# ConvNeXt（本地模型）
from models.baseline.convnext import convnext_tiny
class ConvNeXtModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = convnext_tiny(pretrained=False, num_classes=0)
        self.fc = nn.Linear(768, num_classes)
    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat)

# Swin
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

# EfficientNetV2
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
    # 计算使用最佳阈值时的整体宏平均F1
    preds_opt = (probs > best_thresholds).astype(int)
    best_f1_macro = f1_score(labels, preds_opt, average='macro', zero_division=0)
    print(f"最佳阈值: {[f'{t:.2f}' for t in best_thresholds]}")
    print(f"对应验证集宏平均F1: {best_f1_macro:.4f}")
    return best_thresholds

# ---------- 主程序 ----------
if __name__ == '__main__':
    # 配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = 9
    batch_size = 8
    num_workers = 0  # Windows 下建议设为 0，避免多进程问题
    img_size = 448
    transform = get_transform(img_size)

    # 数据集路径（请根据实际情况修改）
    test_csv = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/test.csv"
    val_csv  = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/val.csv"
    img_root = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    cache_dir_test = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\test"
    cache_dir_val  = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\val"

    # 模型权重路径（请根据实际位置修改）
    weight_paths = {
        'convnext': r"F:\PythonProject\Capstone_project\fundus_classifier\weights\convnext\best_model.pth",
        'swin':     r"F:\PythonProject\Capstone_project\fundus_classifier\weights\swin\best_model.pth",
        'effnetv2': r"F:\PythonProject\Capstone_project\fundus_classifier\weights\efficientnetv2\best_model.pth",
    }

    # 标签列顺序
    label_columns = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
    class_names = label_columns.copy()

    # 加载模型
    def load_model(model_class, weight_path):
        model = model_class(num_classes).to(device)
        checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
        # 假设 checkpoint 中包含 'model_state_dict'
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

    # 数据加载器
    test_dataset = MultiLabelDataset(
        csv_path=test_csv,
        img_root=img_root,
        transform=transform,
        label_columns=label_columns,
        mean_brightness=76.52,
        preprocess_type='7',
        cliplimit=2.0,
        gridsize=8,
        cache_dir=cache_dir_test,
        binary_labels=True
    )
    val_dataset = MultiLabelDataset(
        csv_path=val_csv,
        img_root=img_root,
        transform=transform,
        label_columns=label_columns,
        mean_brightness=76.52,
        preprocess_type='7',
        cliplimit=2.0,
        gridsize=8,
        cache_dir=cache_dir_val,
        binary_labels=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    # 获取验证集概率
    print("获取验证集预测...")
    prob_convnext_val, labels_val = get_probs_and_labels(model_convnext, val_loader)
    prob_swin_val, _ = get_probs_and_labels(model_swin, val_loader)
    prob_eff_val, _  = get_probs_and_labels(model_eff, val_loader)

    # 集成概率（等权重平均）
    ensemble_prob_val = (prob_convnext_val + prob_swin_val + prob_eff_val) / 3.0

    # 搜索最佳阈值
    best_thresholds = find_best_thresholds(ensemble_prob_val, labels_val)

    # 获取测试集概率
    print("\n获取测试集预测...")
    prob_convnext_test, labels_test = get_probs_and_labels(model_convnext, test_loader)
    prob_swin_test, _ = get_probs_and_labels(model_swin, test_loader)
    prob_eff_test, _  = get_probs_and_labels(model_eff, test_loader)

    ensemble_prob_test = (prob_convnext_test + prob_swin_test + prob_eff_test) / 3.0
    y_true = labels_test
    y_prob = ensemble_prob_test
    y_pred = (y_prob > best_thresholds).astype(int)

    # 计算每个类别的指标
    n_classes = len(class_names)
    precision_list = []
    recall_list = []
    f1_list = []
    auc_list = []
    kappa_list = []
    mse_list = []
    support = np.sum(y_true, axis=0).astype(int)

    for i in range(n_classes):
        # 二分类指标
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

        # Kappa
        try:
            kappa = cohen_kappa_score(y_true[:, i], y_pred[:, i], weights='linear')
        except:
            kappa = 0.0
        kappa_list.append(kappa)

        # MSE
        mse = np.mean((y_prob[:, i] - y_true[:, i]) ** 2)
        mse_list.append(mse)

    # 宏平均
    macro = {
        'precision': np.mean(precision_list),
        'recall': np.mean(recall_list),
        'f1': np.mean(f1_list),
        'auc': np.mean(auc_list),
        'kappa': np.mean(kappa_list),
        'mse': np.mean(mse_list),
    }

    # 加权平均
    weighted = {
        'precision': np.average(precision_list, weights=support),
        'recall': np.average(recall_list, weights=support),
        'f1': np.average(f1_list, weights=support),
        'auc': np.average(auc_list, weights=support),
        'kappa': np.average(kappa_list, weights=support),
        'mse': np.average(mse_list, weights=support),
    }

    # 微平均（全局二分类）
    y_true_flat = y_true.ravel()
    y_pred_flat = y_pred.ravel()
    micro_prec, micro_rec, micro_f1, _ = precision_recall_fscore_support(
        y_true_flat, y_pred_flat, average='binary', zero_division=0)
    micro = {
        'precision': micro_prec,
        'recall': micro_rec,
        'f1': micro_f1,
        'auc': None,
        'kappa': None,
        'mse': np.mean((y_prob.ravel() - y_true_flat) ** 2),
    }

    # 样本平均
    from sklearn.metrics import precision_score, recall_score, f1_score
    samples_prec = precision_score(y_true, y_pred, average='samples', zero_division=0)
    samples_rec = recall_score(y_true, y_pred, average='samples', zero_division=0)
    samples_f1 = f1_score(y_true, y_pred, average='samples', zero_division=0)
    samples = {
        'precision': samples_prec,
        'recall': samples_rec,
        'f1': samples_f1,
        'auc': None,
        'kappa': None,
        'mse': None,
    }

    # 精确匹配准确率
    exact_match = accuracy_score(y_true, y_pred)

    # mAP
    mAP = average_precision_score(y_true, y_prob, average='macro')
    print(f"\n集成模型测试集 mAP: {mAP:.4f}")

    # 保存结果到 CSV
    output_dir = r"F:\PythonProject\Capstone_project\fundus_classifier\weights\ensemble"
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "ensemble_results.csv")

    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 表头
        header = ['Metric', 'Precision', 'Recall', 'F1', 'AUC', 'MSE', 'Kappa', 'Support']
        writer.writerow(header)

        # 每个类别
        for i, name in enumerate(class_names):
            row = [name,
                   f"{precision_list[i]:.4f}",
                   f"{recall_list[i]:.4f}",
                   f"{f1_list[i]:.4f}",
                   f"{auc_list[i]:.4f}",
                   f"{mse_list[i]:.4f}",
                   f"{kappa_list[i]:.4f}",
                   f"{support[i]}"]
            writer.writerow(row)

        writer.writerow([])  # 空行

        # 宏平均
        writer.writerow(['macro avg',
                         f"{macro['precision']:.4f}",
                         f"{macro['recall']:.4f}",
                         f"{macro['f1']:.4f}",
                         f"{macro['auc']:.4f}",
                         f"{macro['mse']:.4f}",
                         f"{macro['kappa']:.4f}",
                         '-'])

        # 加权平均
        writer.writerow(['weighted avg',
                         f"{weighted['precision']:.4f}",
                         f"{weighted['recall']:.4f}",
                         f"{weighted['f1']:.4f}",
                         f"{weighted['auc']:.4f}",
                         f"{weighted['mse']:.4f}",
                         f"{weighted['kappa']:.4f}",
                         '-'])

        # 微平均
        writer.writerow(['micro avg',
                         f"{micro['precision']:.4f}",
                         f"{micro['recall']:.4f}",
                         f"{micro['f1']:.4f}",
                         '-',
                         f"{micro['mse']:.4f}",
                         '-',
                         '-'])

        # 样本平均
        writer.writerow(['samples avg',
                         f"{samples['precision']:.4f}",
                         f"{samples['recall']:.4f}",
                         f"{samples['f1']:.4f}",
                         '-',
                         '-',
                         '-',
                         '-'])

        # 精确匹配准确率
        writer.writerow(['exact match accuracy',
                         f"{exact_match:.4f}",
                         '', '', '', '', '', ''])

        # 总样本数
        writer.writerow(['total samples',
                         f"{y_true.shape[0]}", '', '', '', '', '', ''])

        # mAP
        writer.writerow(['mAP',
                         f"{mAP:.4f}", '', '', '', '', '', ''])

    print(f"\n集成结果已保存至: {output_csv}")
    print("\n===== 集成模型测试集指标 =====")
    print(f"mAP: {mAP:.4f}")
    print(f"宏平均 F1: {macro['f1']:.4f}")
    print(f"加权平均 F1: {weighted['f1']:.4f}")
    print(f"精确匹配准确率: {exact_match:.4f}")