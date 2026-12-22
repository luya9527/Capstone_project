#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, cohen_kappa_score, confusion_matrix,
                             classification_report)
import matplotlib.pyplot as plt
import timm
from timm.utils import ModelEma
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录
project_root = r"F:\PythonProject\Capstone_project\fundus_classifier"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from configs.amd_grading_config import AMDGradingConfig
from datasets.dataset import MultiLabelDataset

# ===================== 配置 =====================
cfg = AMDGradingConfig()
cfg.save_config()
device = torch.device(cfg.DEVICE)
torch.backends.cudnn.benchmark = True

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed()

# ===================== AMD分级数据集 =====================
class AMDGradingDataset(MultiLabelDataset):
    """
    继承 MultiLabelDataset，利用其缓存预处理图像的功能，
    但返回单个标签（AMD等级）而不是多标签向量。
    """
    def __init__(self, csv_path, img_root, transform=None,
                 label_columns=None, mean_brightness=76.52,
                 preprocess_type='7', cliplimit=2.0, gridsize=8,
                 cache_dir=None, binary_labels=False):
        # 强制 binary_labels=False，因为我们要原始等级
        super().__init__(csv_path, img_root, transform,
                         label_columns, mean_brightness,
                         preprocess_type, cliplimit, gridsize,
                         cache_dir, binary_labels=False)
        # 确保 label_columns 包含 AMD 列
        amd_index = self.label_columns.index('AMD') if 'AMD' in self.label_columns else None
        if amd_index is None:
            raise ValueError("label_columns 中必须包含 'AMD' 列")
        self.amd_labels = self.df[self.label_columns[amd_index]].values.astype(np.int64)

    def __getitem__(self, idx):
        # 调用父类的 __getitem__ 获取图像和文件名
        data = super().__getitem__(idx)
        image = data['image']          # 已经过 transform 和增强（包含 Resize）
        img_name = data['filename']
        label = self.amd_labels[idx]    # AMD 等级（0-3）
        return image, label, img_name

# ===================== 数据变换 =====================
def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    val_test_transform = transforms.Compose([
        transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    return train_transform, val_test_transform

# ===================== 双骨架融合模型 =====================
class FusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # EfficientNetV2-S (22M 参数)
        self.efn = timm.create_model(
            "tf_efficientnetv2_s",
            pretrained=True,
            num_classes=0,
            drop_rate=cfg.DROP_RATE,
        )
        self.efn_dim = self.efn.num_features  # 1280

        # Swin-Tiny (28M 参数)
        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=True,
            num_classes=0,
            drop_rate=cfg.DROP_RATE,
            img_size=cfg.IMG_SIZE
        )
        self.swin_dim = self.swin.num_features  # 768

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(self.efn_dim + self.swin_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(cfg.DROP_RATE),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(cfg.DROP_RATE),
            nn.Linear(512, cfg.NUM_CLASSES)   # 输出4类
        )

    def forward(self, x):
        efn_feat = self.efn(x)
        swin_feat = self.swin(x)
        fusion_feat = torch.cat([efn_feat, swin_feat], dim=1)
        fusion_feat = self.fusion(fusion_feat)
        out = self.classifier(fusion_feat)
        return out

# ===================== 类别权重计算 =====================
def compute_class_weights(dataset):
    labels = dataset.amd_labels
    counts = np.bincount(labels, minlength=cfg.NUM_CLASSES)
    total = len(labels)
    raw_weights = total / (cfg.NUM_CLASSES * counts.astype(np.float32))
    raw_weights = np.where(np.isfinite(raw_weights), raw_weights, 1.0)
    log_weights = np.log(raw_weights + 1)
    if log_weights.max() != log_weights.min():
        norm_weights = 1.0 + (log_weights - log_weights.min()) * (cfg.MAX_WEIGHT - 1.0) / (log_weights.max() - log_weights.min())
    else:
        norm_weights = np.ones_like(log_weights)
    print(f"原始权重: {raw_weights}")
    print(f"对数缩放: {log_weights}")
    print(f"归一化权重: {norm_weights}")
    return torch.tensor(norm_weights, dtype=torch.float32).to(device)

# ===================== Focal Loss =====================
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.weight = weight

    def forward(self, inputs, targets):
        n_classes = inputs.size(-1)
        one_hot = torch.zeros_like(inputs).scatter(1, targets.unsqueeze(1), 1)
        one_hot = one_hot * (1 - self.label_smoothing) + self.label_smoothing / n_classes
        log_prob = F.log_softmax(inputs, dim=-1)
        ce_loss = -(one_hot * log_prob).sum(dim=-1)
        if self.weight is not None:
            ce_loss = ce_loss * self.weight[targets]
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# ===================== 评估函数 =====================
def evaluate(model, loader, criterion, save_results=False, set_name="val"):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        pbar = tqdm(loader, desc=f"Evaluating {set_name}", leave=False)
        for images, labels, _ in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with autocast('cuda', enabled=cfg.USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    kappa = cohen_kappa_score(all_labels, all_preds, weights='quadratic')
    if save_results:
        target_names = ['Class 0', 'Class 1', 'Class 2', 'Class 3']
        report = classification_report(all_labels, all_preds,
                                       target_names=target_names,
                                       output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(os.path.join(cfg.SAVE_DIR, f"{set_name}_report.csv"))
        plot_confusion_matrix(all_labels, all_preds, set_name)
    return avg_loss, acc, precision, recall, f1, kappa

def plot_confusion_matrix(y_true, y_pred, set_name):
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    plt.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'AMD Grading Confusion Matrix ({set_name})')
    plt.colorbar()
    tick_marks = np.arange(cfg.NUM_CLASSES)
    plt.xticks(tick_marks, [f"Class {i}" for i in range(cfg.NUM_CLASSES)], rotation=45)
    plt.yticks(tick_marks, [f"Class {i}" for i in range(cfg.NUM_CLASSES)])
    thresh = cm_normalized.max() / 2.
    for i in range(cm_normalized.shape[0]):
        for j in range(cm_normalized.shape[1]):
            plt.text(j, i, f"{cm_normalized[i, j]:.2f}\n({cm[i, j]})",
                     ha="center", va="center",
                     color="white" if cm_normalized[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    save_path = os.path.join(cfg.SAVE_DIR, f"{set_name}_confusion_matrix.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵已保存至: {save_path}")

# ===================== 加载检查点 =====================
def load_checkpoint(model, optimizer, scheduler, scaler, ema):
    start_epoch = 0
    best_kappa = 0.0
    early_stop_counter = 0
    log_df = pd.DataFrame(columns=['epoch', 'train_loss', 'val_loss', 'val_acc',
                                    'val_precision', 'val_recall', 'val_f1', 'val_kappa', 'lr'])
    if os.path.exists(cfg.CHECKPOINT_PATH):
        checkpoint = torch.load(cfg.CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if scaler and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        if ema and 'ema_state_dict' in checkpoint:
            ema.ema.load_state_dict(checkpoint['ema_state_dict'])
        start_epoch = checkpoint['epoch']
        best_kappa = checkpoint['best_kappa']
        early_stop_counter = checkpoint.get('early_stop_counter', 0)
        if os.path.exists(os.path.join(cfg.SAVE_DIR, "training_log.csv")):
            log_df = pd.read_csv(os.path.join(cfg.SAVE_DIR, "training_log.csv"))
        print(f"✅ 加载断点成功，从第 {start_epoch+1} 轮继续训练")
        print(f"当前最佳Kappa: {best_kappa:.4f}, 早停计数器: {early_stop_counter}")
    else:
        print("⚠️ 未找到断点模型，开始全新训练")
    return model, optimizer, scheduler, scaler, ema, start_epoch, best_kappa, early_stop_counter, log_df

# ===================== 主训练函数 =====================
def train():
    # 1. 数据加载
    train_transform, val_test_transform = get_transforms()
    train_dataset = AMDGradingDataset(
        csv_path=cfg.TRAIN_CSV,
        img_root=cfg.TRAIN_IMG_ROOT,
        transform=train_transform,
        label_columns=['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others'],
        mean_brightness=cfg.MEAN_BRIGHTNESS,
        preprocess_type=cfg.PREPROCESS_TYPE,
        cliplimit=cfg.CLIP_LIMIT,
        gridsize=cfg.GRID_SIZE,
        cache_dir=cfg.CACHE_DIR_TRAIN,
        binary_labels=False
    )
    val_dataset = AMDGradingDataset(
        csv_path=cfg.VAL_CSV,
        img_root=cfg.VAL_IMG_ROOT,
        transform=val_test_transform,
        label_columns=['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others'],
        mean_brightness=cfg.MEAN_BRIGHTNESS,
        preprocess_type=cfg.PREPROCESS_TYPE,
        cliplimit=cfg.CLIP_LIMIT,
        gridsize=cfg.GRID_SIZE,
        cache_dir=cfg.CACHE_DIR_VAL,
        binary_labels=False
    )
    test_dataset = AMDGradingDataset(
        csv_path=cfg.TEST_CSV,
        img_root=cfg.TEST_IMG_ROOT,
        transform=val_test_transform,
        label_columns=['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others'],
        mean_brightness=cfg.MEAN_BRIGHTNESS,
        preprocess_type=cfg.PREPROCESS_TYPE,
        cliplimit=cfg.CLIP_LIMIT,
        gridsize=cfg.GRID_SIZE,
        cache_dir=cfg.CACHE_DIR_TEST,
        binary_labels=False
    )

    # 加权采样（训练集）
    labels = train_dataset.amd_labels
    class_counts = np.bincount(labels, minlength=cfg.NUM_CLASSES)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        sampler=sampler,                # 替换 shuffle=True
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if cfg.NUM_WORKERS > 0 else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True if cfg.NUM_WORKERS > 0 else False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True if cfg.NUM_WORKERS > 0 else False
    )

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}, 测试集: {len(test_dataset)}")

    # 2. 模型、损失、优化器
    model = FusionModel().to(device)
    print("双骨架融合模型构建完成（EfficientNetV2-S + Swin-Tiny）")

    class_weights = compute_class_weights(train_dataset)
    criterion = FocalLoss(weight=class_weights, gamma=cfg.FOCAL_GAMMA)

    optimizer = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    # 使用单周期余弦退火调度器
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.NUM_EPOCHS, eta_min=1e-7)
    ema = ModelEma(model, decay=cfg.EMA_DECAY, device=device) if cfg.USE_EMA else None
    scaler = GradScaler('cuda') if cfg.USE_AMP else None

    # 加载断点
    model, optimizer, scheduler, scaler, ema, start_epoch, best_kappa, early_stop_counter, log_df = load_checkpoint(
        model, optimizer, scheduler, scaler, ema
    )

    # 梯度累积步数
    accumulation_steps = cfg.ACCUMULATION_STEPS

    # 3. 训练循环
    for epoch in range(start_epoch, cfg.NUM_EPOCHS):
        current_epoch = epoch + 1
        start_time = time.time()
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()           # 在 epoch 开始时清零一次
        pbar = tqdm(train_loader, desc=f"Training Epoch {current_epoch}/{cfg.NUM_EPOCHS}")
        for batch_idx, (images, labels, _) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if cfg.USE_AMP:
                with autocast('cuda', enabled=True):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                loss = loss / accumulation_steps
                scaler.scale(loss).backward()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss = loss / accumulation_steps
                loss.backward()

            # 梯度累积：达到累积步数时更新参数
            if (batch_idx + 1) % accumulation_steps == 0:
                if cfg.USE_AMP:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(model.parameters(), cfg.CLIP_GRAD)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    clip_grad_norm_(model.parameters(), cfg.CLIP_GRAD)
                    optimizer.step()
                optimizer.zero_grad()

            if ema is not None:
                ema.update(model)

            # 记录损失（还原为真实值）
            train_loss += loss.item() * images.size(0) * accumulation_steps
            pbar.set_postfix({'loss': f"{loss.item() * accumulation_steps:.3f}"})

        avg_train_loss = train_loss / len(train_loader.dataset)

        # 验证
        val_loss, val_acc, val_precision, val_recall, val_f1, val_kappa = evaluate(
            ema.ema if ema else model, val_loader, criterion
        )

        # 学习率调度器步进
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # 记录日志
        new_row = pd.DataFrame([{
            'epoch': current_epoch,
            'train_loss': avg_train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_precision': val_precision,
            'val_recall': val_recall,
            'val_f1': val_f1,
            'val_kappa': val_kappa,
            'lr': current_lr
        }])
        log_df = pd.concat([log_df, new_row], ignore_index=True)
        log_df.to_csv(os.path.join(cfg.SAVE_DIR, "training_log.csv"), index=False)

        epoch_time = time.time() - start_time
        print(f"\n========== Epoch {current_epoch}/{cfg.NUM_EPOCHS} ==========")
        print(f"耗时: {epoch_time:.0f}s, Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Precision: {val_precision:.4f}")
        print(f"Recall: {val_recall:.4f}, F1: {val_f1:.4f}, Kappa: {val_kappa:.4f}")

        # 保存最佳模型
        if val_kappa > best_kappa:
            best_kappa = val_kappa
            early_stop_counter = 0
            torch.save({
                'epoch': current_epoch,
                'model_state_dict': model.state_dict(),
                'best_kappa': best_kappa
            }, cfg.BEST_MODEL_PATH)
            print(f"✅ 保存最佳模型，Kappa {best_kappa:.4f}")
        else:
            early_stop_counter += 1
            print(f"❌ Kappa未提升，早停计数器: {early_stop_counter}/{cfg.EARLY_STOP_PATIENCE}")

        # 保存断点
        checkpoint = {
            'epoch': current_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_kappa': best_kappa,
            'early_stop_counter': early_stop_counter,
        }
        if scaler:
            checkpoint['scaler_state_dict'] = scaler.state_dict()
        if ema:
            checkpoint['ema_state_dict'] = ema.ema.state_dict()
        torch.save(checkpoint, cfg.CHECKPOINT_PATH)

        if early_stop_counter >= cfg.EARLY_STOP_PATIENCE:
            print(f"早停触发，最佳epoch {current_epoch - early_stop_counter}")
            break

    # 4. 测试
    print("\n========== 测试最佳模型 ==========")
    best_check = torch.load(cfg.BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(best_check['model_state_dict'])
    test_loss, test_acc, test_precision, test_recall, test_f1, test_kappa = evaluate(
        model, test_loader, criterion, save_results=True, set_name="test"
    )
    print("\n========== 最终结果 ==========")
    print(f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.4f}")
    print(f"Precision: {test_precision:.4f}, Recall: {test_recall:.4f}")
    print(f"F1: {test_f1:.4f}, Kappa: {test_kappa:.4f}")

    # 保存简明指标
    with open(cfg.TEST_METRICS_PATH, 'w') as f:
        f.write(f"test_loss,{test_loss:.4f}\n")
        f.write(f"accuracy,{test_acc:.4f}\n")
        f.write(f"f1_macro,{test_f1:.4f}\n")
        f.write(f"kappa,{test_kappa:.4f}\n")

if __name__ == '__main__':
    train()