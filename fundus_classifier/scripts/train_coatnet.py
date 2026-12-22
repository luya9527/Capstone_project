#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

project_root = r"F:\PythonProject\Capstone_project\fundus_classifier"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from trainers.base_trainer import BaseTrainer
from utils.loss import WeightedBCEWithLogitsLoss
from utils.metrics import evaluate_binary_multilabel
from utils.train_utils import get_transform
from datasets.dataset import MultiLabelDataset
from configs.coatnet_config import CoAtNetConfig
from models.baseline.coattnet import coattnet_v2_withWeighted_tiny


class CoAtNetModel(nn.Module):
    def __init__(self, num_classes, pretrained_path=None):
        super().__init__()
        self.backbone = coattnet_v2_withWeighted_tiny(
            num_classes=9,
            stem=True,
            name="coattnet_tiny"
        )
        # 移除原有分类头，替换为恒等映射
        self.backbone.classifier = nn.Identity()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

        # 获取特征维度
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 448, 448)
            feat = self.backbone(dummy)
            feat = self.global_pool(feat)
            feat = self.flatten(feat)
            feature_dim = feat.shape[1]
            print(f"✅ 检测到的特征维度: {feature_dim}")

        self.fc = nn.Linear(feature_dim, num_classes)

        if pretrained_path is not None and os.path.exists(pretrained_path):
            self.load_pretrained(pretrained_path)

    def load_pretrained(self, path):
        print(f"加载预训练权重: {path}")
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint

        # 为 backbone 权重添加 'backbone.' 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('classifier'):
                continue
            if not k.startswith('backbone.'):
                new_key = 'backbone.' + k
            else:
                new_key = k
            new_state_dict[new_key] = v

        missing, unexpected = self.load_state_dict(new_state_dict, strict=False)
        print(f"缺失键（新分类头）: {missing}")
        print(f"意外键（旧分类头）: {unexpected}")
        print("预训练权重加载完成（backbone 部分已加载）")

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.global_pool(feat)
        feat = self.flatten(feat)
        logits = self.fc(feat)
        return logits


class CoAtNetTrainer(BaseTrainer):
    def get_config(self):
        return CoAtNetConfig()

    def create_model(self):
        return CoAtNetModel(
            num_classes=self.cfg.NUM_CLASSES,
            pretrained_path=self.cfg.PRETRAINED_PATH
        )

    def get_criterion(self, pos_weight=None):
        return WeightedBCEWithLogitsLoss(pos_weight=pos_weight)

    def get_loaders(self):
        transform = get_transform(self.cfg.IMG_SIZE)

        train_dataset = MultiLabelDataset(
            csv_path=self.cfg.TRAIN_CSV,
            img_root=self.cfg.TRAIN_IMG_ROOT,
            transform=transform,
            label_columns=self.cfg.LABEL_COLUMNS,
            mean_brightness=self.cfg.MEAN_BRIGHTNESS,
            preprocess_type=self.cfg.PREPROCESS_TYPE,
            cliplimit=self.cfg.CLIP_LIMIT,
            gridsize=self.cfg.GRID_SIZE,
            cache_dir=self.cfg.CACHE_DIR_TRAIN,
            binary_labels=True
        )
        val_dataset = MultiLabelDataset(
            csv_path=self.cfg.VAL_CSV,
            img_root=self.cfg.VAL_IMG_ROOT,
            transform=transform,
            label_columns=self.cfg.LABEL_COLUMNS,
            mean_brightness=self.cfg.MEAN_BRIGHTNESS,
            preprocess_type=self.cfg.PREPROCESS_TYPE,
            cliplimit=self.cfg.CLIP_LIMIT,
            gridsize=self.cfg.GRID_SIZE,
            cache_dir=self.cfg.CACHE_DIR_VAL,
            binary_labels=True
        )
        test_dataset = MultiLabelDataset(
            csv_path=self.cfg.TEST_CSV,
            img_root=self.cfg.TEST_IMG_ROOT,
            transform=transform,
            label_columns=self.cfg.LABEL_COLUMNS,
            mean_brightness=self.cfg.MEAN_BRIGHTNESS,
            preprocess_type=self.cfg.PREPROCESS_TYPE,
            cliplimit=self.cfg.CLIP_LIMIT,
            gridsize=self.cfg.GRID_SIZE,
            cache_dir=self.cfg.CACHE_DIR_TEST,
            binary_labels=True
        )

        print(f"训练集样本数: {len(train_dataset)}")
        print(f"验证集样本数: {len(val_dataset)}")
        print(f"测试集样本数: {len(test_dataset)}")

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.cfg.BATCH_SIZE,
            shuffle=True,
            num_workers=self.cfg.NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True if self.cfg.NUM_WORKERS > 0 else False
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=self.cfg.NUM_WORKERS,
            pin_memory=True,
            persistent_workers=True if self.cfg.NUM_WORKERS > 0 else False
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=self.cfg.NUM_WORKERS,
            pin_memory=True,
            persistent_workers=True if self.cfg.NUM_WORKERS > 0 else False
        )
        return train_loader, val_loader, test_loader

    def evaluate_model(self, model, loader, thresholds=0.5):
        return evaluate_binary_multilabel(
            model, loader, self.get_criterion(), self.device,
            thresholds=thresholds
        )

    def get_monitor_metric_name(self):
        return 'mAP'

    def get_log_header(self):
        return ['epoch', 'train_loss', 'val_loss',
                'mAP', 'f1_macro', 'accuracy', 'auc_macro',
                'precision_macro', 'recall_macro', 'kappa_macro', 'lr']


if __name__ == '__main__':
    trainer = CoAtNetTrainer()
    trainer.fit()