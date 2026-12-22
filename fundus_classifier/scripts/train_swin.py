#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import sys
import torch
import torch.nn as nn
import timm

project_root = r"F:\PythonProject\Capstone_project\fundus_classifier"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from trainers.base_trainer import BaseTrainer
from utils.loss import WeightedBCEWithLogitsLoss
from utils.metrics import evaluate_binary_multilabel
from utils.train_utils import get_transform
from datasets.dataset import MultiLabelDataset
from configs.swin_config import SwinConfig


class SwinModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=True,
            num_classes=0,
            img_size=448,
            patch_size=4,
            window_size=14
        )
        self.fc = nn.Linear(768, num_classes)

    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat)


class SwinTrainer(BaseTrainer):
    def get_config(self):
        return SwinConfig()

    def create_model(self):
        return SwinModel(self.cfg.NUM_CLASSES)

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
    trainer = SwinTrainer()
    trainer.fit()