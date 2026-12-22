import os
import csv
import json
import numpy as np
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, ReduceLROnPlateau
from tqdm import tqdm
from sklearn.metrics import f1_score

from utils.ema import EMA
from utils.train_utils import setup_seed, save_config

class BaseTrainer:
    """
    训练基类，子类必须实现：
        - get_config() -> config object
        - create_model() -> nn.Module
        - get_criterion(pos_weight) -> nn.Module
        - get_loaders() -> (train_loader, val_loader, test_loader)
        - evaluate_model(model, loader, thresholds) -> metrics_dict
        - get_monitor_metric_name() -> str
        - get_log_header() -> list
    """
    def __init__(self):
        self.cfg = self.get_config()
        self.device = torch.device(self.cfg.DEVICE)
        self.setup()

    def setup(self):
        os.makedirs(self.cfg.SAVE_DIR, exist_ok=True)
        setup_seed(self.cfg.SEED)
        save_config(self.cfg, self.cfg.CONFIG_PATH)

    def get_config(self):
        raise NotImplementedError

    def create_model(self):
        raise NotImplementedError

    def get_criterion(self, pos_weight=None):
        raise NotImplementedError

    def get_loaders(self):
        raise NotImplementedError

    def evaluate_model(self, model, loader, thresholds=0.5):
        raise NotImplementedError

    def get_monitor_metric_name(self):
        raise NotImplementedError

    def get_log_header(self):
        raise NotImplementedError

    def get_optimizer(self, model):
        return optim.AdamW(
            model.parameters(),
            lr=self.cfg.LR,
            weight_decay=self.cfg.WEIGHT_DECAY,
            eps=1e-8
        )

    def get_scheduler(self, optimizer):
        scheduler_type = getattr(self.cfg, 'SCHEDULER_TYPE', 'plateau').lower()
        if scheduler_type == 'cosine':
            warmup_epochs = getattr(self.cfg, 'WARMUP_EPOCHS', 5)
            scheduler_cosine = CosineAnnealingLR(
                optimizer, T_max=self.cfg.NUM_EPOCHS - warmup_epochs, eta_min=1e-6
            )
            scheduler_warmup = LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
            )
            return SequentialLR(
                optimizer,
                schedulers=[scheduler_warmup, scheduler_cosine],
                milestones=[warmup_epochs]
            )
        elif scheduler_type == 'plateau':
            return ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=getattr(self.cfg, 'LR_FACTOR', 0.5),
                patience=getattr(self.cfg, 'LR_PATIENCE', 5),
                verbose=True,
                min_lr=1e-7
            )
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    def get_class_weights(self, train_dataset):
        weight_path = getattr(self.cfg, 'POS_WEIGHT_PATH', None)
        if weight_path is not None and os.path.exists(weight_path):
            print(f"加载已保存的类别权重: {weight_path}")
            pos_weight = np.load(weight_path).tolist()
            print("类别正样本权重:", pos_weight)
            return pos_weight

        print("计算类别权重...")
        num_classes = len(self.cfg.LABEL_COLUMNS)
        pos_counts = np.zeros(num_classes)
        neg_counts = np.zeros(num_classes)

        for i in tqdm(range(len(train_dataset)), desc="计算类别权重"):
            labels = train_dataset[i]['labels'].numpy()
            for j in range(num_classes):
                if labels[j] > 0.5:
                    pos_counts[j] += 1
                else:
                    neg_counts[j] += 1

        pos_weight = []
        for j in range(num_classes):
            if pos_counts[j] == 0:
                weight = 1.0
            else:
                weight = neg_counts[j] / pos_counts[j]
            pos_weight.append(weight)

        print("类别正样本权重:", pos_weight)

        if weight_path is not None:
            np.save(weight_path, np.array(pos_weight))
            print(f"类别权重已保存至: {weight_path}")

        return pos_weight

    def find_best_thresholds(self, model, val_loader, num_classes, step=0.01):
        model.eval()
        all_labels = []
        all_probs = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='收集验证集概率'):
                images = batch['image'].to(self.device)
                labels = batch['labels'].cpu().numpy()
                logits = model(images)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_labels.append(labels)
                all_probs.append(probs)
        all_labels = np.concatenate(all_labels, axis=0)
        all_probs = np.concatenate(all_probs, axis=0)

        best_thresholds = []
        thresholds = np.arange(0.1, 0.9, step)
        for i in range(num_classes):
            best_f1_i = 0.0
            best_th_i = 0.5
            for th in thresholds:
                preds_i = (all_probs[:, i] > th).astype(int)
                f1_i = f1_score(all_labels[:, i], preds_i, zero_division=0)
                if f1_i > best_f1_i:
                    best_f1_i = f1_i
                    best_th_i = th
            best_thresholds.append(best_th_i)
        preds_opt = np.zeros_like(all_probs)
        for i in range(num_classes):
            preds_opt[:, i] = (all_probs[:, i] > best_thresholds[i]).astype(int)
        best_f1_macro = f1_score(all_labels, preds_opt, average='macro', zero_division=0)
        print(f"最佳阈值: {best_thresholds}, 对应验证集宏平均F1: {best_f1_macro:.4f}")
        return best_thresholds, best_f1_macro

    def train_one_epoch(self, model, loader, criterion, optimizer, scaler, ema, epoch):
        model.train()
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"Training Epoch {epoch}")
        current_lr = optimizer.param_groups[0]['lr']

        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['labels'].to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if self.cfg.USE_AMP:
                with autocast('cuda'):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if self.cfg.CLIP_GRAD > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.CLIP_GRAD)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                if self.cfg.CLIP_GRAD > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.CLIP_GRAD)
                optimizer.step()

            if self.cfg.USE_EMA and ema is not None:
                ema.update()

            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item(), 'lr': current_lr})

        return total_loss / len(loader)

    def _get_best_from_log(self):
        monitor = self.get_monitor_metric_name()
        best_metric = 0.0
        best_epoch = 0
        if os.path.exists(self.cfg.LOG_PATH):
            with open(self.cfg.LOG_PATH, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        epoch = int(row['epoch'])
                        val = float(row[monitor])
                        if val > best_metric:
                            best_metric = val
                            best_epoch = epoch
                    except:
                        continue
        return best_epoch, best_metric

    def fit(self):
        train_loader, val_loader, test_loader = self.get_loaders()

        pos_weight = self.get_class_weights(train_loader.dataset)
        pos_weight_tensor = torch.tensor(pos_weight, device=self.device)

        model = self.create_model().to(self.device)
        criterion = self.get_criterion(pos_weight=pos_weight_tensor)
        optimizer = self.get_optimizer(model)
        scheduler = self.get_scheduler(optimizer)
        ema = EMA(model, decay=self.cfg.EMA_DECAY) if self.cfg.USE_EMA else None
        scaler = GradScaler('cuda', enabled=self.cfg.USE_AMP) if self.cfg.DEVICE == 'cuda' and self.cfg.USE_AMP else None

        start_epoch = 1
        best_metric = 0.0
        best_epoch = 0
        best_thresholds = None

        if os.path.exists(self.cfg.CHECKPOINT_PATH):
            checkpoint = torch.load(self.cfg.CHECKPOINT_PATH, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if scaler and 'scaler_state_dict' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_metric = checkpoint.get('best_metric', 0.0)
            best_epoch = checkpoint.get('best_epoch', 0)
            best_thresholds = checkpoint.get('best_thresholds', None)
            print(f"✅ 成功加载检查点，起始 epoch: {start_epoch}, 最佳 {self.get_monitor_metric_name()}: {best_metric:.4f} (最佳 epoch {best_epoch})")

        if best_epoch == 0:
            log_best_epoch, log_best_metric = self._get_best_from_log()
            if log_best_epoch > 0:
                best_epoch = log_best_epoch
                best_metric = log_best_metric
                print(f"从日志读取历史最佳: epoch {best_epoch}, {self.get_monitor_metric_name()}: {best_metric:.4f}")

        if not os.path.exists(self.cfg.LOG_PATH):
            with open(self.cfg.LOG_PATH, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(self.get_log_header())

        monitor_metric = self.get_monitor_metric_name()

        for epoch in range(start_epoch, self.cfg.NUM_EPOCHS + 1):
            # 在训练前检查早停
            if best_epoch > 0 and epoch - best_epoch > self.cfg.EARLY_STOP_PATIENCE:
                print(f" 早停触发：当前epoch {epoch}，最佳epoch {best_epoch}，差值 {epoch - best_epoch} >= 耐心值 {self.cfg.EARLY_STOP_PATIENCE}")
                break

            print(f"\n========== Epoch {epoch}/{self.cfg.NUM_EPOCHS} ==========")
            current_lr = optimizer.param_groups[0]['lr']
            print(f"当前学习率: {current_lr:.6f}")

            train_loss = self.train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, ema, epoch
            )

            val_metrics = self.evaluate_model(model, val_loader, thresholds=0.5)
            val_monitor = val_metrics[monitor_metric]

            print(f"\n训练总结 - Epoch {epoch}:")
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f}")
            for key in ['mAP', 'f1_macro', 'accuracy', 'auc_macro', 'precision_macro', 'recall_macro', 'kappa_macro']:
                if key in val_metrics:
                    print(f"{key}: {val_metrics[key]:.4f}")

            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_monitor)
            else:
                scheduler.step()

            # 记录日志
            row = [epoch, train_loss, val_metrics['loss']]
            for key in self.get_log_header()[3:-1]:
                row.append(val_metrics[key])
            row.append(current_lr)
            with open(self.cfg.LOG_PATH, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(row)

            # 早停与保存最佳模型
            if val_monitor > best_metric:
                best_metric = val_monitor
                best_epoch = epoch
                # 计算最佳阈值
                best_thresholds, best_f1 = self.find_best_thresholds(
                    model, val_loader, len(self.cfg.LABEL_COLUMNS)
                )
                # 保存模型和阈值
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'best_metric': best_metric,
                    'best_epoch': best_epoch,
                    'best_thresholds': best_thresholds,
                }, self.cfg.BEST_MODEL_PATH)
                np.save(os.path.join(self.cfg.SAVE_DIR, 'best_thresholds.npy'), best_thresholds)
                print(f"✅ 保存最佳模型 - {monitor_metric}={best_metric:.4f}, 最佳阈值已保存")
            else:
                print(f" {monitor_metric} 未提升，当前epoch {epoch}，最佳epoch {best_epoch}，差值 {epoch - best_epoch}/{self.cfg.EARLY_STOP_PATIENCE}")

            # 保存检查点
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_metric': best_metric,
                'best_epoch': best_epoch,
                'best_thresholds': best_thresholds,
            }
            if scaler:
                checkpoint['scaler_state_dict'] = scaler.state_dict()
            torch.save(checkpoint, self.cfg.CHECKPOINT_PATH)
            print(f" 检查点已保存至 {self.cfg.CHECKPOINT_PATH}")

        print(f"\n========== 训练完成 ==========")
        print(f"最佳 Epoch: {best_epoch} | 最佳 {monitor_metric}: {best_metric:.4f}")
        print(f"最佳阈值已保存至: {os.path.join(self.cfg.SAVE_DIR, 'best_thresholds.npy')}")

        # ========== 确保最佳模型包含阈值 ==========
        # 如果最佳模型文件中没有阈值（例如中断时未触发保存），则重新计算并更新
        if os.path.exists(self.cfg.BEST_MODEL_PATH):
            best_check = torch.load(self.cfg.BEST_MODEL_PATH, map_location='cpu', weights_only=False)
            if 'best_thresholds' not in best_check or best_check['best_thresholds'] is None:
                print("最佳模型文件中缺少阈值，正在计算中...")
                # 加载模型权重
                model.load_state_dict(best_check['model_state_dict'])
                best_thresholds, _ = self.find_best_thresholds(model, val_loader, len(self.cfg.LABEL_COLUMNS))
                best_check['best_thresholds'] = best_thresholds
                torch.save(best_check, self.cfg.BEST_MODEL_PATH)
                np.save(os.path.join(self.cfg.SAVE_DIR, 'best_thresholds.npy'), best_thresholds)
                print("最佳阈值已补充并保存。")

        self.test()

    def test(self):
        """在测试集上评估最佳模型，使用保存的最佳阈值，并将结果写入训练日志CSV末尾"""
        print("\n========== 开始评估最佳模型（测试集） ==========")
        _, _, test_loader = self.get_loaders()
        model = self.create_model().to(self.device)

        best_thresholds = None
        if os.path.exists(self.cfg.BEST_MODEL_PATH):
            checkpoint = torch.load(self.cfg.BEST_MODEL_PATH, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            best_thresholds = checkpoint.get('best_thresholds', None)
            # 如果 checkpoint 中没有，尝试从 npy 文件加载
            if best_thresholds is None:
                npy_path = os.path.join(self.cfg.SAVE_DIR, 'best_thresholds.npy')
                if os.path.exists(npy_path):
                    best_thresholds = np.load(npy_path).tolist()
                    print(f"从 {npy_path} 加载最佳阈值")
                else:
                    best_thresholds = 0.5
                    print("未找到最佳阈值文件，使用默认阈值 0.5")
            print(f"✅ 成功加载最佳模型（Epoch {checkpoint['epoch']}, {self.get_monitor_metric_name()}={checkpoint['best_metric']:.4f}）")
            print(f"使用最佳阈值: {best_thresholds}")
        else:
            raise FileNotFoundError(f"未找到最佳模型文件: {self.cfg.BEST_MODEL_PATH}")

        criterion = self.get_criterion()
        test_metrics = self.evaluate_model(model, test_loader, thresholds=best_thresholds)

        # 将测试指标写入训练日志CSV末尾（作为一行特殊记录）
        log_header = self.get_log_header()
        # 第一列 epoch，第二列 train_loss，第三列 val_loss，后续各指标，最后一列 lr
        # 测试行：epoch 标记为 'test'，train_loss 留空，val_loss 填入 test_loss，其他指标按顺序填入，lr 留空
        row = ['test', '', test_metrics['loss']]
        for key in log_header[3:-1]:
            row.append(test_metrics[key])
        row.append('')  # lr 列留空
        with open(self.cfg.LOG_PATH, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(row)

        # 打印 metric-value 列表
        print("\n测试集指标:")
        print("metric,value")
        print(f"test_loss,{test_metrics['loss']:.4f}")
        print(f"mAP,{test_metrics['mAP']:.4f}")
        print(f"f1_macro,{test_metrics['f1_macro']:.4f}")
        print(f"accuracy,{test_metrics['accuracy']:.4f}")
        print(f"auc_macro,{test_metrics['auc_macro']:.4f}")
        print(f"precision_macro,{test_metrics['precision_macro']:.4f}")
        print(f"recall_macro,{test_metrics['recall_macro']:.4f}")
        print(f"kappa_macro,{test_metrics['kappa_macro']:.4f}")

        print(f"✅ 测试指标已追加至: {self.cfg.LOG_PATH}")