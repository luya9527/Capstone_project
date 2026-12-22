import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, accuracy_score,
                             roc_auc_score, precision_score, recall_score,
                             cohen_kappa_score)
import torch
from tqdm import tqdm

@torch.no_grad()
def evaluate_binary_multilabel(model, loader, criterion, device,
                               thresholds=0.5,
                               ema=None, use_ema=False, return_predictions=False):
    """
    评估二分类多标签模型
    thresholds: 可以是标量或每个类别的阈值列表
    返回指标字典，包含 mAP, F1, 准确率, AUC, 精确率, 召回率, Kappa 等。
    """
    if use_ema and ema is not None:
        ema.apply_shadow()

    model.eval()
    all_labels = []
    all_probs = []
    all_preds = []
    all_filenames = []
    losses = []

    for batch in tqdm(loader, desc='Evaluating', leave=False):
        images = batch['image'].to(device)
        labels = batch['labels'].to(device)

        if 'filename' in batch:
            all_filenames.extend(batch['filename'])

        logits = model(images)
        loss = criterion(logits, labels)
        losses.append(loss.item())

        probs = torch.sigmoid(logits).cpu().numpy()
        if isinstance(thresholds, (float, int)):
            preds = (probs > thresholds).astype(int)
        else:
            preds = np.zeros_like(probs)
            for i, th in enumerate(thresholds):
                preds[:, i] = (probs[:, i] > th).astype(int)

        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    if use_ema and ema is not None:
        ema.restore()

    all_labels = np.concatenate(all_labels, axis=0)
    all_preds = np.concatenate(all_preds, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)

    all_probs = np.nan_to_num(all_probs, nan=0.0, posinf=0.0, neginf=0.0)
    all_probs = np.clip(all_probs, 0, 1)

    # 宏平均指标
    try:
        mAP = average_precision_score(all_labels, all_probs, average='macro')
    except ValueError:
        mAP = 0.0

    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    acc = accuracy_score(all_labels, all_preds)
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)

    try:
        auc_macro = roc_auc_score(all_labels, all_probs, average='macro')
    except ValueError:
        auc_macro = 0.0

    # Kappa 按类别平均
    kappa_per_class = []
    for i in range(all_labels.shape[1]):
        try:
            k = cohen_kappa_score(all_labels[:, i], all_preds[:, i], weights='linear')
        except:
            k = 0.0
        kappa_per_class.append(k)
    kappa_macro = np.mean(kappa_per_class)

    metrics = {
        'loss': np.mean(losses),
        'mAP': mAP,
        'f1_macro': f1_macro,
        'accuracy': acc,
        'auc_macro': auc_macro,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'kappa_macro': kappa_macro
    }

    if return_predictions:
        return metrics, {
            'filenames': all_filenames,
            'true_labels': all_labels,
            'pred_probs': all_probs,
            'pred_labels': all_preds
        }
    else:
        return metrics