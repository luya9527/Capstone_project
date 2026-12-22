import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightedBCEWithLogitsLoss(nn.Module):
    """带正样本权重的二元交叉熵损失"""
    def __init__(self, pos_weight=None, smoothing=0.0):
        super().__init__()
        self.pos_weight = pos_weight
        self.smoothing = smoothing

    def forward(self, logits, targets):
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )


class FocalLoss(nn.Module):
    """Focal Loss for multi-label classification"""
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # 可以是标量或每个类别的权重张量（形状 [num_classes]）
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # targets 应为 float，值在 [0,1]
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # 预测正确的概率
        focal_loss = (1 - pt) ** self.gamma * bce_loss
        if self.alpha is not None:
            # 若 alpha 为每个类别的权重，需扩展为 [batch, num_classes]
            if self.alpha.dim() == 1:
                alpha = self.alpha.unsqueeze(0)  # [1, num_classes]
            else:
                alpha = self.alpha
            focal_loss = alpha * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss