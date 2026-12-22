import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, ViTConfig

class RETFoundModel(nn.Module):
    """
    RETFound 模型（基于 MAE 预训练的 Vision Transformer）
    使用 HuggingFace 的 ViTModel 加载权重
    """
    def __init__(self, num_classes, pretrained=True, img_size=224):
        super().__init__()
        if pretrained:
            # 从官方仓库加载预训练权重
            self.backbone = ViTModel.from_pretrained("open-eye/RETFound_MAE")
        else:
            # 使用默认配置初始化
            config = ViTConfig.from_pretrained("open-eye/RETFound_MAE")
            self.backbone = ViTModel(config)
        
        self.feature_dim = self.backbone.config.hidden_size  # 通常为 768
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        self.img_size = img_size

    def forward(self, x):
        # 确保输入尺寸正确
        if x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        
        # ViTModel 接受 pixel_values 参数，返回 last_hidden_state
        outputs = self.backbone(pixel_values=x)
        # 取 [CLS] token 的输出（ViT 默认第一个 token 是 [CLS]）
        cls_features = outputs.last_hidden_state[:, 0, :]  # [B, D]
        logits = self.classifier(cls_features)
        return logits