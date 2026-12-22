import os
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_
import timm

from models.retfound.utils.pos_embed import interpolate_pos_embed

class RETFoundModel(nn.Module):
    """
    RETFound 模型封装（基于 timm 的 ViT-large）
    加载 MAE 预训练权重，并重新初始化分类头。
    """
    def __init__(self, num_classes, img_size=224, drop_path_rate=0.2, global_pool=True, pretrained_path=None):
        super().__init__()
        # 使用 timm 创建模型，设置 global_pool='avg' 以使用平均池化
        self.backbone = timm.create_model(
            'vit_large_patch16_224',
            pretrained=False,
            num_classes=num_classes,
            drop_path_rate=drop_path_rate,
            global_pool='avg' if global_pool else None,
        )
        self.num_classes = num_classes
        self.img_size = img_size

        if pretrained_path is not None and os.path.exists(pretrained_path):
            self.load_pretrained(pretrained_path)
        else:
            print("警告：未加载预训练权重，将从头训练")

    def load_pretrained(self, path):
        print(f"加载预训练权重: {path}")
        checkpoint = torch.load(path, map_location='cpu')
        if 'model' in checkpoint:
            checkpoint_model = checkpoint['model']
        else:
            checkpoint_model = checkpoint

        # 获取当前模型的状态字典
        state_dict = self.backbone.state_dict()

        # 移除预训练权重中的分类头（因为我们的 num_classes 可能不同）
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict.get(k, torch.zeros(0)).shape:
                print(f"移除分类头键 {k}（尺寸不匹配）")
                del checkpoint_model[k]

        # 插值位置编码
        interpolate_pos_embed(self.backbone, checkpoint_model)

        # 加载权重（strict=False）
        msg = self.backbone.load_state_dict(checkpoint_model, strict=False)
        print(msg)

        # 检查缺失的键，应只包含分类头
        missing_keys = set(msg.missing_keys)
        expected_missing = {'head.weight', 'head.bias'}
        if not missing_keys.issubset(expected_missing):
            print(f"警告：缺失的键 {missing_keys - expected_missing} 不在预期中，可能影响性能")

        # 重新初始化分类头
        if hasattr(self.backbone, 'head'):
            trunc_normal_(self.backbone.head.weight, std=2e-5)
            if self.backbone.head.bias is not None:
                nn.init.constant_(self.backbone.head.bias, 0)

        print("预训练权重加载完成，分类头已重新初始化")

    def forward(self, x):
        # 输入已经由 transform 缩放到 224，直接传入 backbone
        logits = self.backbone(x)
        return logits