from collections import OrderedDict
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import math
import os
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import timm  # 使用 timm 下载预训练权重

# -------------------------- 核心配置 --------------------------
# 不再需要 DEFAULT_CFGS，因为改用 timm 下载

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample"""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class ConvBNAct(nn.Module):
    """Conv + BN + Activation"""
    def __init__(self, in_chs: int, out_chs: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 0, act_layer: Callable = nn.SiLU):
        super().__init__()
        self.conv = nn.Conv2d(in_chs, out_chs, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_chs)
        self.act = act_layer() if act_layer is not None else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class MBConv(nn.Module):
    """EfficientNetV2 MBConv Block"""
    def __init__(self, in_chs: int, out_chs: int, expand_ratio: float,
                 kernel_size: int, stride: int, se_ratio: float = 0.25,
                 drop_path_rate: float = 0.):
        super().__init__()
        self.stride = stride
        mid_chs = int(in_chs * expand_ratio)
        
        # Point-wise expansion
        self.expand_conv = ConvBNAct(in_chs, mid_chs, kernel_size=1, act_layer=nn.SiLU) if expand_ratio != 1 else nn.Identity()
        
        # Depth-wise convolution
        self.dw_conv = ConvBNAct(mid_chs, mid_chs, kernel_size=kernel_size,
                                 stride=stride, padding=kernel_size//2, act_layer=nn.SiLU)
        
        # Squeeze-and-Excitation
        self.se = nn.Identity()
        if se_ratio > 0:
            se_chs = int(in_chs * se_ratio)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(mid_chs, se_chs, kernel_size=1),
                nn.SiLU(),
                nn.Conv2d(se_chs, mid_chs, kernel_size=1),
                nn.Sigmoid()
            )
        
        # Point-wise projection
        self.project_conv = ConvBNAct(mid_chs, out_chs, kernel_size=1, act_layer=None)
        
        # Residual connection & DropPath
        self.residual = (in_chs == out_chs and stride == 1)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.expand_conv(x)
        x = self.dw_conv(x)
        x = self.se(x)
        x = self.project_conv(x)
        if self.residual:
            x = self.drop_path(x) + residual
        return x


class EfficientNetV2(nn.Module):
    """EfficientNetV2 Main Model"""
    def __init__(self, cfg: Dict, num_classes: int = 1000, drop_rate: float = 0.):
        super().__init__()
        # Model config
        self.cfg = cfg
        self.num_classes = num_classes
        self.drop_rate = drop_rate
        
        # Stem
        stem_chs = cfg.get("stem_chs", 24)
        self.stem = ConvBNAct(3, stem_chs, kernel_size=3, stride=2, padding=1, act_layer=nn.SiLU)
        
        # Blocks
        blocks_cfg = cfg.get("blocks", [])
        in_chs = stem_chs
        drop_path_rates = [x.item() for x in torch.linspace(0, 0.2, sum([b[4] for b in blocks_cfg]))]
        cur = 0
        self.blocks = nn.Sequential()
        for i, (k, exp, c, s, n, se) in enumerate(blocks_cfg):
            stage = nn.Sequential()
            for j in range(n):
                stride = s if j == 0 else 1
                stage.add_module(
                    f"mbconv_{j}",
                    MBConv(in_chs, c, expand_ratio=exp, kernel_size=k,
                           stride=stride, se_ratio=se, drop_path_rate=drop_path_rates[cur])
                )
                in_chs = c
                cur += 1
            self.blocks.add_module(f"stage_{i}", stage)
        
        # Head
        head_chs = cfg.get("head_chs", 1280)
        self.head = nn.Sequential(
            ConvBNAct(in_chs, head_chs, kernel_size=1, act_layer=nn.SiLU),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity(),
            nn.Linear(head_chs, num_classes)
        )
        
        # Init weights
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


def _gen_efficientnetv2_config(model_name: str) -> Dict:
    """Generate EfficientNetV2 config based on model name"""
    cfg = {}
    if model_name == "efficientnetv2_s":
        cfg["stem_chs"] = 24
        cfg["blocks"] = [
            # k, exp, c, s, n, se
            (3, 1, 24, 1, 2, 0),
            (3, 4, 48, 2, 4, 0),
            (3, 4, 64, 2, 4, 0),
            (3, 4, 128, 2, 6, 0.25),
            (3, 6, 160, 1, 9, 0.25),
            (3, 6, 256, 2, 15, 0.25),
        ]
        cfg["head_chs"] = 1280
    elif model_name == "efficientnetv2_m":
        cfg["stem_chs"] = 24
        cfg["blocks"] = [
            (3, 1, 24, 1, 3, 0),
            (3, 4, 48, 2, 5, 0),
            (3, 4, 80, 2, 5, 0),
            (3, 4, 160, 2, 7, 0.25),
            (3, 6, 176, 1, 14, 0.25),
            (3, 6, 304, 2, 18, 0.25),
            (3, 6, 512, 1, 5, 0.25),
        ]
        cfg["head_chs"] = 1280
    elif model_name == "efficientnetv2_l":
        cfg["stem_chs"] = 32
        cfg["blocks"] = [
            (3, 1, 32, 1, 4, 0),
            (3, 4, 64, 2, 7, 0),
            (3, 4, 96, 2, 7, 0),
            (3, 4, 192, 2, 10, 0.25),
            (3, 6, 224, 1, 19, 0.25),
            (3, 6, 384, 2, 25, 0.25),
            (3, 6, 640, 1, 7, 0.25),
        ]
        cfg["head_chs"] = 1280
    return cfg


def efficientnetv2_s(pretrained: bool = False, num_classes: int = 1000):
    """EfficientNetV2-S with pretrained weights loaded from timm"""
    cfg = _gen_efficientnetv2_config("efficientnetv2_s")
    model = EfficientNetV2(cfg, num_classes=num_classes, drop_rate=0.2)  # drop_rate from timm default
    
    if pretrained:
        print("Loading EfficientNetV2-S pretrained weights from timm...")
        # 从 timm 加载预训练模型
        timm_model = timm.create_model('tf_efficientnetv2_s', pretrained=True)
        # 获取其状态字典
        state_dict = timm_model.state_dict()
        # 加载到当前模型，允许部分不匹配（strict=False）
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Missing keys: {missing}")
        if unexpected:
            print(f"Unexpected keys: {unexpected}")
        print("Pretrained weights loaded (with possible mismatches).")
    return model


def efficientnetv2_m(pretrained: bool = False, num_classes: int = 1000):
    """EfficientNetV2-M with pretrained weights loaded from timm"""
    cfg = _gen_efficientnetv2_config("efficientnetv2_m")
    model = EfficientNetV2(cfg, num_classes=num_classes, drop_rate=0.3)
    
    if pretrained:
        print("Loading EfficientNetV2-M pretrained weights from timm...")
        timm_model = timm.create_model('tf_efficientnetv2_m', pretrained=True)
        state_dict = timm_model.state_dict()
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Missing keys: {missing}")
        if unexpected:
            print(f"Unexpected keys: {unexpected}")
        print("Pretrained weights loaded (with possible mismatches).")
    return model


def efficientnetv2_l(pretrained: bool = False, num_classes: int = 1000):
    """EfficientNetV2-L with pretrained weights loaded from timm"""
    cfg = _gen_efficientnetv2_config("efficientnetv2_l")
    model = EfficientNetV2(cfg, num_classes=num_classes, drop_rate=0.4)
    
    if pretrained:
        print("Loading EfficientNetV2-L pretrained weights from timm...")
        timm_model = timm.create_model('tf_efficientnetv2_l', pretrained=True)
        state_dict = timm_model.state_dict()
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"Missing keys: {missing}")
        if unexpected:
            print(f"Unexpected keys: {unexpected}")
        print("Pretrained weights loaded (with possible mismatches).")
    return model


# 测试示例
if __name__ == "__main__":
    model = efficientnetv2_s(pretrained=True)
    x = torch.randn(1, 3, 384, 384)
    output = model(x)
    print(f"EfficientNetV2-S Output shape: {output.shape}")