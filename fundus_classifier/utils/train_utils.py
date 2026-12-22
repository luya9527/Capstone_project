import os
import json
import numpy as np
import torch
from torchvision import transforms

def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def save_config(config, path):
    config_dict = {k: v for k, v in config.__dict__.items() if not k.startswith('__')}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=4, ensure_ascii=False)

def get_transform(img_size):
    """基础图像变换（Resize + ToTensor + 标准化）"""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])