import os
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torchvision import transforms
from PIL import Image

# 定义模型类
class ConvNeXtModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        import timm
        self.model = timm.create_model('convnext_tiny', pretrained=False, num_classes=num_classes)
    def forward(self, x):
        return self.model(x)

class SwinModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        import timm
        self.backbone = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False, num_classes=0,
                                          img_size=448, patch_size=4, window_size=14)
        self.fc = nn.Linear(768, num_classes)
    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat)

class EfficientNetV2Model(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        import timm
        self.backbone = timm.create_model('tf_efficientnetv2_s', pretrained=False, num_classes=0)
        self.fc = nn.Linear(1280, num_classes)
    def forward(self, x):
        feat = self.backbone(x)
        return self.fc(feat)

class GradingFusionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        import timm
        # EfficientNetV2-S
        self.efn = timm.create_model(
            "tf_efficientnetv2_s",
            pretrained=False,
            num_classes=0,
            drop_rate=0.2,
        )
        self.efn_dim = 1280

        # Swin-Tiny
        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=0,
            drop_rate=0.2,
            img_size=448
        )
        self.swin_dim = 768

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(self.efn_dim + self.swin_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        efn_feat = self.efn(x)
        swin_feat = self.swin(x)
        fusion_feat = torch.cat([efn_feat, swin_feat], dim=1)
        fusion_feat = self.fusion(fusion_feat)
        out = self.classifier(fusion_feat)
        return out

# 模型配置
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WEIGHTS_BASE_DIR = Path(BASE_DIR) / 'diagnosis' / 'weights'
MODEL_WEIGHTS = {
    'convnext': os.path.join(BASE_DIR, 'diagnosis', 'weights', 'convnext', 'best_model.pth'),
    'swin': os.path.join(BASE_DIR, 'diagnosis', 'weights', 'swin', 'best_model.pth'),
    'efficientnetv2': os.path.join(BASE_DIR, 'diagnosis', 'weights', 'efficientnetv2', 'best_model.pth'),
    'dr_grading': os.path.join(BASE_DIR, 'diagnosis', 'weights', 'dr_grading_fusion', 'best_model.pth'),
    'amd_grading': os.path.join(BASE_DIR, 'diagnosis', 'weights', 'amd_grading_fusion', 'best_model.pth'),
}

# 全局模型缓存，避免每次推理重复加载
_MODEL_CACHE = {}

# 预加载状态标记
_PRELOAD_STATUS = {
    'started': False,
    'completed': False,
    'errors': {},
}


def preload_models():
    """
    预加载所有模型到全局缓存（在 Django 启动时后台调用）
    """
    import logging
    import threading
    import os
    import time
    logger = logging.getLogger(__name__)
    
    # 防止同一进程重复启动
    if _PRELOAD_STATUS['started']:
        return
    _PRELOAD_STATUS['started'] = True
    
    # 使用文件锁防止 Django autoreloader 多进程重复加载（Windows 上 RUN_MAIN 检测不可靠）
    lock_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.preload_lock')
    try:
        if os.path.exists(lock_path):
            # 锁文件存在，检查是否超时（5分钟）
            mtime = os.path.getmtime(lock_path)
            if time.time() - mtime < 300:
                logger.info("检测到其他进程正在预加载模型，本进程跳过")
                return
            else:
                # 超时，删除旧锁文件
                os.remove(lock_path)
        # 原子创建锁文件（Windows 上 O_CREAT|O_EXCL 是原子操作）
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except (OSError, FileExistsError):
        logger.info("检测到其他进程正在预加载模型，本进程跳过")
        return
    
    def _load_all():
        try:
            logger.info("=" * 50)
            logger.info("【后台】开始预加载 AI 模型...")
            
            models_to_load = [
                ('convnext', len(DISEASE_LABELS)),
                ('swin', len(DISEASE_LABELS)),
                ('efficientnetv2', len(DISEASE_LABELS)),
                ('dr_grading', 5),
                ('amd_grading', 4),
            ]
            
            for model_name, num_classes in models_to_load:
                try:
                    load_model(model_name, num_classes)
                    logger.info(f"【后台】模型 {model_name} 预加载完成 ✅")
                except Exception as e:
                    _PRELOAD_STATUS['errors'][model_name] = str(e)
                    logger.error(f"【后台】模型 {model_name} 预加载失败 ❌: {e}")
            
            _PRELOAD_STATUS['completed'] = True
            cached_count = len(_MODEL_CACHE)
            logger.info(f"【后台】模型预加载结束，成功 {cached_count}/5，缓存中模型: {list(_MODEL_CACHE.keys())}")
            logger.info("=" * 50)
        finally:
            # 加载完成后删除锁文件
            try:
                os.remove(lock_path)
            except OSError:
                pass
    
    # 在后台线程中加载，避免阻塞 Django 启动
    thread = threading.Thread(target=_load_all, daemon=True, name="ModelPreloader")
    thread.start()
    logger.info("【启动】已启动模型预加载后台线程...")

# 标签配置
DISEASE_LABELS = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
DR_GRADING_LABELS = ['无糖尿病视网膜病变(0级)', '轻度非增殖性病变(1级)', '中度非增殖性病变(2级)', '重度非增殖性病变(3级)', '增殖性病变(4级)']
AMD_GRADING_LABELS = ['无年龄相关性黄斑变性(0级)', '早期/中期变性(1级)', '晚期干性变性(2级)', '晚期湿性变性(3级)']

# 数据变换
def get_transform(img_size=448):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

# 模型加载
def convert_numpy_to_tensor(data):
    """递归地将numpy数组转换为torch tensor"""
    if isinstance(data, np.ndarray):
        # 转换numpy数组为torch tensor
        if data.dtype == np.float64:
            data = data.astype(np.float32)
        return torch.from_numpy(data)
    elif isinstance(data, dict):
        return {k: convert_numpy_to_tensor(v) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(convert_numpy_to_tensor(x) for x in data)
    return data

def load_model(model_name, num_classes):
    """
    加载模型（带全局缓存，首次加载后复用）

    Args:
        model_name: 模型名称
        num_classes: 类别数

    Returns:
        加载好的模型
    """
    import logging
    import numpy as np
    logger = logging.getLogger(__name__)

    cache_key = f"{model_name}_{num_classes}"
    if cache_key in _MODEL_CACHE:
        logger.info(f"从缓存加载模型: {model_name}")
        return _MODEL_CACHE[cache_key]

    logger.info(f"开始加载模型: {model_name}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")

    try:
        if model_name == 'convnext':
            model = ConvNeXtModel(num_classes).to(device)
        elif model_name == 'swin':
            model = SwinModel(num_classes).to(device)
        elif model_name == 'efficientnetv2':
            model = EfficientNetV2Model(num_classes).to(device)
        elif model_name == 'dr_grading' or model_name == 'amd_grading':
            model = GradingFusionModel(num_classes).to(device)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        weight_path = MODEL_WEIGHTS[model_name]
        logger.info(f"模型权重路径: {weight_path}")

        if os.path.exists(weight_path):
            logger.info(f"权重文件存在，开始加载")
            try:
                checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
                logger.info(f"使用 weights_only=True 安全加载权重")
            except Exception as load_err:
                # 静默处理 - 权重文件包含训练元数据，使用不安全加载，但会自动转换numpy对象
                checkpoint = torch.load(weight_path, map_location=device, weights_only=False)

                # 自动检查并转换numpy对象
                if isinstance(checkpoint, dict):
                    has_numpy = any(isinstance(v, (np.ndarray, np.generic)) for v in checkpoint.values())
                    if has_numpy:
                        logger.info(f"自动转换权重文件中的numpy对象为torch tensor")
                        checkpoint = convert_numpy_to_tensor(checkpoint)

            # 处理不同格式的权重文件
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                logger.info(f"使用 model_state_dict 加载模型")
            else:
                state_dict = checkpoint
                logger.info(f"直接加载模型权重")

            # 处理键名不匹配的问题
            if model_name == 'convnext':
                # 权重来源: fundus_classifier ConvNeXtModel(self.backbone + self.fc)
                # 当前模型: ConvNeXtModel(self.model = timm.create_model(...))
                new_state_dict = {}
                for k, v in state_dict.items():
                    if k.startswith('backbone.'):
                        # backbone.stem.0.weight → model.stem.0.weight
                        new_k = 'model.' + k[9:]
                    elif k == 'fc.weight':
                        new_k = 'model.head.fc.weight'
                    elif k == 'fc.bias':
                        new_k = 'model.head.fc.bias'
                    else:
                        new_k = k
                    new_state_dict[new_k] = v
                state_dict = new_state_dict

            # 加载权重
            model.load_state_dict(state_dict)
            model.eval()
            _MODEL_CACHE[cache_key] = model
            logger.info(f"模型 {model_name} 加载成功并已缓存")
            return model
        else:
            logger.error(f"模型权重文件不存在: {weight_path}")
            raise FileNotFoundError(f"Model weights not found: {weight_path}")
    except Exception as e:
        logger.error(f"加载模型 {model_name} 失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise

# 模型推理
def predict_image(model, image, transform):
    """
    预测图像
    
    Args:
        model: 模型
        image: PIL图像
        transform: 数据变换
    
    Returns:
        预测概率和标签
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(image_tensor)
        if model.__class__.__name__ in ['ConvNeXtModel', 'SwinModel', 'EfficientNetV2Model']:
            # 多标签分类
            probs = torch.sigmoid(output).squeeze().cpu().numpy()
            labels = [DISEASE_LABELS[i] for i, prob in enumerate(probs) if prob > 0.5]
        else:
            # 分级分类
            probs = torch.softmax(output, dim=1).squeeze().cpu().numpy()
            pred_idx = torch.argmax(output, dim=1).item()
            labels = [pred_idx]
    
    return probs, labels

# 模型融合
def ensemble_predict(images, transform):
    """
    模型融合预测
    
    Args:
        images: 图像列表
        transform: 数据变换
    
    Returns:
        融合后的预测结果
    """
    import logging
    import numpy as np
    logger = logging.getLogger(__name__)
    
    logger.info("开始模型融合预测")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 加载最佳阈值
    thresholds = None
    threshold_source = "default (0.5)"
    _thresholds = None  # 用于返回值
    try:
        # 尝试从各模型目录加载阈值文件
        for model_name in ['convnext', 'swin', 'efficientnetv2']:
            threshold_file = WEIGHTS_BASE_DIR / model_name / 'best_thresholds.npy'
            if threshold_file.exists():
                thresholds = np.load(threshold_file)
                threshold_source = f"{model_name}/best_thresholds.npy"
                _thresholds = thresholds  # 保存用于返回值
                logger.info(f"加载最佳阈值: {thresholds} (来源: {threshold_source})")
                break
    except Exception as e:
        logger.warning(f"加载阈值文件失败，使用默认阈值: {e}")
        thresholds = None
    
    # 加载模型
    try:
        logger.info("加载Swin模型")
        model_swin = load_model('swin', len(DISEASE_LABELS))
        logger.info("加载EfficientNetV2模型")
        model_effnet = load_model('efficientnetv2', len(DISEASE_LABELS))
        logger.info("加载ConvNeXt模型")
        model_convnext = load_model('convnext', len(DISEASE_LABELS))
        use_convnext = True
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        # 如果ConvNeXt加载失败，使用Swin和EfficientNetV2
        try:
            logger.info("尝试只加载Swin和EfficientNetV2模型")
            model_swin = load_model('swin', len(DISEASE_LABELS))
            model_effnet = load_model('efficientnetv2', len(DISEASE_LABELS))
            use_convnext = False
            logger.info("成功加载Swin和EfficientNetV2模型")
        except Exception as e2:
            logger.error(f"所有模型加载失败: {e2}")
            return None, str(e2)
    
    # 预测
    all_probs = []
    for i, image in enumerate(images):
        logger.info(f"处理第 {i+1} 张图像")
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            # Swin
            output_swin = model_swin(image_tensor)
            prob_swin = torch.sigmoid(output_swin).squeeze().cpu().numpy()
            
            # EfficientNetV2
            output_effnet = model_effnet(image_tensor)
            prob_effnet = torch.sigmoid(output_effnet).squeeze().cpu().numpy()
            
            # 融合概率
            if use_convnext:
                # 使用三个模型融合
                output_convnext = model_convnext(image_tensor)
                prob_convnext = torch.sigmoid(output_convnext).squeeze().cpu().numpy()
                ensemble_prob = (prob_swin + prob_effnet + prob_convnext) / 3.0
                logger.info("使用三个模型融合")
            else:
                # 只使用Swin和EfficientNetV2
                ensemble_prob = (prob_swin + prob_effnet) / 2.0
                logger.info("使用两个模型融合")
            
            # 使用最佳阈值进行后处理（仅用于概率，标签由前端根据概率生成）
            if thresholds is not None:
                # 将阈值信息记录到结果中（但概率值保持原始值，阈值在生成标签时使用）
                logger.info(f"使用阈值进行后处理: {threshold_source}")
            
            all_probs.append(ensemble_prob)
            logger.info(f"图像 {i+1} 预测完成，概率范围: [{ensemble_prob.min():.4f}, {ensemble_prob.max():.4f}]")
    
    logger.info("模型融合预测完成")
    return all_probs, None, _thresholds

# 分级模型预测
def grading_predict(model_name, image, transform):
    """
    分级模型预测
    
    Args:
        model_name: 模型名称 ('dr_grading' 或 'amd_grading')
        image: PIL图像
        transform: 数据变换
    
    Returns:
        预测结果
    """
    import logging
    logger = logging.getLogger(__name__)
    
    logger.info(f"开始分级模型预测: {model_name}")
    
    try:
        if model_name == 'dr_grading':
            logger.info("加载DR分级模型")
            model = load_model('dr_grading', 5)
            labels = DR_GRADING_LABELS
        elif model_name == 'amd_grading':
            logger.info("加载AMD分级模型")
            model = load_model('amd_grading', 4)
            labels = AMD_GRADING_LABELS
        else:
            raise ValueError(f"Unknown grading model: {model_name}")
    except Exception as e:
        logger.error(f"分级模型加载失败: {e}")
        return None, None, str(e)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(image_tensor)
        probs = torch.softmax(output, dim=1).squeeze().cpu().numpy()
        pred_idx = torch.argmax(output, dim=1).item()
        pred_label = labels[pred_idx]
        
    logger.info(f"分级预测完成，结果: {pred_label}")
    return pred_label, probs, None
