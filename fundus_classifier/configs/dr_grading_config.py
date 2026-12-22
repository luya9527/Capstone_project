import os
import torch

class DRGradingConfig:
    # 数据路径
    TRAIN_CSV = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/train.csv"
    VAL_CSV   = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/val.csv"
    TEST_CSV  = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/test.csv"
    TRAIN_IMG_ROOT = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    VAL_IMG_ROOT   = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    TEST_IMG_ROOT  = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    IMAGE_COLUMN = "fnames"

    # 预处理（缓存中保持原始预处理后尺寸）
    MEAN_BRIGHTNESS = 76.52
    PREPROCESS_TYPE = '7'
    CLIP_LIMIT = 2.0
    GRID_SIZE = 8

    # 标签：DR分级，5类
    LABEL_COLUMN = "DR"
    NUM_CLASSES = 5

    # 训练参数
    IMG_SIZE = 448
    BATCH_SIZE = 4                      # 实际 batch size，通过梯度累积模拟更大
    NUM_EPOCHS = 50                     # 增加训练轮数
    LR = 3e-5
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SEED = 42

    # 训练策略
    USE_EMA = True
    EMA_DECAY = 0.9                     # 保持与 AMD 一致
    CLIP_GRAD = 5.0
    EARLY_STOP_PATIENCE = 10            # 增加早停耐心
    USE_AMP = True

    # 学习率调度器配置（实际使用 CosineAnnealingLR）
    SCHEDULER_TYPE = 'cosine'           # 标记为余弦退火
    LR_FACTOR = 0.5                     # 保留但不再使用
    LR_PATIENCE = 5

    # Focal Loss 参数
    FOCAL_GAMMA = 2.0
    MAX_WEIGHT = 8.0                    # 提高类别权重上限（参考 AMD）
    DROP_RATE = 0.3

    # 梯度累积（设为 1 则禁用）
    ACCUMULATION_STEPS = 4              # 累积 4 步，有效 batch = 16

    # 缓存目录
    CACHE_DIR_TRAIN = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\train"
    CACHE_DIR_VAL   = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\val"
    CACHE_DIR_TEST  = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\test"

    # 保存路径
    SAVE_DIR = r"F:\PythonProject\Capstone_project\fundus_classifier\weights\dr_grading_fusion"
    LOG_PATH = os.path.join(SAVE_DIR, "training_log.csv")
    CONFIG_PATH = os.path.join(SAVE_DIR, "config.json")
    BEST_MODEL_PATH = os.path.join(SAVE_DIR, "best_model.pth")
    CHECKPOINT_PATH = os.path.join(SAVE_DIR, "checkpoint_last.pth")
    TEST_METRICS_PATH = os.path.join(SAVE_DIR, "test_metrics.csv")

    def save_config(self):
        import json
        os.makedirs(self.SAVE_DIR, exist_ok=True)
        config_dict = {k: v for k, v in self.__dict__.items() if not k.startswith('__') and not callable(v)}
        with open(self.CONFIG_PATH, 'w') as f:
            json.dump(config_dict, f, indent=4)