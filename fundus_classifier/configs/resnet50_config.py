import os
import torch

class ResNet50Config:
    # 数据路径
    TRAIN_CSV = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/train.csv"
    VAL_CSV   = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/val.csv"
    TEST_CSV  = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/split2/test.csv"
    TRAIN_IMG_ROOT = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    VAL_IMG_ROOT   = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    TEST_IMG_ROOT  = r"F:/PythonProject/Capstone_project/fundus_classifier/EDDFS/OriginalImages"
    IMAGE_COLUMN = "fnames"

    # 预处理
    MEAN_BRIGHTNESS = 76.52
    PREPROCESS_TYPE = '7'
    CLIP_LIMIT = 2.0
    GRID_SIZE = 8

    # 标签（多标签二分类）
    LABEL_COLUMNS = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
    NUM_CLASSES = len(LABEL_COLUMNS)

    # 训练参数
    IMG_SIZE = 448
    BATCH_SIZE = 8                     # 实际 batch size，通过梯度累积模拟有效 batch=16
    ACCUMULATION_STEPS = 2             # 累积 2 步 → 有效 batch = 8 * 2 = 16
    NUM_EPOCHS = 50
    LR = 3e-5
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    SEED = 42

    # 训练策略
    USE_EMA = True
    EMA_DECAY = 0.999
    CLIP_GRAD = 5.0
    EARLY_STOP_PATIENCE = 10           # 增加早停耐心
    USE_AMP = True
    WARMUP_EPOCHS = 5                  # 可用于 warmup，暂未使用
    SCHEDULER_TYPE = 'cosine'          # 使用余弦退火
    LR_FACTOR = 0.5                    # 保留但不用于 cosine
    LR_PATIENCE = 5

    # 缓存
    CACHE_DIR_TRAIN = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\train"
    CACHE_DIR_VAL   = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\val"
    CACHE_DIR_TEST  = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\test"

    # 保存
    SAVE_DIR = r"F:\PythonProject\Capstone_project\fundus_classifier\weights\resnet50"
    POS_WEIGHT_PATH = os.path.join(SAVE_DIR, "pos_weight.npy")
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