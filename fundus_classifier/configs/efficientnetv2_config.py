import os
import torch

class EfficientNetV2Config:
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

    # 标签（二分类）
    LABEL_COLUMNS = ['normal', 'DR', 'AMD', 'glaucoma', 'myopia', 'RVO', 'LS', 'hyper', 'others']
    NUM_CLASSES = len(LABEL_COLUMNS)

    # 训练参数
    IMG_SIZE = 448
    BATCH_SIZE = 8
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
    EARLY_STOP_PATIENCE = 10
    USE_AMP = True
    WARMUP_EPOCHS = 5
    SCHEDULER_TYPE = 'plateau'        # 使用 ReduceLROnPlateau
    LR_FACTOR = 0.5
    LR_PATIENCE = 5

    # 缓存
    CACHE_DIR_TRAIN = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\train"
    CACHE_DIR_VAL   = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\val"
    CACHE_DIR_TEST  = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\test"

    # 保存
    SAVE_DIR = r"F:\PythonProject\Capstone_project\fundus_classifier\weights\efficientnetv2"
    # 类别权重文件（用于保存/加载）
    POS_WEIGHT_PATH = os.path.join(SAVE_DIR, "pos_weight.npy")
    
    LOG_PATH = os.path.join(SAVE_DIR, "training_log.csv")
    CONFIG_PATH = os.path.join(SAVE_DIR, "config.json")
    BEST_MODEL_PATH = os.path.join(SAVE_DIR, "best_model.pth")
    CHECKPOINT_PATH = os.path.join(SAVE_DIR, "checkpoint_last.pth")
    TEST_METRICS_PATH = os.path.join(SAVE_DIR, "test_metrics.csv")
    # 不保存详细预测