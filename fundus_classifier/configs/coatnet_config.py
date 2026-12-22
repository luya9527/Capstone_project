import os
import torch


class CoAtNetConfig:
    # 数据路径（请根据您的实际路径修改）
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
    BATCH_SIZE = 4          # CoAtNet 显存占用大，建议 4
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
    SCHEDULER_TYPE = 'plateau'
    LR_FACTOR = 0.5
    LR_PATIENCE = 5

    # 预训练权重（请根据实际位置修改）
    PRETRAINED_PATH = r"F:\PythonProject\Capstone_project\pretrained\EDDFS_delN_ml_7_448-parallelnet_v2_withWeighted_tiny_e51_bFalse_bs32-l9e-05_0.2-preFalse-lossbce.pth.tar"

    # 缓存目录
    CACHE_DIR_TRAIN = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\train"
    CACHE_DIR_VAL   = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\val"
    CACHE_DIR_TEST  = r"F:\PythonProject\Capstone_project\fundus_classifier\cache\test"

    # 保存路径
    SAVE_DIR = r"F:\PythonProject\Capstone_project\fundus_classifier\weights\coatnet"

    # 类别权重保存路径
    POS_WEIGHT_PATH = os.path.join(SAVE_DIR, "pos_weight.npy")

    LOG_PATH = os.path.join(SAVE_DIR, "training_log.csv")
    CONFIG_PATH = os.path.join(SAVE_DIR, "config.json")
    BEST_MODEL_PATH = os.path.join(SAVE_DIR, "best_model.pth")
    CHECKPOINT_PATH = os.path.join(SAVE_DIR, "checkpoint_last.pth")
    TEST_METRICS_PATH = os.path.join(SAVE_DIR, "test_metrics.csv")