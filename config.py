
import os


class Config:
    # ----------------- 路径配置（基于相对路径，适配评测环境） -----------------
    # 本文件位于 project/src/config.py，因此项目根目录为该文件的上上级目录
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 天池评测环境中，原始数据放在 tcdata/地表建筑物识别/ 目录下
    DATA_DIR = os.path.join(ROOT_DIR, 'tcdata', '地表建筑物识别')
    TRAIN_MASK_PATH = os.path.join(DATA_DIR, 'train_mask.csv')             # 训练集标签（RLE 编码）
    TEST_SUBMIT_PATH = os.path.join(DATA_DIR, 'test_a_samplesubmit.csv')   # 官方测试提交格式示例
    TRAIN_IMAGE_DIR = os.path.join(DATA_DIR, 'train')                      # 训练图片目录
    TEST_IMAGE_DIR = os.path.join(DATA_DIR, 'test_a')                      # 测试图片目录
    
    # 训练超参数
    IMAGE_SIZE = 512             # 输入图片统一缩放到的尺寸
    BATCH_SIZE = 12              # 批大小
    NUM_WORKERS = 8              # DataLoader 读取数据的进程数
    LR = 1e-4                    # 初始学习率
    WEIGHT_DECAY = 1e-4          # 权重衰减系数（L2 正则）
    EPOCHS = 50                  # 最多训练轮数
    EARLY_STOPPING_PATIENCE = 5  # 早停：若验证集 5 轮无提升则停止训练
    GRAD_CLIP = 1.0              # 梯度裁剪上限
    DEVICE = 'cuda'              # 训练与推理使用的设备
    
    # K 折交叉验证配置
    FOLDS = 3                    # 折数
    CURRENT_FOLD = 0             # 当前正在训练 / 使用的折索引
    SEED = 42                    # 随机种子，保证结果可复现
    
    # 训练过程优化相关
    USE_SCHEDULER = True         # 是否使用余弦退火学习率调度器
    USE_EMA = True               # 是否启用 EMA 模型
    EMA_DECAY = 0.999            # EMA 衰减系数
    USE_FOCAL_LOSS = False       # 是否使用Focal Loss
    FOCAL_ALPHA = 0.25           # Focal Loss的alpha参数
    FOCAL_GAMMA = 2.0            # Focal Loss的gamma参数
    USE_TVERSKY_LOSS = True      # 是否使用Tversky Loss
    TVERSKY_ALPHA = 0.7          # Tversky Loss的alpha参数
    
    # 数据增强相关参数
    AUGMENTATION = True          # 是否开启数据增强
    AUGMENT_PROB = 1.0           # 触发复杂增强流水线的概率
    AUG_COLOR_PROB = 0.6         # 颜色扰动触发概率
    AUG_BLUR_PROB = 0.4          # 模糊操作触发概率
    AUG_SCALE_MIN = 0.88         # 随机缩放下限
    AUG_SCALE_MAX = 1.12         # 随机缩放上限
    LABEL_SMOOTHING = 0.0        # 标签平滑系数
    
    # 调试模式：只用少量样本跑通流程，便于快速排错
    DEBUG_TRAIN = False
    DEBUG_PREDICT = False
    DEBUG_SAMPLE_SIZE = 5000     # 调试时最多使用的样本数
    
    # 预测后处理相关参数
    PREDICTION_THRESHOLD = 0.52  # 概率阈值，大于该值判为前景（建筑物）
    MIN_SIZE = 0                 # 小目标移除面积阈值（先设为0，用optimize模式搜索最优值）
    AREA_THRESHOLD = 0            # 小孔洞填充面积阈值（先设为0，用optimize模式搜索最优值）
    USE_MULTI_SCALE_TTA = True   # 是否使用多尺度TTA
    TTA_SCALES = [0.9, 1.0, 1.1] # TTA多尺度列表
    
    # user_data 目录用于存放模型与中间结果
    USER_DATA_DIR = os.path.join(ROOT_DIR, 'user_data')
    MODEL_DIR = os.path.join(USER_DATA_DIR, 'model_data')

    # 模型权重与结果文件路径（保存在 user_data / prediction_result 下）
    MODEL_SAVE_PATH = os.path.join(MODEL_DIR, 'best_model.pth')
    CHECKPOINT_PATH = os.path.join(MODEL_DIR, 'checkpoint.pth') 
    SUBMISSION_PATH = os.path.join(ROOT_DIR, 'prediction_result', 'result.csv')
