import torch

class Config:
    # 路径配置
    TRAIN_X_PATH = 'human+activity+recognition+using+smartphones/UCI HAR Dataset/train/X_train.txt'
    TRAIN_Y_PATH = 'human+activity+recognition+using+smartphones/UCI HAR Dataset/train/y_train.txt'
    TEST_X_PATH  = 'human+activity+recognition+using+smartphones/UCI HAR Dataset/test/X_test.txt'
    TEST_Y_PATH  = 'human+activity+recognition+using+smartphones/UCI HAR Dataset/test/y_test.txt'

    # 数据处理参数
    VAL_SPLIT = 0.2       # 从训练集中划分 20% 作为验证集
    RANDOM_SEED = 42      # 随机种子，保证每次划分一致，保证可复现
    
    INPUT_DIM = 561       # 原始特征维度
    NUM_CLASSES = 6       # 6种活动

    # 对 Transformer 来说，我们将 561 维特征视为长度为 561 的序列，
    # 每个 time step 只有 1 维标量特征，通过线性层映射到 D_MODEL 再加位置编码。
    SEQ_LEN = 561         # 序列长度（仅供说明，目前在 Transformer 中通过 x.view(bs, -1, 1) 自动推断）
    INPUT_SIZE = 1        # 每个时间步的特征维度

    # 模型参数
    # MODEL_TYPE 用于选择模型结构: 'transformer' 或 'cnn'
    MODEL_TYPE = 'cnn'  # 可选 'transformer' 或 'cnn'
    D_MODEL = 64
    N_HEAD = 4
    N_LAYERS = 2
    D_FF = 128
    DROPOUT = 0.1

    # 训练参数
    BATCH_SIZE = 128
    EPOCHS = 200
    LEARNING_RATE = 0.001
    WARMUP_STEPS = 100
    
    # 设备与模型保存路径
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 根据模型类型返回对应的最佳模型保存路径
    @property
    def BEST_MODEL_PATH(self) -> str:
        model_type = self.MODEL_TYPE.lower()
        if model_type == 'transformer':
            return 'model/transformer_best_model.pth'
        elif model_type == 'cnn':
            return 'model/cnn_best_model.pth'
        else:
            # 默认退回通用名称，避免直接报错中断
            return 'model/best_model.pth'