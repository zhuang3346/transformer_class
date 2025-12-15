import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class MemoryDataset(Dataset):
    def __init__(self, x_data, y_data):
        # 转换为 Float Tensor
        self.x_data = torch.tensor(x_data, dtype=torch.float32)
        # 标签从 1-6 转换为 0-5
        self.y_data = torch.tensor(y_data - 1, dtype=torch.long)

    def __len__(self):
        return len(self.y_data)

    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]

def get_dataloaders(config):
    print("Loading raw data...")
    # 1. 加载原始训练集 (将被切分为 Train 和 Val)
    x_train_full = np.loadtxt(config.TRAIN_X_PATH)
    y_train_full = np.loadtxt(config.TRAIN_Y_PATH)
    
    # 2. 加载原始测试集 (仅用于最终测试)
    x_test = np.loadtxt(config.TEST_X_PATH)
    y_test = np.loadtxt(config.TEST_Y_PATH)
    
    # 3. 划分训练集和验证集 (Stratified split 保持类别平衡)
    # stratify=y_train_full 确保每一类动作在训练和验证集中比例相同
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, 
        test_size=config.VAL_SPLIT, 
        random_state=config.RANDOM_SEED,
        stratify=y_train_full
    )
    
    print(f"Data Split Summary:")
    print(f"  Train set: {x_train.shape[0]} samples")
    print(f"  Val set:   {x_val.shape[0]} samples")
    print(f"  Test set:  {x_test.shape[0]} samples")

    # 4. 标准化 (Standardization)
    # 关键点：只在训练集上 fit，然后使用相同的均值和方差应用到 val 和 test，防止数据泄漏
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)     # 使用训练集的均值方差
    x_test_scaled = scaler.transform(x_test)   # 使用训练集的均值方差
    
    # 5. 构建 Dataset
    train_dataset = MemoryDataset(x_train_scaled, y_train)
    val_dataset = MemoryDataset(x_val_scaled, y_val)
    test_dataset = MemoryDataset(x_test_scaled, y_test)

    # 6. 构建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader, test_loader