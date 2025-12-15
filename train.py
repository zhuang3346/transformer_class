import torch
import torch.nn as nn
import torch.optim as optim
import copy
import math

from utils import plot_history

from config import Config
from data_loader import get_dataloaders
from model.model import TransformerClassifier
from model.cnn_model import CNNClassifier


def count_trainable_params(model: torch.nn.Module) -> int:
    """统计模型中可训练参数的总数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_one_epoch(model, loader, criterion, optimizer, device, scheduler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # 学习率预热 + 衰减（按 step 更新）
        if scheduler is not None:
            scheduler.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    avg_loss = running_loss / len(loader)
    acc = correct / total
    return avg_loss, acc

def evaluate_epoch(model, loader, device, criterion=None, collect_all=False):
    """通用评估函数，可用于验证或测试。

    - 如果提供 criterion，则返回平均 loss；否则 loss 为 None。
    - 如果 collect_all=True，则返回完整预测和标签列表，便于后续做报告/混淆矩阵。
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            if criterion is not None:
                loss = criterion(outputs, labels)
                running_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

            if collect_all:
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

    acc = correct / total
    avg_loss = running_loss / len(loader) if criterion is not None else None
    return avg_loss, acc, all_preds, all_labels

def train_model():
    # 1. 初始化
    config = Config()
    train_loader, val_loader, test_loader = get_dataloaders(config)
    # 根据配置选择模型类型
    if config.MODEL_TYPE.lower() == 'transformer':
        model = TransformerClassifier(config).to(config.DEVICE)
    elif config.MODEL_TYPE.lower() == 'cnn':
        model = CNNClassifier(config).to(config.DEVICE)
    else:
        raise ValueError(f"Unsupported MODEL_TYPE: {config.MODEL_TYPE}, expected 'transformer' or 'cnn'.")

    # 打印模型可训练参数数量，便于与其他模型对照
    n_params = count_trainable_params(model)
    print(f"Model trainable parameters: {n_params}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # -------- 学习率预热 + 余弦退火（按 step 更新）--------
    steps_per_epoch = len(train_loader)
    total_steps = config.EPOCHS * steps_per_epoch

    def lr_lambda(current_step: int):
        """前 config.WARMUP_STEPS 线性预热，其后余弦退火到 0。

        current_step 从 0 开始计数，单位是“优化步数”（batch）。
        """
        if current_step < config.WARMUP_STEPS:
            return float(current_step + 1) / float(max(1, config.WARMUP_STEPS))

        progress = float(current_step - config.WARMUP_STEPS) / float(
            max(1, total_steps - config.WARMUP_STEPS)
        )
        # 余弦从 1 -> 0
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    # 记录指标
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    best_val_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    
    # 2. 训练循环
    print("Start Training...")
    for epoch in range(config.EPOCHS):
        # 训练阶段
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE, scheduler
        )
        
        # 验证阶段
        val_loss, val_acc, _, _ = evaluate_epoch(model, val_loader, config.DEVICE, criterion, collect_all=False)
        
        # 当前学习率（从优化器中读取）
        current_lr = optimizer.param_groups[0]["lr"]
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch [{epoch+1}/{config.EPOCHS}] "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.6f}")
        
        # 保存最佳模型 (Checkpointing)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())

    # 3. 绘制曲线（文件名前缀使用当前模型类型，便于区分 transformer/cnn）
    plot_history(history, model_type=config.MODEL_TYPE)

    # 4. 保存在验证集上表现最好的模型权重
    print("\nSaving best model weights...")
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), config.BEST_MODEL_PATH)
    print(f"Best model saved to {config.BEST_MODEL_PATH}")

if __name__ == "__main__":
    train_model()