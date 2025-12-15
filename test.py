import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import Config
from data_loader import get_dataloaders
from model.model import TransformerClassifier
from train import evaluate_epoch
from train import count_trainable_params
from model.cnn_model import CNNClassifier
from utils import log_print


def evaluate_test():
    """加载已训练好的最佳模型，在测试集上进行评估。"""
    config = Config()

    # 只需要测试集 DataLoader（train/val 忽略）
    _, _, test_loader = get_dataloaders(config)

    # 构建模型（与训练阶段选择一致）并加载已保存的最优权重
    if config.MODEL_TYPE.lower() == 'transformer':
        model = TransformerClassifier(config).to(config.DEVICE)
    elif config.MODEL_TYPE.lower() == 'cnn':
        model = CNNClassifier(config).to(config.DEVICE)
    else:
        raise ValueError(f"Unsupported MODEL_TYPE: {config.MODEL_TYPE}, expected 'transformer' or 'cnn'.")

    # 根据模型类型设置前缀和日志文件名
    prefix = config.MODEL_TYPE.lower()
    log_file = f"{prefix}_test_log.txt" if prefix else "test_log.txt"

    # 打印模型可训练参数数量，便于与其他模型对照
    n_params = count_trainable_params(model)
    log_print(f"Model trainable parameters: {n_params}", log_file)

    state_dict = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE)
    model.load_state_dict(state_dict)

    # 在测试集上评估，收集全部预测和标签
    avg_loss, acc, all_preds, all_labels = evaluate_epoch(
        model, test_loader, config.DEVICE, criterion=None, collect_all=True
    )

    if avg_loss is not None:
        log_print(f"\nFinal Test Loss (on held-out set): {avg_loss:.4f}", log_file)
    log_print(f"Final Test Accuracy (on held-out set): {acc:.4f}", log_file)

    target_names = ['Walk', 'Walk_UP', 'Walk_DOWN', 'Sit', 'Stand', 'Lay']
    log_print("\nClassification Report:", log_file)
    log_print(classification_report(all_labels, all_preds, target_names=target_names), log_file)

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Test Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # 根据模型类型为混淆矩阵图片添加前缀
    cm_filename = f"{prefix}_test_confusion_matrix.png" if prefix else "test_confusion_matrix.png"
    plt.savefig(cm_filename)
    log_print(f"Confusion matrix saved as {cm_filename}", log_file)


if __name__ == "__main__":
    evaluate_test()
