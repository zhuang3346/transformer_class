import matplotlib.pyplot as plt


def plot_history(history, model_type: str = ""):
    """根据训练历史绘制损失和准确率曲线，并按模型类型前缀保存图片。"""
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'], label='Val Acc')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    prefix = model_type.lower()
    if prefix:
        filename = f"{prefix}_training_curves.png"
    else:
        filename = "training_curves.png"

    plt.savefig(filename)
    print(f"Curves saved as {filename}")


def log_print(message: str, log_file=None) -> None:
    """同时打印到终端并（可选）追加写入日志文件。"""
    print(message)
    if log_file:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(message + "\n")
