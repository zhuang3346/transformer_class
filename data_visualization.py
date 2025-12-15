import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import Config


def load_raw_labels(config: Config):
    """只加载 train/test 的标签，用于简单可视化数据分布。"""
    y_train_full = np.loadtxt(config.TRAIN_Y_PATH)
    y_test = np.loadtxt(config.TEST_Y_PATH)

    # 合并 train + test，查看整体标签分布
    y = np.hstack([y_train_full, y_test])
    return y


def plot_label_distribution(y, save_path: str = "label_distribution.png"):
    """绘制类别分布柱状图。"""
    plt.figure(figsize=(6, 4))
    unique, counts = np.unique(y, return_counts=True)
    labels = [int(u) for u in unique]

    sns.barplot(x=labels, y=counts, color="skyblue")
    plt.xlabel("Activity Label")
    plt.ylabel("Count")
    plt.title("Activity Label Distribution (Train + Test)")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Label distribution saved as {save_path}")


def main():
    config = Config()
    # 只加载标签并绘制标签分布，一张图即可
    y = load_raw_labels(config)
    print(f"Loaded labels: y shape = {y.shape}")

    plot_label_distribution(y, save_path="label_distribution.png")


if __name__ == "__main__":
    main()
