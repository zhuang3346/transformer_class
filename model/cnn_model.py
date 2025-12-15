import torch
import torch.nn as nn


class CNNClassifier(nn.Module):
    """1D CNN 模型，用于与 Transformer 模型进行对照实验。

    输入:  [Batch, 561]
    输出: [Batch, Num_Classes]
    参数量设计为与当前 Transformer 模型大致相当 (~6 万级)。
    """

    def __init__(self, config):
        super(CNNClassifier, self).__init__()
        self.config = config

        # 将 561 视为长度为 561 的一维序列，通道数为 1
        in_channels = 1

        # 三层 Conv1d，逐渐增加通道数
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # 全局平均池化，将时间维聚合成一个向量
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # 全连接分类头：128 -> 128 -> 64 -> Num_Classes
        self.fc1 = nn.Linear(128, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc_out = nn.Linear(64, config.NUM_CLASSES)

    def forward(self, x):
        # x: [Batch, 561]
        batch_size = x.size(0)

        # 重塑为 [Batch, Channels=1, Seq_Len=561]
        x = x.view(batch_size, 1, self.config.INPUT_DIM)

        # 卷积 + 激活 + 池化
        x = self.pool(self.relu(self.conv1(x)))  # [B, 32, L/2]
        x = self.pool(self.relu(self.conv2(x)))  # [B, 64, L/4]
        x = self.relu(self.conv3(x))             # [B, 128, L/4]

        # 全局平均池化到 [B, 128, 1] -> [B, 128]
        x = self.global_avg_pool(x).squeeze(-1)

        # 分类头
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        logits = self.fc_out(x)
        return logits
