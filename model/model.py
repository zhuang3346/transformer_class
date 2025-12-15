import torch
import torch.nn as nn
import math
import torch.nn.functional as F


# 1. 位置编码 (Positional Encoding)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 注册为 buffer，不是模型参数，不随梯度更新
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x: [Batch, Seq_Len, D_Model]
        x = x + self.pe[:, :x.size(1), :]
        return x


# 2. 多头自注意力机制 (Multi-Head Self-Attention)
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_head):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"

        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_model // n_head

        # 定义 W_q, W_k, W_v, W_o
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # 1. 线性变换并分头: [Batch, Seq_Len, D_Model] -> [Batch, N_Head, Seq_Len, D_k]
        Q = self.w_q(q).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        K = self.w_k(k).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)
        V = self.w_v(v).view(batch_size, -1, self.n_head, self.d_k).transpose(1, 2)

        # 2. 缩放点积注意力 (Scaled Dot-Product Attention)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = torch.softmax(scores, dim=-1)

        # 3. 加权求和
        out = torch.matmul(attn, V)  # [Batch, N_Head, Seq_Len, D_k]

        # 4. 拼接多头并线性变换
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.fc_out(out)


# 3. 前馈神经网络 (Feed Forward Network)
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))


# 4. 完整的 Encoder Layer (包含残差连接和层归一化)
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_head, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Sublayer 1: Self-Attention + Add & Norm
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask)))

        # Sublayer 2: FFN + Add & Norm
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


# 5. 最终分类模型 TransformerClassifier
class TransformerClassifier(nn.Module):
    def __init__(self, config):
        super(TransformerClassifier, self).__init__()
        self.config = config

        # 输入投影：将每个标量特征映射到 Transformer 的 d_model
        # 我们把 561 维特征看成长度为 561 的序列，每个 time step 只有 1 维标量
        # 先用线性层把 1 维投影到 D_MODEL，再叠加位置编码（类似 GPT 的 token embedding + pos embedding）
        self.input_embedding = nn.Linear(1, config.D_MODEL)

        # 位置编码：长度至少要覆盖整个序列，这里使用 config.SEQ_LEN
        self.pos_encoder = PositionalEncoding(config.D_MODEL, max_len=config.SEQ_LEN)

        # Transformer Encoder 堆叠
        self.layers = nn.ModuleList([
            EncoderLayer(config.D_MODEL, config.N_HEAD, config.D_FF, config.DROPOUT)
            for _ in range(config.N_LAYERS)
        ])

        # 最终分类头
        self.classifier = nn.Sequential(
            nn.Linear(config.D_MODEL, config.D_MODEL // 2),
            nn.ReLU(),
            nn.Linear(config.D_MODEL // 2, config.NUM_CLASSES)
        )

    def forward(self, x):
        # x shape: [Batch, 561]

        # 1. 将 561 维特征视为长度为 561 的序列，每个 time step 只有 1 维标量
        #    形状: [Batch, Seq_Len=561, 1]
        bs = x.size(0)
        x = x.view(bs, -1, 1)

        # 2. 线性嵌入 + 位置编码
        #    先把 1 维标量映射到 D_MODEL，再加上同维度的位置编码
        x = self.input_embedding(x)  # [Batch, 561, D_Model]
        x = self.pos_encoder(x)

        # 3. 通过 Encoder Layers
        for layer in self.layers:
            x = layer(x)

        # 4. 池化 (Mean Pooling) 获取整个序列的表示
        x = torch.mean(x, dim=1)  # [Batch, D_Model]

        # 5. 分类
        logits = self.classifier(x)  # [Batch, Num_Classes]
        return logits