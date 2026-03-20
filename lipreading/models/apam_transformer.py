# lipreading/models/apam_transformer.py
import math
import torch
import torch.nn as nn

from lipreading.models.swish import Swish  # 项目里已经有的激活函数，可复用


def _average_batch(x, lengths, B):
    """
    与原 model.py 里的 _average_batch 同逻辑：
    x: (B, T, C)
    lengths: list[int]，每个样本真实有效帧数
    返回: (B, C) 的时序平均特征
    """
    # 保险起见，把 x 限制到最大长度
    max_len = x.size(1)
    out = []
    for idx in range(B):
        L = lengths[idx]
        if L > max_len:
            L = max_len
        # 只对前 L 帧求平均
        out.append(x[idx, :L].mean(dim=0))
    return torch.stack(out, dim=0)  # (B, C)


class APAM(nn.Module):
    """
    Adaptive Pooling Attention Module (APAM)
    参考《基于自适应池化注意力 Transformer 的唇语识别方法》思路：
    - 对时间维做 avg pool + max pool，拼接后经过 MLP 生成注意力权重。
    - 用于在进入 MHSA 之前抑制无关信息、增强关键特征。

    输入: x, 形状 (B, T, C)
    输出: x', 形状 (B, T, C)，只是做了逐通道重标定。
    """
    def __init__(self, d_model, reduction=4, act='swish'):
        super(APAM, self).__init__()
        hidden = max(d_model // reduction, 8)

        if act == 'relu':
            act_layer = nn.ReLU()
        elif act == 'prelu':
            act_layer = nn.PReLU(num_parameters=hidden)
        elif act == 'swish':
            act_layer = Swish()
        else:
            act_layer = nn.ReLU()

        self.mlp = nn.Sequential(
            nn.Linear(2 * d_model, hidden, bias=True),
            act_layer,
            nn.Linear(hidden, d_model, bias=True),
            nn.Sigmoid()  # 生成 0~1 的注意力权重
        )

    def forward(self, x):
        # x: (B, T, C)
        # 时间维平均池化
        avg_pool = x.mean(dim=1)              # (B, C)
        # 时间维最大池化
        max_pool, _ = x.max(dim=1)            # (B, C)
        # 拼接
        z = torch.cat([avg_pool, max_pool], dim=-1)  # (B, 2C)
        # 通过 MLP 得到注意力权重
        w = self.mlp(z)                       # (B, C)
        w = w.unsqueeze(1)                    # (B, 1, C)
        # 对每个时间步做逐通道重标定
        return x * w                          # (B, T, C)


class APATBlock(nn.Module):
    """
    一个 APAM + Transformer Encoder Block：
    - APAM：抑制噪声、突出关键通道
    - MHSA：多头自注意力建模时序依赖
    - FFN：前馈网络
    """
    def __init__(self, d_model, nhead=4, dim_feedforward=2048, dropout=0.1, act='swish'):
        super(APATBlock, self).__init__()

        self.apam = APAM(d_model, reduction=4, act=act)

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True  # 直接支持 (B, T, C)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        if act == 'relu':
            act_layer = nn.ReLU()
        elif act == 'prelu':
            act_layer = nn.PReLU(num_parameters=dim_feedforward)
        elif act == 'swish':
            act_layer = Swish()
        else:
            act_layer = nn.ReLU()

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            act_layer,
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

        self.dropout_attn = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        """
        x: (B, T, C)
        key_padding_mask: (B, T)，True 表示要 mask 掉的 padding 帧
        """
        # 1) APAM 注意力预处理
        x_apam = self.apam(x)  # (B, T, C)

        # 2) 多头自注意力
        attn_out, _ = self.self_attn(
            x_apam, x_apam, x_apam,
            key_padding_mask=key_padding_mask
        )
        x = x + self.dropout_attn(attn_out)
        x = self.norm1(x)

        # 3) 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class APATBackend(nn.Module):
    """
    用 APAM + Transformer 来替代 TCN 后端的模块。
    设计目标：
    - 输入 / 输出接口尽量模仿原来的 TCN：
      forward(x, lengths, B)
      x: (B, T, C)
      lengths: 每个样本的有效长度
    - 内部：
      1) 线性映射到 d_model
      2) 过若干个 APATBlock
      3) 用 _average_batch 做时序平均
      4) 线性层输出 num_classes
    """
    def __init__(self,
                 input_size,
                 num_classes,
                 d_model=512,
                 nhead=4,
                 num_layers=3,
                 dim_feedforward=1024,
                 dropout=0.1,
                 relu_type='swish'):
        super(APATBackend, self).__init__()

        self.input_proj = nn.Linear(input_size, d_model)

        blocks = []
        for _ in range(num_layers):
            blocks.append(
                APATBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    act=relu_type
                )
            )
        self.blocks = nn.ModuleList(blocks)

        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, lengths, B):
        """
        x: (B, T, C_in)
        lengths: list[int]，长度为 B
        """
        # 1) 先把输入映射到 d_model 维
        x = self.input_proj(x)  # (B, T, d_model)

        # 2) 生成 padding mask：True 表示要 mask 掉
        max_len = x.size(1)
        device = x.device
        mask = torch.zeros((B, max_len), dtype=torch.bool, device=device)
        for i, L in enumerate(lengths):
            if L < max_len:
                mask[i, L:] = True

        # 3) 堆叠若干个 APATBlock
        for blk in self.blocks:
            x = blk(x, key_padding_mask=mask)

        # 4) 按有效长度做时序平均池化
        pooled = _average_batch(x, lengths, B)  # (B, d_model)

        # 5) 分类层
        logits = self.classifier(pooled)        # (B, num_classes)

        return logits