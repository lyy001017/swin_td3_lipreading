import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1dBlock(nn.Module):
    """标准的 1D 卷积块: Conv1d -> BN -> ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups=groups,
                              bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class MultiDilatedLayer(nn.Module):
    """
    论文公式 (2) 的实现: H_l(X_l) = sum( d_i * TC(x_i) )
    针对密集连接中的每一个输入特征 x_i，应用不同的 dilation rate。
    """

    def __init__(self, L, k, bc):
        super().__init__()
        self.L = L
        self.k = k
        self.bc = bc

        # 预先定义好针对每一个切片的卷积层
        # 第0部分 (x0) 对应 dilation=1
        self.convs = nn.ModuleList()
        self.convs.append(nn.Conv1d(bc, k, kernel_size=3, padding=1, dilation=1, bias=False))

        # 后续部分 (x1...xL) 对应 dilation = 2^(i+1) (指数增长，Table 5 结论)
        for i in range(L):
            dilation = 2 ** (i + 1)
            padding = dilation
            self.convs.append(nn.Conv1d(k, k, kernel_size=3, padding=padding, dilation=dilation, bias=False))

    def forward(self, x):
        # x 是所有之前层的 concat: [x0, x1, ..., x_l-1]
        # x0 的通道数是 bc，其他的通道数是 k

        # 1. 处理 x0 (Base channels)
        # 切片: x[:, :bc]
        out = self.convs[0](x[:, :self.bc, :])

        # 2. 处理后续的 x_i
        current_idx = self.bc
        for i in range(self.L):
            # 如果输入 x 的通道数不足以切出下一个 k，说明这是推理时的构建过程，或者层数没满
            if current_idx >= x.shape[1]:
                break

            # 切片: x[:, bc + i*k : bc + (i+1)*k]
            # 论文逻辑：对第 i 个 skip connection 应用 dilation = 2^(i+1)
            part = x[:, current_idx: current_idx + self.k, :]
            out = out + self.convs[i + 1](part)  # Element-wise Summation
            current_idx += self.k

        return out


class TD2Block(nn.Module):
    """
    图 3(b) 和 Pseudocode 中的 TD2Block。
    包含一个 Multi-Dilated Layer 的循环堆叠。
    """

    def __init__(self, in_channels, L, k, t, bc):
        super().__init__()
        self.L = L
        self.k = k
        self.bc = bc

        # 1. 初始 Bottleneck Layer (Algorithm A.1: bnLayer(out_c=bc))
        # 将输入特征压缩/映射到 bc (Base Channels)
        self.init_bottleneck = Conv1dBlock(in_channels, bc, kernel_size=1)

        # 2. 堆叠 L 层 Multi-Dilated Layers
        self.layers = nn.ModuleList()
        # 每一层由两部分组成：
        #   (1) Bottleneck (1x1 conv) -> 这里的逻辑略微复杂，论文伪代码中 implying
        #       在 concat 之前似乎有个 bottleneck 或者是对 MDLayer 的输入做处理
        #       根据伪代码: MDLayer 内部做卷积，外部 concat。
        #       但在 DenseBlock 中，通常每层的输入是 growing 的。

        # 修正逻辑依据伪代码：
        # for i in range(L):
        #    x_concat = Concat([x, MDlayer(x)])
        # 这里我们需要构建 L 个 MDLayer。
        # 第 i 个 MDLayer 接收的输入通道数是: bc + i * k
        for i in range(L):
            # 子层包含 BN+ReLU (在 MultiDilatedLayer 外部做，或者内部做)
            # 论文中 MDLayer 只有 Conv。我们在外面套 BN+ReLU。
            # 但为了方便求和，我们在 MDLayer 输出后做 BN+ReLU 比较合理。
            # 不过标准 TCN 是 Conv-BN-ReLU。
            # 这里的实现：MultiDilatedLayer 只包含 Conv (线性)，求和后统一过 BN+ReLU
            self.layers.append(MultiDilatedLayer(i, k, bc))
            self.layers.append(nn.BatchNorm1d(k))
            self.layers.append(nn.ReLU(inplace=True))

        # 3. Transition Layer (Algorithm A.1: bnLayer(out_c = L*k*t))
        # 输入通道总数: bc + L * k
        total_channels = bc + L * k
        out_channels = int(total_channels * t)
        self.transition = Conv1dBlock(total_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # 1. Init Bottleneck
        x = self.init_bottleneck(x)  # (B, bc, T)

        # 2. Dense Loop
        # 这里的 x 随着循环不断变大 (Dense Connection)
        # 但注意：MultiDilatedLayer 内部只对 input 的特定切片做卷积
        for i in range(0, len(self.layers), 3):
            md_layer = self.layers[i]
            bn = self.layers[i + 1]
            relu = self.layers[i + 2]

            new_feat = md_layer(x)  # 得到 k 通道的新特征
            new_feat = relu(bn(new_feat))

            x = torch.cat([x, new_feat], dim=1)  # Channel Concat

        # 3. Transition
        x = self.transition(x)
        return x


class TD3Block(nn.Module):
    """
    图 4: TD3 Block 是 TD2 Block 的密集连接。
    """

    def __init__(self, in_channels, N, L, k, c, t, bc):
        super().__init__()
        self.N = N

        self.blocks = nn.ModuleList()

        current_in_channels = in_channels

        # 堆叠 N 个 TD2 Blocks
        for i in range(N):
            # 每一个 TD2 Block 输出 int((bc + L*k) * t) 通道
            # 但这里是 Dense 连接，输入给下一个 TD2 的是之前所有 TD2 输出的 concat?
            # 论文 Fig 4 显示：TD2 之间也是 Dense 连接。
            # Pseudocode: x = Concat([x, TD2block(x)])

            td2 = TD2Block(current_in_channels, L, k, t, bc)
            self.blocks.append(td2)

            # 更新下一个 block 的输入通道数
            # TD2 输出通道数
            td2_out_channels = int((bc + L * k) * t)
            current_in_channels += td2_out_channels

        # Compression Layer (Algorithm A.1: bnLayer(out_c = x.size // c))
        # 这里的 c 是压缩比，如果 c=0.5，通道数减半。
        # 伪代码写的是 out_c = x.size // c，这有点歧义，通常 compression 是 out = in * theta (theta < 1).
        # 如果 c=0.5 (论文文本说 compression ratio c=0.5), 可能是 out = in * 0.5
        final_channels = int(current_in_channels * c)
        self.compression = Conv1dBlock(current_in_channels, final_channels, kernel_size=1)

    def forward(self, x):
        for block in self.blocks:
            new_feat = block(x)
            x = torch.cat([x, new_feat], dim=1)  # Dense Connection between TD2 blocks

        x = self.compression(x)
        return x


class TD3Net(nn.Module):
    """
    TD3Net-Best Configuration
    参数默认值对应论文中的 Best 性能配置。
    """

    def __init__(self, input_size, num_classes,
                 B=4,  # Number of TD3 blocks (Table 3)
                 N=10,  # Number of TD2 blocks (Table 4 Best)
                 L=5,  # Number of layers in TD2 (Table 5 Best)
                 k=48,  # Growth rate (Table 4 Best)
                 t=0.5,  # Transition ratio
                 c=0.5,  # Compression ratio
                 dropout=0.0):  # 论文提到 dropout 0.1/0.2，这里预留
        super().__init__()

        # 论文提及: "The first layer, serving as a bottleneck for each TD2 block, was set to produce 4*k feature maps"
        bc = 4 * k

        self.input_proj = nn.Conv1d(input_size, input_size, kernel_size=1)  # 维度适配层

        self.td3_blocks = nn.ModuleList()
        current_channels = input_size

        for i in range(B):
            # 最后一个 Block 不进行压缩 (c=1.0)，其余 c=0.5
            current_c = 1.0 if i == (B - 1) else c

            block = TD3Block(
                in_channels=current_channels,
                N=N, L=L, k=k, c=current_c, t=t, bc=bc
            )
            self.td3_blocks.append(block)

            # 计算下一个 Block 的输入维度
            # TD3Block 的输出维度计算：
            # total_dense_channels = in + N * (int((bc + L*k)*t))
            # out = total_dense_channels * current_c

            td2_out = int((bc + L * k) * t)
            total_dense = current_channels + N * td2_out
            current_channels = int(total_dense * current_c)

        self.classifier = nn.Linear(current_channels, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, lengths=None, B_batch=None):
        # Input x: (B, T, C) - 因为 model.py 传进来的是 (B, T, C)
        # TD3Net (Conv1d) 需要 (B, C, T)

        x = x.transpose(1, 2)  # -> (B, C, T)

        x = self.input_proj(x)

        for block in self.td3_blocks:
            x = block(x)
            if self.dropout.p > 0:
                x = self.dropout(x)

        # Global Temporal Average Pooling
        # 论文 Section 3.1: "class probabilities are obtained via sequence-wise average pooling"
        # 这里简单处理，对 T 维度求平均
        # 如果需要处理 lengths (变长)，可以参考 _average_batch 逻辑，但这里为了纯净复现 TD3Net 结构：

        if lengths is not None:
            # 更加精确的 mask average pooling
            out_list = []
            for i in range(x.size(0)):
                # 注意：经过多层卷积，T 的长度可能没变 (padding=dilation保证了)，直接用 lengths[i]
                length = lengths[i]
                valid = x[i, :, :length]  # (C, valid_T)
                if valid.size(1) > 0:
                    out_list.append(valid.mean(dim=1))
                else:
                    out_list.append(x[i].mean(dim=1))
            x = torch.stack(out_list, dim=0)  # (B, C)
        else:
            x = torch.mean(x, dim=2)  # (B, C)

        x = self.classifier(x)
        return x