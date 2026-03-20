import torch
import torch.nn as nn


# =============================================================================
# 1. 基础卷积模块 (完全对齐你提供的源代码)
# =============================================================================

class BasicConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True,
                 bn=True, bias=False, is_cbr=True, dropout_p=False, relu_type='relu'):
        super().__init__()
        self.is_cbr = is_cbr
        self.out_ch = out_channels

        # 定义 Conv 和 BN
        if is_cbr:
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                                  dilation=dilation, groups=groups, bias=bias)
            self.bn = nn.BatchNorm1d(out_channels, eps=1e-5, momentum=0.01, affine=True) if bn else None
            if relu:
                if relu_type == 'relu':
                    self.relu = nn.ReLU()
                else:
                    self.relu = nn.PReLU(num_parameters=out_channels)
            else:
                self.relu = None
        else:
            self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                                  dilation=dilation, groups=groups, bias=bias)
            self.bn = nn.BatchNorm1d(in_channels, eps=1e-5, momentum=0.01, affine=True) if bn else None
            if relu:
                if relu_type == 'relu':
                    self.relu = nn.ReLU()
                else:
                    self.relu = nn.PReLU(num_parameters=in_channels)
            else:
                self.relu = None

        self.drop = nn.Dropout(dropout_p) if dropout_p else None

    def forward(self, x):
        if self.is_cbr:
            x = self.conv(x)
            if self.bn is not None:
                x = self.bn(x)
            if self.relu is not None:
                x = self.relu(x)
            if self.drop is not None:
                x = self.drop(x)
        else:
            if self.bn is not None:
                x = self.bn(x)
            if self.relu is not None:
                x = self.relu(x)
            x = self.conv(x)
            if self.drop is not None:
                x = self.drop(x)
        return x


class DBasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, is_cbr, dropout_p, relu_type):
        super(DBasicBlock, self).__init__()
        self.cbr = BasicConv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=(kernel_size // 2) * dilation,
            is_cbr=is_cbr,
            dropout_p=dropout_p,
            relu_type=relu_type,
        )

    def forward(self, x):
        out = self.cbr(x)
        return torch.cat([x, out], 1)


class DenseBlock(nn.Module):
    def __init__(self, num_layer, in_channels, growth_rate, block, kernel_size, dilation, is_cbr, dropout_p, relu_type):
        super(DenseBlock, self).__init__()
        self.layer = self._make_layer(block, in_channels, growth_rate, num_layer, kernel_size, dilation, is_cbr,
                                      dropout_p, relu_type)

    def _make_layer(self, block, in_channels, growth_rate, num_layer, kernel_size, dilation, is_cbr, dropout_p,
                    relu_type):
        layers = []
        for i in range(num_layer):
            d = dilation ** (i + 1)
            layers.append(
                block(in_channels + i * growth_rate, growth_rate, kernel_size, d, is_cbr, dropout_p, relu_type))
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)


# =============================================================================
# 2. TD3Net 核心逻辑 (Multi-Dilated Dense Block & Blocks)
# =============================================================================

class Multi_Dilated_Dense_Block(nn.Module):
    def __init__(self, growth_rate, num_layers, kernel_size, is_cbr, dropout_p, relu_type):
        super().__init__()
        self.num_layers = num_layers
        self.growth_rate = growth_rate
        layers = []
        # 创建 L-1 个卷积层，dilation 指数增长
        for i in range(num_layers - 1):
            d = int(2 ** (i + 1))
            layers.append(BasicConv(
                in_channels=growth_rate,
                out_channels=growth_rate * (num_layers - i - 1),
                kernel_size=kernel_size,
                dilation=d,
                padding=(kernel_size // 2) * d,
                is_cbr=is_cbr,
                dropout_p=dropout_p,
                relu_type=relu_type,
            ))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        # 1. Split input into chunks based on growth rate
        lst = []
        for i in range(self.num_layers):
            lst.append(x[:, i * self.growth_rate:(i + 1) * self.growth_rate])

        # 2. Update logic: 级联累加，这是 TD3Net 消除盲区的核心算法
        def update(inp_, n):
            for j in range(self.num_layers - n - 1):
                lst[j + 1 + n] = lst[j + 1 + n] + inp_[:, j * self.growth_rate:(j + 1) * self.growth_rate]

        for i, layer in enumerate(self.layers):
            update(layer(lst[i]), i)

        out = torch.cat([*lst], dim=1)
        return out


class TD2Block(nn.Module):
    def __init__(self, in_ch, growth_rate, num_layers, out_block, block_comp, kernel_size, is_cbr, dropout_p, relu_type,
                 use_multi_dilation=True, use_bottle_layer=True):
        super().__init__()
        self.bc_ch = growth_rate * 4
        self.in_ch = in_ch
        self.growth_rate = growth_rate
        self.num_layers = num_layers
        self.use_multi_dilation = use_multi_dilation
        self.use_bottle_layer = use_bottle_layer

        # 1. Bottleneck Layer
        if use_bottle_layer and self.bc_ch < in_ch:
            self.bottle_layer = BasicConv(in_channels=in_ch, out_channels=self.bc_ch, kernel_size=1, is_cbr=is_cbr,
                                          dropout_p=dropout_p, relu_type=relu_type)
        else:
            self.bc_ch = in_ch

        # 2. Dense Block (Multi-Dilated or Standard)
        if use_multi_dilation:
            self.init_layer = BasicConv(
                in_channels=self.bc_ch,
                out_channels=growth_rate * num_layers,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                is_cbr=is_cbr,
                dropout_p=dropout_p,
                relu_type=relu_type,
            )
            self.MDDB = Multi_Dilated_Dense_Block(growth_rate=growth_rate, num_layers=num_layers,
                                                  kernel_size=kernel_size, is_cbr=is_cbr, dropout_p=dropout_p,
                                                  relu_type=relu_type)
            self.reduction_in_channels = growth_rate * num_layers
        else:
            self.init_layer = DBasicBlock(in_channels=self.bc_ch, out_channels=growth_rate, kernel_size=kernel_size,
                                          dilation=1, is_cbr=is_cbr, dropout_p=dropout_p, relu_type=relu_type)
            self.MDDB = DenseBlock(num_layer=num_layers - 1, in_channels=self.bc_ch + growth_rate,
                                   growth_rate=growth_rate, block=DBasicBlock, kernel_size=kernel_size, dilation=2,
                                   is_cbr=is_cbr, dropout_p=dropout_p, relu_type=relu_type)
            self.reduction_in_channels = self.bc_ch + growth_rate * num_layers

        # 3. Transition (Reduction) Layer
        self.block_reduction_layer = BasicConv(
            in_channels=self.reduction_in_channels,
            out_channels=int(growth_rate * out_block * block_comp),
            kernel_size=1,
            is_cbr=is_cbr,
            dropout_p=dropout_p,
            relu_type=relu_type,
        )

    def forward(self, x):
        out = x
        if self.use_bottle_layer and self.bc_ch < self.in_ch:
            out = self.bottle_layer(out)
        out = self.init_layer(out)
        out = self.MDDB(out)
        out = self.block_reduction_layer(out)
        return out


class TD3Block(nn.Module):
    def __init__(self, in_ch, growth_rate, num_layers, num_td2_blocks, out_block, block_comp, trans_comp_factor,
                 kernel_size, is_cbr, dropout_p, relu_type, use_multi_dilation=True, use_bottle_layer=True):
        super().__init__()
        self.num_td2_blocks = num_td2_blocks
        td2_block = []
        for i in range(num_td2_blocks):
            td2_block.append(TD2Block(
                in_ch=in_ch,
                growth_rate=growth_rate,
                num_layers=num_layers,
                out_block=out_block,
                block_comp=block_comp,
                kernel_size=kernel_size,
                is_cbr=is_cbr,
                dropout_p=dropout_p,
                relu_type=relu_type,
                use_multi_dilation=use_multi_dilation,
                use_bottle_layer=use_bottle_layer,
            ))
            in_ch += int(growth_rate * out_block * block_comp)

        self.td2_block = nn.ModuleList(td2_block)

        self.transition = BasicConv(
            in_channels=in_ch,
            out_channels=in_ch // trans_comp_factor,
            kernel_size=1,
            is_cbr=is_cbr,
            dropout_p=dropout_p,
            relu_type=relu_type,
        )
        self.transition_out = self.transition.out_ch

    def forward(self, x):
        out = x
        for i in range(self.num_td2_blocks):
            block_out = self.td2_block[i](out)
            out = torch.cat([out, block_out], dim=1)
        out = self.transition(out)
        return out


class TD3Net(nn.Module):
    def __init__(self, in_ch=512, growth_rate=[36, 36, 36, 36], num_layers=[5, 5, 5, 5],
                 num_td2_blocks=[10, 10, 10, 10], out_block=[5, 5, 5, 5], block_comp=[0.5, 0.5, 0.5, 0.5],
                 trans_comp_factor=[2, 2, 2, 1], kernel_size=3, is_cbr=True, dropout_p=0.2, relu_type='prelu',
                 use_td3_block=True, use_multi_dilation=True, use_bottle_layer=True):
        super().__init__()
        num_blocks = len(num_td2_blocks)
        blocks = []
        current_channels = in_ch

        for i in range(num_blocks):
            if use_td3_block:
                block = TD3Block(
                    in_ch=current_channels,
                    growth_rate=growth_rate[i],
                    num_layers=num_layers[i],
                    num_td2_blocks=num_td2_blocks[i],
                    out_block=out_block[i],
                    block_comp=block_comp[i],
                    trans_comp_factor=trans_comp_factor[i],
                    kernel_size=kernel_size,
                    is_cbr=is_cbr,
                    dropout_p=dropout_p,
                    relu_type=relu_type,
                    use_multi_dilation=use_multi_dilation,
                    use_bottle_layer=use_bottle_layer,
                )
                current_channels = block.transition_out
            else:
                # TD2 Block Stack Logic (fallback if needed)
                block_stack = []
                for _ in range(num_td2_blocks[i]):
                    block_stack.append(TD2Block(
                        in_ch=current_channels,
                        growth_rate=growth_rate[i],
                        num_layers=num_layers[i],
                        out_block=out_block[i],
                        block_comp=block_comp[i],
                        kernel_size=kernel_size,
                        is_cbr=is_cbr,
                        dropout_p=dropout_p,
                        relu_type=relu_type,
                        use_multi_dilation=use_multi_dilation,
                        use_bottle_layer=use_bottle_layer,
                    ))
                    current_channels = int(growth_rate[i] * out_block[i] * block_comp[i])
                block = nn.Sequential(*block_stack)

            blocks.append(block)

        self.net = nn.Sequential(*blocks)
        self.out_ch = current_channels

    def forward(self, x, lengths=None):
        out = self.net(x)
        # 兼容处理：如果没有长度信息，直接对时间维求平均
        if lengths is not None:
            # Masked Mean Pooling
            out_list = []
            for i in range(out.size(0)):
                length = lengths[i]
                # 防止 length=0 导致 NaN
                if length == 0: length = 1
                valid = out[i, :, :length]
                out_list.append(valid.mean(dim=1))
            out = torch.stack(out_list, dim=0)
        else:
            # Global Average Pooling over time (dim 2)
            out = torch.mean(out, dim=2)

        return out


# =============================================================================
# 3. 适配器 (Wrapper) - 桥接你的 config 和 TD3Net
# =============================================================================

class TD3NetBackend(nn.Module):
    """
    Wrapper class to bridge the dictionary config from main_mps.py
    to the arguments required by TD3Net class.
    """

    def __init__(self, input_size, num_classes, td3_options):
        super().__init__()

        # 1. 从 config 中解包单一数值参数
        B = td3_options.get('blocks', 4)
        N = td3_options.get('N', 10)
        L = td3_options.get('L', 5)
        k = td3_options.get('growth', 48)
        dropout = td3_options.get('dropout', 0.2)

        # 2. 将单值参数转换为 TD3Net 源码所需的列表格式
        # 例如: 48 -> [48, 48, 48, 48] (如果 B=4)
        growth_rate_list = [k] * B
        num_layers_list = [L] * B
        num_td2_blocks_list = [N] * B

        # 默认参数 (参考源代码/论文默认值)
        # out_block 和 block_comp 通常固定
        out_block_list = [5] * B
        block_comp_list = [0.5] * B

        # Transition Compression: 前 B-1 个 block 减半，最后一个保持
        trans_comp_factor_list = [2] * (B - 1) + [1]

        # 3. 实例化核心网络
        self.td3_net = TD3Net(
            in_ch=input_size,
            growth_rate=growth_rate_list,
            num_layers=num_layers_list,
            num_td2_blocks=num_td2_blocks_list,
            out_block=out_block_list,
            block_comp=block_comp_list,
            trans_comp_factor=trans_comp_factor_list,
            kernel_size=td3_options.get('kernel_size', 3),
            dropout_p=dropout,
            is_cbr=True,  # 你的 json 默认 prelu，这里用 True
            relu_type='prelu',
            use_td3_block=True,
            use_multi_dilation=True
        )

        # 4. 分类头
        self.classifier = nn.Linear(self.td3_net.out_ch, num_classes)

    def forward(self, x, lengths, B_batch):
        # Input x: (B, T, C)

        # 1. Transpose -> (B, C, T)
        x = x.transpose(1, 2)

        # 2. Backbone Forward (包含 Pooling)
        # TD3Net.forward 已经处理了 mean pooling
        x = self.td3_net(x, lengths)  # Output: (B, C_out)

        # 3. Classification
        x = self.classifier(x)  # (B, num_classes)
        return x