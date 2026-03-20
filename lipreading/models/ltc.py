# ltc.py
import torch
import torch.nn as nn
import numpy as np

# 假设您已安装 ncps 库: pip install ncps
try:
    from ncps.torch import CfC
    from ncps.wirings import AutoNCP
except ImportError:
    print("Warning: ncps library not found. Please install with 'pip install ncps'")


    # 创建一个占位符，以便代码结构能通过导入
    class CfC(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            print("Placeholder CfC used. Real CfC will require ncps library.")

        def forward(self, x, h_0=None):
            return x, None


    class AutoNCP:
        def __init__(self, *args, **kwargs): pass

        def get_units(self): return 1  # Mock value


# 模仿 model.py 中的 _average_batch 函数
def _average_batch(x, lengths, B):
    """在时间维上做“按长度平均，用在时序模块输出上”"""
    # x 形状: (N, L, C) -> (N, C, L)
    x = x.transpose(1, 2)
    return torch.stack([torch.mean(x[index][:, 0:i], 1) for index, i in enumerate(lengths)], 0)


class LTC(nn.Module):
    """
    使用 CfC (Closed-form Continuous-time) 单元的 LTC 模块。
    模仿 TCN 的接口，用于 Lipreading 模型的后端。
    """

    def __init__(self, input_size, hidden_dim, num_classes, ltc_options, dropout):
        super(LTC, self).__init__()

        # LTC 的参数量通常比 TCN 少得多，所以 hidden_dim 可以设置得较小
        ncp_units = ltc_options.get('ncp_units', 32)  # NCP 内部神经元数量
        ltc_layers = ltc_options.get('num_layers', 1)  # LTC 堆叠层数

        # 核心 LTC 单元
        # 使用 AutoNCP 自动配置神经回路，增强解释性
        wiring = AutoNCP(ncp_units, hidden_dim)

        # CfC 是 LTC 的一种快速、闭合形式的变体
        self.ltc_trunk = nn.Sequential(*[
            CfC(
                input_size if i == 0 else hidden_dim,  # 输入维度
                wiring,
                return_sequences=True,  # 必须为 True 才能输出序列
            ) for i in range(ltc_layers)
        ])

        self.ltc_output = nn.Linear(hidden_dim, num_classes)
        self.consensus_func = _average_batch
        self.has_aux_losses = False
        self.ltc_layers = ltc_layers

    def forward(self, x, lengths, B):
        # x shape: (B, T, F) -> LTC/RNN 喜欢这个形状

        # 1. 运行 LTC trunk
        h = x  # 初始输入
        for i in range(self.ltc_layers):
            # CfC 的 forward 返回 (序列输出, 最终状态)
            h, _ = self.ltc_trunk[i](h)

            # h shape: (B, T, hidden_dim)

        # 2. 共识函数 (时间平均)
        x = self.consensus_func(h, lengths, B)  # x shape: (B, hidden_dim)

        # 3. 分类头
        return self.ltc_output(x)