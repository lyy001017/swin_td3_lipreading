# import torch
# import torch.nn as nn
# import math
# import numpy as np
# from lipreading.models.resnet import ResNet, BasicBlock
# from lipreading.models.resnet1D import ResNet1D, BasicBlock1D
# from lipreading.models.shufflenetv2 import ShuffleNetV2
# from lipreading.models.tcn import MultibranchTemporalConvNet, TemporalConvNet
# from lipreading.models.densetcn import DenseTemporalConvNet
# from lipreading.models.ltc import LTC
# from lipreading.models.swish import Swish
# from lipreading.models.apam_transformer import APATBackend
#
# from lipreading.models.swin_transformer import SwinLipBackbone
# from lipreading.models.APAT_gemini import APAT
# """	输入 x（video 模式）：
# 	•	shape：(B, C, T, H, W)
# 	•	一般是：B=1（一段视频）、C=1（灰度）、T=帧数、H,W 是裁剪后的嘴部大小（通常 88x88 或 96x96，看你预处理）。
# 	•	lengths： list，长度为 B，是每个样本的有效时间步数。
# 	•	video 模式下 3D 卷积和 pool 在时间维度 stride=1，所以 Tnew == T，最简单可以传：lengths = [T] * B。
# 	输出：
# 	•	如果 extract_feats=False（你现在是默认）：
# 	•	走 self.tcn(x, lengths, B)：
# 	•	TCN 里面 _average_batch 会按 lengths 把时间维做平均：def _average_batch(x, lengths, B):
#     return torch.stack([torch.mean(x[index][:, 0:i], 1) for index, i in enumerate(lengths)], 0)
#
# 	结果 shape 变成 (B, hidden_dim)。
#
# 	•	再过一个 Linear：self.tcn_output，最终输出 logits shape：(B, num_classes)。
#
# 	•	所以：模型 forward 的返回就是分类 logits，你只要对这个 logits 做 argmax 或 softmax 就是预测。"""
#
# """	•	如果初始化 Lipreading 时传 extract_feats=True：
# 	•	forward 直接返回 (B, Tnew, feat_dim)，也就是时序特征，不会过 TCN 分类头；
# 	•	这种适合你想用它提特征，再自己接别的模型。
# 	•	如果 extract_feats=False（默认）：
# 	•	走 self.tcn，最终输出 (B, num_classes) logits，也就是你要的“预测结果”。"""
#
# # -- auxiliary functions
# def threeD_to_2D_tensor(x):
#     # 将 (B, C, T, H, W) 的 3D 卷积输出转换为 (B*T, C, H, W)
#     # 以便传入 2D 视觉主干（如 ResNet）进行特征提取
#     n_batch, n_channels, s_time, sx, sy = x.shape
#     x = x.transpose(1, 2) #(B, C, T, H, W)
#     return x.reshape(n_batch*s_time, n_channels, sx, sy) #(B*T, C, H, W)
#
#
# def _average_batch(x, lengths, B):
#     # TCN 后接的共识函数：在时间维度上对特征做平均，但只计算有效帧 (lengths)
#     """在时间维上做“按长度平均，用在TCN输出上”"""
#     return torch.stack( [torch.mean( x[index][:,0:i], 1 ) for index, i in enumerate(lengths)],0 )
#
#
# class MultiscaleMultibranchTCN(nn.Module):
#     '''多分支多尺度 TCN 的封装类'''
#     def __init__(self, input_size, num_channels, num_classes, tcn_options, dropout, relu_type, dwpw=False):
#         super(MultiscaleMultibranchTCN, self).__init__()
#
#         self.kernel_sizes = tcn_options['kernel_size']
#         self.num_kernels = len( self.kernel_sizes )
#
#         self.mb_ms_tcn = MultibranchTemporalConvNet(input_size, num_channels, tcn_options, dropout=dropout, relu_type=relu_type, dwpw=dwpw)
#         self.tcn_output = nn.Linear(num_channels[-1], num_classes)
#
#         self.consensus_func = _average_batch #使用平均共识函数
#
#     def forward(self, x, lengths, B):
#         # x shape: (N, L, C) -> transpose to (N, C, L) for Conv1d
#         xtrans = x.transpose(1, 2)
#         out = self.mb_ms_tcn(xtrans)  # 运行 TCN 主干
#         out = self.consensus_func(out, lengths, B)  # 共识：时间平均
#         return self.tcn_output(out)  # 分类输出
#
#
# class TCN(nn.Module):
#     """标准TCN封装类
#     """
#
#     def __init__(self, input_size, num_channels, num_classes, tcn_options, dropout, relu_type, dwpw=False):
#         super(TCN, self).__init__()
#         self.tcn_trunk = TemporalConvNet(input_size, num_channels, dropout=dropout, tcn_options=tcn_options, relu_type=relu_type, dwpw=dwpw)
#         self.tcn_output = nn.Linear(num_channels[-1], num_classes)
#
#         self.consensus_func = _average_batch
#
#         self.has_aux_losses = False
#
#     def forward(self, x, lengths, B):
#         # x shape: (N, L, C) -> transpose to (N, C, L) for Conv1d
#         x = self.tcn_trunk(x.transpose(1, 2)) # 运行 TCN 主干
#         x = self.consensus_func( x, lengths, B ) # 共识：时间平均
#         return self.tcn_output(x) # 分类输出
#
#
# class DenseTCN(nn.Module):
#     def __init__( self, block_config, growth_rate_set, input_size, reduced_size, num_classes,
#                   kernel_size_set, dilation_size_set,
#                   dropout, relu_type,
#                   squeeze_excitation=False,
#         ):
#         super(DenseTCN, self).__init__()
#
#         num_features = reduced_size + block_config[-1]*growth_rate_set[-1]
#         self.tcn_trunk = DenseTemporalConvNet( block_config, growth_rate_set, input_size, reduced_size,
#                                           kernel_size_set, dilation_size_set,
#                                           dropout=dropout, relu_type=relu_type,
#                                           squeeze_excitation=squeeze_excitation,
#                                           )
#         self.tcn_output = nn.Linear(num_features, num_classes)
#         self.consensus_func = _average_batch
#
#     def forward(self, x, lengths, B):
#         x = self.tcn_trunk(x.transpose(1, 2))
#         x = self.consensus_func( x, lengths, B )
#         return self.tcn_output(x)
#
#
# class Lipreading(nn.Module):
#     def __init__( self, modality='video', hidden_dim=256, backbone_type='resnet', num_classes=500,
#                   relu_type='prelu',apat_options={}, tcn_options={}, densetcn_options={}, width_mult=1.0,
#                   use_boundary=False, extract_feats=False,ltc_input_dim=64):
#         super(Lipreading, self).__init__()
#         self.extract_feats = extract_feats
#         self.backbone_type = backbone_type
#         self.modality = modality
#         self.use_boundary = use_boundary
#         self.ltc_input_dim = ltc_input_dim
#
#         if self.modality == 'audio':
#             self.frontend_nout = 1
#             self.backend_out = 512
#             self.trunk = ResNet1D(BasicBlock1D, [2, 2, 2, 2], relu_type=relu_type)
#         elif self.modality == 'video':
#             if self.backbone_type == 'resnet':
#                 self.frontend_nout = 64 #3D卷积前端的输出通道数
#                 self.backend_out = 512 #2D ResNet主干的输出特征维度 （高维特征）
#                 self.trunk = ResNet(BasicBlock, [2, 2, 2, 2], relu_type=relu_type)
#
#                 # ResNet 前端：标准 3D 卷积 + MaxPool
#                 # 原始代码的 3D 前端定义
#                 if relu_type == 'relu':
#                     frontend_relu = nn.ReLU(True)
#                 elif relu_type == 'prelu':
#                     frontend_relu = nn.PReLU(self.frontend_nout)
#                 elif relu_type == 'swish':
#                     frontend_relu = Swish()
#
#                 self.frontend3D = nn.Sequential(
#                     # 3D 卷积层：在时间维 (T) 步长为 1，空间维 (H, W) 步长为 2 (降采样)
#                     nn.Conv3d(1, self.frontend_nout, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3),
#                               bias=False),
#                     nn.BatchNorm3d(self.frontend_nout),
#                     frontend_relu,
#                     # 3D 池化层：在时间维 (T) 步长为 1，空间维 (H, W) 步长为 2 (降采样)
#                     nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)))
#
#
#
#
#
#
#             elif self.backbone_type == 'swin':
#                 # SwinLip 前端：按照论文 Table 1 进行修改
#                 # 3D Conv: Kernel 3x5x5, Stride 1x1x1, Padding (1,2,2)
#                 # No MaxPool
#                 self.frontend_nout = 24  # SwinLip 论文设定输出通道 24
#
#                 # SwinBackbone 输出维度: 256 (Stage 3 输出)
#                 # 注意：SwinLipBackbone 内部会进行 Patch Merging，最终输出通道是 256
#                 self.backend_out = 256
#
#                 self.trunk = SwinLipBackbone(
#                     input_size=88,  # 假设输入 crop 尺寸为 88x88
#                     in_chans=self.frontend_nout,
#                     embed_dim=64,  # Stage 1 dim
#                     depths=[2, 2, 6],  # Stage 1, 2, 3 layers
#                     num_heads=[2, 4, 8],
#                     window_size=[4, 4, 2]
#                 )
#
#                 if relu_type == 'relu':
#                     frontend_relu = nn.ReLU(True)
#                 elif relu_type == 'prelu':
#                     frontend_relu = nn.PReLU(self.frontend_nout)
#                 elif relu_type == 'swish':
#                     frontend_relu = Swish()
#
#                 # Swin 前端：去除 MaxPool，调整 Kernel 和 Stride
#                 self.frontend3D = nn.Sequential(
#                     nn.Conv3d(1, self.frontend_nout, kernel_size=(3, 5, 5), stride=(1, 1, 1), padding=(1, 2, 2),
#                               bias=False),
#                     nn.BatchNorm3d(self.frontend_nout),
#                     frontend_relu
#                     # 注意：此处移除了 MaxPool3d
#                 )
#
#             elif self.backbone_type == 'shufflenet':
#                 # ... (保持 Shufflenet 代码不变) ...
#                 assert width_mult in [0.5, 1.0, 1.5, 2.0], "Width multiplier not correct"
#                 shufflenet = ShuffleNetV2(input_size=96, width_mult=width_mult)
#                 self.trunk = nn.Sequential(shufflenet.features, shufflenet.conv_last, shufflenet.globalpool)
#                 self.frontend_nout = 24
#                 self.backend_out = 1024 if width_mult != 2.0 else 2048
#                 self.stage_out_channels = shufflenet.stage_out_channels[-1]
#
#                 if relu_type == 'relu':
#                     frontend_relu = nn.ReLU(True)
#                 elif relu_type == 'prelu':
#                     frontend_relu = nn.PReLU(self.frontend_nout)
#                 elif relu_type == 'swish':
#                     frontend_relu = Swish()
#
#                 self.frontend3D = nn.Sequential(
#                     nn.Conv3d(1, self.frontend_nout, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3), bias=False),
#                     nn.BatchNorm3d(self.frontend_nout),
#                     frontend_relu,
#                     nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)))
#
#             else:
#                 raise NotImplementedError
#
#         else:
#             raise NotImplementedError
#         if apat_options:
#             # 使用 APAT 作为时序后端
#             self.tcn = APAT(input_size=self.backend_out,
#                             num_classes=num_classes,
#                             apat_options=apat_options)
#
#         elif tcn_options:
#             backend_type = tcn_options.get("backend_type",'tcn')
#
#             if backend_type == 'tcn':
#                 tcn_class = TCN if len(tcn_options['kernel_size']) == 1 else MultiscaleMultibranchTCN
#                 self.tcn = tcn_class( input_size=self.backend_out,
#                                       num_channels=[hidden_dim*len(tcn_options['kernel_size'])*tcn_options['width_mult']]*tcn_options['num_layers'],
#                                       num_classes=num_classes,
#                                       tcn_options=tcn_options,
#                                       dropout=tcn_options['dropout'],
#                                       relu_type=relu_type,
#                                       dwpw=tcn_options['dwpw'],
#                                     )
#             if backend_type == 'ltc' and self.backend_out > self.ltc_input_dim:
#                 self.ltc_projection = nn.Sequential(
#                     nn.Linear(self.backend_out, self.ltc_input_dim),
#                     nn.ReLU(inplace=True)  # 可以选择 ReLU 或 PReLU
#                 )
#                 # 调整输入到 LTC 的维度
#                 self.ltc_feed_dim = self.ltc_input_dim
#             else:
#                 self.ltc_projection = nn.Identity() #identity通透传输，不改变维度
#                 self.ltc_feed_dim = self.backend_out
#
#                 # 2. 修改 LTC 模块的输入维度
#             if backend_type == 'ltc':
#                 self.tcn = LTC(
#                     input_size=self.ltc_feed_dim,  # <<< 将输入维度修改为投影后的维度
#                     hidden_dim=hidden_dim,
#                     num_classes=num_classes,
#                     ltc_options=tcn_options,
#                     dropout=tcn_options.get('dropout', 0.1),
#                 )
#             # elif backend_type == 'ltc':  # <<< 新增的 LTC/CfC 逻辑
#             #     self.tcn = LTC(
#             #         input_size=self.backend_out,
#             #         hidden_dim=hidden_dim,  # 可以和TCN使用同样的 hidden_dim 作为输出维度
#             #         num_classes=num_classes,
#             #         ltc_options=tcn_options,  # 使用 tcn_options 传递 LTC 参数
#             #         dropout=tcn_options.get('dropout', 0.1),
#             #     )
#
#             elif backend_type == 'apat':
#
#                 # 使用 APAM + Transformer 后端
#                 d_model = tcn_options.get('d_model', self.backend_out)
#                 nhead = tcn_options.get('nhead', 4)
#                 num_layers = tcn_options.get('num_layers', 3)
#                 dim_feedforward = tcn_options.get('dim_feedforward', 1024)
#                 dropout = tcn_options.get('dropout', 0.1)
#                 input_size = self.backend_out if not self.use_boundary else self.backend_out + 1
#                 self.tcn = APATBackend(
#                     input_size=input_size,
#                     num_classes=num_classes,
#                     d_model=d_model,
#                     nhead=nhead,
#                     num_layers=num_layers,
#                     dim_feedforward=dim_feedforward,
#                     dropout=dropout,
#                     relu_type=relu_type,
#                 )
#             else:
#                 raise ValueError(f"Unknown backend_type: {backend_type}")
#
#         elif densetcn_options:
#             self.tcn =  DenseTCN( block_config=densetcn_options['block_config'],
#                                   growth_rate_set=densetcn_options['growth_rate_set'],
#                                   input_size=self.backend_out if not self.use_boundary else self.backend_out+1,
#                                   reduced_size=densetcn_options['reduced_size'],
#                                   num_classes=num_classes,
#                                   kernel_size_set=densetcn_options['kernel_size_set'],
#                                   dilation_size_set=densetcn_options['dilation_size_set'],
#                                   dropout=densetcn_options['dropout'],
#                                   relu_type=relu_type,
#                                   squeeze_excitation=densetcn_options['squeeze_excitation'],
#                                 )
#         else:
#             raise NotImplementedError
#
#         # -- initialize
#         self._initialize_weights_randomly()
#
#     #gemini
#     def forward(self, x, lengths, boundaries=None):
#         if self.modality == 'video':
#             B, C, T, H, W = x.size()
#             x = self.frontend3D(x)  # Output: B, C_frontend, T, H', W'
#
#             if self.backbone_type == 'swin':
#                 # SwinBackbone 期望输入 (B*T, C, H, W)
#                 Tnew = x.shape[2]
#                 x = threeD_to_2D_tensor(x)  # (B*T, C, H, W)
#                 x = self.trunk(x)  # Output: (B*T, C_backend)
#                 # Reshape back to (B, C, T) for TCN/APAT compatibility
#                 x = x.view(B, Tnew, x.size(1)).transpose(1, 2)  # (B, C, T)
#
#             else:
#                 # ResNet / ShuffleNet Logic
#                 Tnew = x.shape[2]
#                 x = threeD_to_2D_tensor(x)
#                 x = self.trunk(x)
#                 if self.backbone_type == 'shufflenet':
#                     x = x.view(-1, self.stage_out_channels)
#                 x = x.view(B, Tnew, x.size(1)).transpose(1, 2)  # (B, C, T)
#
#         elif self.modality == 'audio':
#             B, C, T = x.size()
#             x = self.trunk(x)
#             x = x.transpose(1, 2)
#             lengths = [_ // 640 for _ in lengths]
#
#         # -- duration
#         if self.use_boundary:
#             x = torch.cat([x, boundaries], dim=1)  # dim=1 is Channel dim in (B, C, T)
#
#         return x if self.extract_feats else self.tcn(x, lengths, B)
#
#     #原版
#     # def forward(self, x, lengths, boundaries=None):
#     #     if self.modality == 'video':
#     #         B, C, T, H, W = x.size()
#     #         x = self.frontend3D(x) #3D卷积前端（B，C2，Tnew，H'，W'）
#     #         Tnew = x.shape[2]    # 获取Tnew
#     #         x = threeD_to_2D_tensor( x ) #转化为（B*Tnew，C2，H'，W'）
#     #         x = self.trunk(x) #2D主干ResNet （B*Tnew，Feature_dim）
#     #
#     #         if self.backbone_type == 'shufflenet':
#     #             x = x.view(-1, self.stage_out_channels)
#     #         x = x.view(B, Tnew, x.size(1)) #转换为时序特征（B，Tnew，Feature_dim=512)
#     #     elif self.modality == 'audio':
#     #         B, C, T = x.size()
#     #         x = self.trunk(x)
#     #         x = x.transpose(1, 2)
#     #         lengths = [_//640 for _ in lengths]
#     #
#     #
#     #     # -- duration：拼接边界信息
#     #     if self.use_boundary:
#     #         x = torch.cat([x, boundaries], dim=-1) #在特征维度拼接
#     #
#     #     x = self.ltc_projection(x)
#     #
#     #     #返回特征或通过时序模块进行分类
#     #     return x if self.extract_feats else self.tcn(x, lengths, B)
#
#
#     def _initialize_weights_randomly(self):
#
#         use_sqrt = True
#
#         if use_sqrt:
#             def f(n):
#                 return math.sqrt( 2.0/float(n) )
#         else:
#             def f(n):
#                 return 2.0/float(n)
#
#         for m in self.modules():
#             if isinstance(m, nn.Conv3d) or isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
#                 n = np.prod( m.kernel_size ) * m.out_channels
#                 m.weight.data.normal_(0, f(n))
#                 if m.bias is not None:
#                     m.bias.data.zero_()
#
#             elif isinstance(m, nn.BatchNorm3d) or isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
#                 m.weight.data.fill_(1)
#                 m.bias.data.zero_()
#
#             elif isinstance(m, nn.Linear):
#                 n = float(m.weight.data[0].nelement())
#                 m.weight.data = m.weight.data.normal_(0, f(n))


import torch
import torch.nn as nn
import math
import numpy as np
from lipreading.models.resnet import ResNet, BasicBlock
from lipreading.models.resnet1D import ResNet1D, BasicBlock1D
from lipreading.models.shufflenetv2 import ShuffleNetV2
from lipreading.models.tcn import MultibranchTemporalConvNet, TemporalConvNet
from lipreading.models.densetcn import DenseTemporalConvNet
from lipreading.models.ltc import LTC
from lipreading.models.swish import Swish
# 假设 APATBackend 是为了兼容旧代码，这里我们主要用 APAT_gemini
from lipreading.models.apam_transformer import APATBackend

from lipreading.models.swin_transformer import SwinLipBackbone
from lipreading.models.APAT_gemini import APAT
from lipreading.models.TD3_gpt import TD3NetBackend
from lipreading.models.TD3_gemini import TD3Net


# -- auxiliary functions
def threeD_to_2D_tensor(x):
    n_batch, n_channels, s_time, sx, sy = x.shape
    x = x.transpose(1, 2)
    return x.reshape(n_batch * s_time, n_channels, sx, sy)


def _average_batch(x, lengths, B):
    return torch.stack([torch.mean(x[index][:, 0:i], 1) for index, i in enumerate(lengths)], 0)


class MultiscaleMultibranchTCN(nn.Module):
    def __init__(self, input_size, num_channels, num_classes, tcn_options, dropout, relu_type, dwpw=False):
        super(MultiscaleMultibranchTCN, self).__init__()

        self.kernel_sizes = tcn_options['kernel_size']
        self.num_kernels = len(self.kernel_sizes)

        self.mb_ms_tcn = MultibranchTemporalConvNet(input_size, num_channels, tcn_options, dropout=dropout,
                                                    relu_type=relu_type, dwpw=dwpw)
        self.tcn_output = nn.Linear(num_channels[-1], num_classes)

        self.consensus_func = _average_batch

    def forward(self, x, lengths, B):
        # x input: (B, T, C)
        # Transpose to (B, C, T) for Conv1d inside mb_ms_tcn
        xtrans = x.transpose(1, 2)
        out = self.mb_ms_tcn(xtrans)
        out = self.consensus_func(out, lengths, B)
        return self.tcn_output(out)


class TCN(nn.Module):
    def __init__(self, input_size, num_channels, num_classes, tcn_options, dropout, relu_type, dwpw=False):
        super(TCN, self).__init__()
        self.tcn_trunk = TemporalConvNet(input_size, num_channels, dropout=dropout, tcn_options=tcn_options,
                                         relu_type=relu_type, dwpw=dwpw)
        self.tcn_output = nn.Linear(num_channels[-1], num_classes)

        self.consensus_func = _average_batch
        self.has_aux_losses = False

    def forward(self, x, lengths, B):
        # x input: (B, T, C)
        # Transpose to (B, C, T) for Conv1d
        x = self.tcn_trunk(x.transpose(1, 2))
        x = self.consensus_func(x, lengths, B)
        return self.tcn_output(x)


class DenseTCN(nn.Module):
    def __init__(self, block_config, growth_rate_set, input_size, reduced_size, num_classes,
                 kernel_size_set, dilation_size_set,
                 dropout, relu_type,
                 squeeze_excitation=False,
                 ):
        super(DenseTCN, self).__init__()

        num_features = reduced_size + block_config[-1] * growth_rate_set[-1]
        self.tcn_trunk = DenseTemporalConvNet(block_config, growth_rate_set, input_size, reduced_size,
                                              kernel_size_set, dilation_size_set,
                                              dropout=dropout, relu_type=relu_type,
                                              squeeze_excitation=squeeze_excitation,
                                              )
        self.tcn_output = nn.Linear(num_features, num_classes)
        self.consensus_func = _average_batch

    def forward(self, x, lengths, B):
        # DenseTCN 也期望 (B, C, T) 进行卷积，所以这里需要转置
        # x input: (B, T, C)
        x = self.tcn_trunk(x.transpose(1, 2))
        x = self.consensus_func(x, lengths, B)
        return self.tcn_output(x)


class Lipreading(nn.Module):
    def __init__(self, modality='video', hidden_dim=256, backbone_type='swin', num_classes=500,
                 relu_type='prelu', apat_options={}, tcn_options={}, densetcn_options={}, TD3_options={},
                 TD3_g_options={}, width_mult=1.0,
                 use_boundary=False, extract_feats=False, ltc_input_dim=64):
        super(Lipreading, self).__init__()
        self.extract_feats = extract_feats
        self.backbone_type = backbone_type
        self.modality = modality
        self.use_boundary = use_boundary
        self.ltc_input_dim = ltc_input_dim

        # 默认不使用投影层，仅在 LTC 需要时覆盖
        self.ltc_projection = nn.Identity()

        if self.modality == 'audio':
            self.frontend_nout = 1
            self.backend_out = 512
            self.trunk = ResNet1D(BasicBlock1D, [2, 2, 2, 2], relu_type=relu_type)
        elif self.modality == 'video':
            if self.backbone_type == 'resnet':
                self.frontend_nout = 64
                self.backend_out = 512
                self.trunk = ResNet(BasicBlock, [2, 2, 2, 2], relu_type=relu_type)

                if relu_type == 'relu':
                    frontend_relu = nn.ReLU(True)
                elif relu_type == 'prelu':
                    frontend_relu = nn.PReLU(self.frontend_nout)
                elif relu_type == 'swish':
                    frontend_relu = Swish()

                self.frontend3D = nn.Sequential(
                    nn.Conv3d(1, self.frontend_nout, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3),
                              bias=False),
                    nn.BatchNorm3d(self.frontend_nout),
                    frontend_relu,
                    nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)))

            elif self.backbone_type == 'swin':
                self.frontend_nout = 24
                self.backend_out = 512  # Swin 的输出通常是 512 (取决于 config)

                self.trunk = SwinLipBackbone(
                    input_size=88,
                    in_chans=self.frontend_nout,
                    embed_dim=64,
                    depths=[2, 2, 6],
                    num_heads=[2, 4, 8],
                    window_size=[4, 4, 2]
                )

                if relu_type == 'relu':
                    frontend_relu = nn.ReLU(True)
                elif relu_type == 'prelu':
                    frontend_relu = nn.PReLU(self.frontend_nout)
                elif relu_type == 'swish':
                    frontend_relu = Swish()

                self.frontend3D = nn.Sequential(
                    nn.Conv3d(1, self.frontend_nout, kernel_size=(3, 5, 5), stride=(1, 1, 1), padding=(1, 2, 2),
                              bias=False),
                    nn.BatchNorm3d(self.frontend_nout),
                    frontend_relu
                    # SwinLip 去除了 MaxPool
                )

            elif self.backbone_type == 'shufflenet':
                assert width_mult in [0.5, 1.0, 1.5, 2.0], "Width multiplier not correct"
                shufflenet = ShuffleNetV2(input_size=96, width_mult=width_mult)
                self.trunk = nn.Sequential(shufflenet.features, shufflenet.conv_last, shufflenet.globalpool)
                self.frontend_nout = 24
                self.backend_out = 1024 if width_mult != 2.0 else 2048
                self.stage_out_channels = shufflenet.stage_out_channels[-1]

                if relu_type == 'relu':
                    frontend_relu = nn.ReLU(True)
                elif relu_type == 'prelu':
                    frontend_relu = nn.PReLU(self.frontend_nout)
                elif relu_type == 'swish':
                    frontend_relu = Swish()

                self.frontend3D = nn.Sequential(
                    nn.Conv3d(1, self.frontend_nout, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3),
                              bias=False),
                    nn.BatchNorm3d(self.frontend_nout),
                    frontend_relu,
                    nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)))
            else:
                raise NotImplementedError
        else:
            raise NotImplementedError

        # --- 时序后端选择逻辑 ---
        # 如果使用了 boundary，输入维度 +1
        tcn_input_size = self.backend_out + 1 if self.use_boundary else self.backend_out

        if apat_options:
            # 优先检查 APAT 参数
            self.tcn = APAT(input_size=tcn_input_size,
                            num_classes=num_classes,
                            apat_options=apat_options)

        elif densetcn_options:
            self.tcn = DenseTCN(block_config=densetcn_options['block_config'],
                                growth_rate_set=densetcn_options['growth_rate_set'],
                                input_size=tcn_input_size,
                                reduced_size=densetcn_options['reduced_size'],
                                num_classes=num_classes,
                                kernel_size_set=densetcn_options['kernel_size_set'],
                                dilation_size_set=densetcn_options['dilation_size_set'],
                                dropout=densetcn_options['dropout'],
                                relu_type=relu_type,
                                squeeze_excitation=densetcn_options['squeeze_excitation'],
                                )
        elif TD3_options:
            self.tcn = TD3NetBackend(input_size=tcn_input_size,
                                     num_classes=num_classes,
                                     td3_options=TD3_options)
        elif TD3_g_options:
            self.tcn = TD3Net(input_size=tcn_input_size,
                              num_classes=num_classes,
                              **TD3_g_options
                              )

        elif tcn_options:
            backend_type = tcn_options.get("backend_type", 'td3net')

            if backend_type == 'tcn':
                tcn_class = TCN if len(tcn_options['kernel_size']) == 1 else MultiscaleMultibranchTCN
                self.tcn = tcn_class(input_size=self.backend_out,  # 注意：标准 TCN 封装类里好像没自动处理 boundary，这里假设 tcn 类自己没变
                                     num_channels=[hidden_dim * len(tcn_options['kernel_size']) * tcn_options[
                                         'width_mult']] * tcn_options['num_layers'],
                                     num_classes=num_classes,
                                     tcn_options=tcn_options,
                                     dropout=tcn_options['dropout'],
                                     relu_type=relu_type,
                                     dwpw=tcn_options['dwpw'],
                                     )

            elif backend_type == 'ltc':
                # LTC 投影层逻辑
                if self.backend_out > self.ltc_input_dim:
                    self.ltc_projection = nn.Sequential(
                        nn.Linear(self.backend_out, self.ltc_input_dim),
                        nn.ReLU(inplace=True)
                    )
                    ltc_feed_dim = self.ltc_input_dim
                else:
                    self.ltc_projection = nn.Identity()
                    ltc_feed_dim = self.backend_out

                # 如果有 boundary，LTC 的输入维度也要加 1
                if self.use_boundary:
                    ltc_feed_dim += 1

                self.tcn = LTC(
                    input_size=ltc_feed_dim,
                    hidden_dim=hidden_dim,
                    num_classes=num_classes,
                    ltc_options=tcn_options,
                    dropout=tcn_options.get('dropout', 0.1),
                )

            elif backend_type == 'apat':
                # 兼容旧配置的 APAT 调用
                d_model = tcn_options.get('d_model', self.backend_out)
                nhead = tcn_options.get('nhead', 4)
                num_layers = tcn_options.get('num_layers', 3)
                dim_feedforward = tcn_options.get('dim_feedforward', 1024)
                dropout = tcn_options.get('dropout', 0.1)

                self.tcn = APATBackend(
                    input_size=tcn_input_size,
                    num_classes=num_classes,
                    d_model=d_model,
                    nhead=nhead,
                    num_layers=num_layers,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    relu_type=relu_type,
                )

            # elif backend_type == 'td3net':
            #     self.tcn = TD3NetBackend(
            #         input_size= tcn_input_size,
            #         num_classes=num_classes,
            #         td3_options= tcn_options
            #     )
            else:
                raise ValueError(f"Unknown backend_type: {backend_type}")
        else:
            raise NotImplementedError

        # -- initialize
        self._initialize_weights_randomly()

    def forward(self, x, lengths, boundaries=None):
        if self.modality == 'video':
            B, C, T, H, W = x.size()
            x = self.frontend3D(x)  # Output: (B, C_frontend, T, H', W')

            if self.backbone_type == 'swin':
                # SwinBackbone 期望输入 (B*T, C, H, W)
                Tnew = x.shape[2]
                x = threeD_to_2D_tensor(x)  # (B*T, C, H, W)
                x = self.trunk(x, Tnew)  # Output: (B*T, C_backend)

                # [关键修正]
                # 这里必须还原为 (B, T, C)，而不是 (B, C, T)
                # 因为 TCN 包装类第一步就是 transpose(1, 2)，如果这里提前转置，进去就反了。
                # APAT 也期望 (B, T, C)。
                x = x.view(B, Tnew, x.size(1))  # (B, T, C)

            else:
                # ResNet / ShuffleNet Logic
                Tnew = x.shape[2]
                x = threeD_to_2D_tensor(x)
                x = self.trunk(x)
                if self.backbone_type == 'shufflenet':
                    x = x.view(-1, self.stage_out_channels)

                # [关键修正] 同上，保持 (B, T, C)
                x = x.view(B, Tnew, x.size(1))  # (B, T, C)

        elif self.modality == 'audio':
            B, C, T = x.size()
            x = self.trunk(x)
            x = x.transpose(1, 2)  # ResNet1D 输出可能是 (B, C, T)，这里转成了 (B, T, C)
            lengths = [_ // 640 for _ in lengths]

        # -- 投影层 (仅对 LTC 生效，其他时候是 Identity)
        x = self.ltc_projection(x)

        # -- duration: 拼接边界信息
        if self.use_boundary:
            # x 现在是 (B, T, C)，所以在 dim=-1 (特征维度) 拼接
            x = torch.cat([x, boundaries], dim=-1)

        # 返回特征或通过时序模块进行分类
        # 此时 x 的形状统一为 (B, T, C)
        return x if self.extract_feats else self.tcn(x, lengths, B)

    def _initialize_weights_randomly(self):
        use_sqrt = True
        if use_sqrt:
            def f(n):
                return math.sqrt(2.0 / float(n))
        else:
            def f(n):
                return 2.0 / float(n)

        for m in self.modules():
            if isinstance(m, nn.Conv3d) or isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                n = np.prod(m.kernel_size) * m.out_channels
                m.weight.data.normal_(0, f(n))
                if m.bias is not None:
                    m.bias.data.zero_()

            elif isinstance(m, nn.BatchNorm3d) or isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

            elif isinstance(m, nn.Linear):
                n = float(m.weight.data[0].nelement())
                m.weight.data = m.weight.data.normal_(0, f(n))