
import math
import torch.nn as nn
import pdb

from lipreading.models.swish import Swish


#FCB结构（简单融合）

class FCBParallelConvPaper(nn.Module):
    """
    更贴近论文的 FCB：
    - 三个并行卷积分支：3x3, 1x3, 3x1
    - 每个分支后都有 BN + ReLU
    - 三路输出按元素求和融合
    - 融合后再经过一个 3x3 Conv + BN 做进一步特征融合
    """
    def __init__(self, in_planes, out_planes, stride=1, relu_type='relu'):
        super(FCBParallelConvPaper, self).__init__()

        # --- 三个卷积分支 ---
        self.conv3x3 = nn.Conv2d(
            in_planes, out_planes,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn3x3 = nn.BatchNorm2d(out_planes)

        self.conv1x3 = nn.Conv2d(
            in_planes, out_planes,
            kernel_size=(1, 3), stride=stride, padding=(0, 1), bias=False
        )
        self.bn1x3 = nn.BatchNorm2d(out_planes)

        self.conv3x1 = nn.Conv2d(
            in_planes, out_planes,
            kernel_size=(3, 1), stride=stride, padding=(1, 0), bias=False
        )
        self.bn3x1 = nn.BatchNorm2d(out_planes)

        # 激活函数
        if relu_type == 'relu':
            self.act = nn.ReLU(inplace=True)
        elif relu_type == 'prelu':
            self.act = nn.PReLU(num_parameters=out_planes)
        elif relu_type == 'swish':
            self.act = Swish()
        else:
            self.act = nn.ReLU(inplace=True)

        # --- 融合后的 3x3 卷积（论文里的“简单 3×3 卷积融合特征”） ---
        self.fuse_conv = nn.Conv2d(
            out_planes, out_planes,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.fuse_bn = nn.BatchNorm2d(out_planes)

    def forward(self, x):
        # 三个分支分别卷积 + BN + 激活
        y3x3 = self.act(self.bn3x3(self.conv3x3(x)))
        y1x3 = self.act(self.bn1x3(self.conv1x3(x)))
        y3x1 = self.act(self.bn3x1(self.conv3x1(x)))

        # 按元素求和融合
        y = y3x3 + y1x3 + y3x1

        # 融合后的 3x3 卷积 + BN（可以视情况再接一个激活）
        y = self.fuse_bn(self.fuse_conv(y))
        return y


# #加权融合
# class FCBParallelConv(nn.Module):
#     """
#     并行多尺度卷积块 FCB：
#     - 一个 3x3 标准卷积分支
#     - 一个 1x3 非对称卷积分支（水平方向大一些）
#     - 一个 3x1 非对称卷积分支（垂直方向大一些）
#
#     三个分支并行，然后用可学习权重做加权融合，
#     作为原来单个 3x3 卷积的替代。
#     """
#     def __init__(self, in_planes, out_planes, stride=1):
#         super(FCBParallelConv, self).__init__()
#         # 标准 3x3 卷积分支
#         self.branch_3x3 = nn.Conv2d(
#             in_planes, out_planes,
#             kernel_size=3, stride=stride, padding=1, bias=False
#         )
#         # 水平方向 1x3 卷积分支
#         self.branch_1x3 = nn.Conv2d(
#             in_planes, out_planes,
#             kernel_size=(1, 3), stride=stride, padding=(0, 1), bias=False
#         )
#         # 垂直方向 3x1 卷积分支
#         self.branch_3x1 = nn.Conv2d(
#             in_planes, out_planes,
#             kernel_size=(3, 1), stride=stride, padding=(1, 0), bias=False
#         )
#
#         # 三个分支的可学习权重（标量）
#         self.w3x3 = nn.Parameter(torch.tensor(1.0))
#         self.w1x3 = nn.Parameter(torch.tensor(1.0))
#         self.w3x1 = nn.Parameter(torch.tensor(1.0))
#
#     def forward(self, x):
#         out_3x3 = self.branch_3x3(x)
#         out_1x3 = self.branch_1x3(x)
#         out_3x1 = self.branch_3x1(x)
#
#         # 使用可学习权重做加权和，而不是简单平均
#         weights = torch.stack([self.w3x3, self.w1x3, self.w3x1])   # (3,)
#         weights = torch.softmax(weights, dim=0)                     # 归一化到 0~1，且和为 1
#
#         out = (weights[0] * out_3x3
#                + weights[1] * out_1x3
#                + weights[2] * out_3x1)
#         return out
#

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)

# def conv3x3(in_planes, out_planes, stride=1):
#     """
#     这里直接用 FCBParallelConv 替代原来的单一 3x3 卷积。
#     接口保持不变：输入输出都是 (B, C, H, W)。
#     """
#     return FCBParallelConv(in_planes, out_planes, stride=stride)

def downsample_basic_block( inplanes, outplanes, stride ):
    return  nn.Sequential(
                nn.Conv2d(inplanes, outplanes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outplanes),
            )

def downsample_basic_block_v2( inplanes, outplanes, stride ):
    return  nn.Sequential(
                nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True, count_include_pad=False),
                nn.Conv2d(inplanes, outplanes, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(outplanes),
            )



class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, relu_type = 'prelu' ):
        super(BasicBlock, self).__init__()

        assert relu_type in ['relu','prelu', 'swish']

        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)

        # type of ReLU is an input option
        if relu_type == 'relu':
            self.relu1 = nn.ReLU(inplace=True)
            self.relu2 = nn.ReLU(inplace=True)
        elif relu_type == 'prelu':
            self.relu1 = nn.PReLU(num_parameters=planes)
            self.relu2 = nn.PReLU(num_parameters=planes)
        elif relu_type == 'swish':
            self.relu1 = Swish()
            self.relu2 = Swish()
        else:
            raise Exception('relu type not implemented')
        # --------

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu2(out)

        return out


class ResNet(nn.Module):

    def __init__(self, block, layers, num_classes=1000, relu_type = 'relu', gamma_zero = False, avg_pool_downsample = False):
        self.inplanes = 64
        self.relu_type = relu_type
        self.gamma_zero = gamma_zero
        self.downsample_block = downsample_basic_block_v2 if avg_pool_downsample else downsample_basic_block

        super(ResNet, self).__init__()
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # default init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
                #nn.init.ones_(m.weight)
                #nn.init.zeros_(m.bias)

        if self.gamma_zero:
            for m in self.modules():
                if isinstance(m, BasicBlock ):
                    m.bn2.weight.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):


        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = self.downsample_block( inplanes = self.inplanes,
                                                 outplanes = planes * block.expansion,
                                                 stride = stride )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, relu_type = self.relu_type))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, relu_type = self.relu_type))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x
