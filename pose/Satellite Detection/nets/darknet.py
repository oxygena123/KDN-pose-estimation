import torch
from torch import nn

#SiLU (Sigmoid Linear Unit) 是一个激活函数，它使用 x * torch.sigmoid(x) 作为公式。这是一个静态方法，可以直接用作激活层。
class SiLU(nn.Module):
    @staticmethod
    def forward(x):
        return x * torch.sigmoid(x)

#根据提供的名称返回不同的激活函数模块，例如 silu、relu 或 lrelu (LeakyReLU)
def get_activation(name="silu", inplace=True):
    if name == "silu":
        module = SiLU()
    elif name == "relu":
        module = nn.ReLU(inplace=inplace)
    elif name == "lrelu":
        module = nn.LeakyReLU(0.1, inplace=inplace)
    else:
        raise AttributeError("Unsupported act type: {}".format(name))
    return module

#Focus 类用于合并四个相邻的图像块（通过对输入张量的维度进行操作）并通过卷积层处理它们。这通常用于在模型的起始阶段整合空间信息。
class Focus(nn.Module):
    def __init__(self, in_channels, out_channels, ksize=1, stride=1, act="silu"):
        super().__init__()
        self.conv = BaseConv(in_channels * 4, out_channels, ksize, stride, act=act)

    def forward(self, x):
        patch_top_left  = x[...,  ::2,  ::2]
        patch_bot_left  = x[..., 1::2,  ::2]
        patch_top_right = x[..., ::2, 1::2]
        patch_bot_right = x[..., 1::2, 1::2]
        x = torch.cat((patch_top_left, patch_bot_left, patch_top_right, patch_bot_right,), dim=1,)
        return self.conv(x)

#BaseConv 是一个基础的卷积块，包含卷积层、批量归一化和激活函数。它支持普通卷积和深度可分离卷积。
class BaseConv(nn.Module):
    def __init__(self, in_channels, out_channels, ksize, stride, groups=1, bias=False, act="silu"):
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=ksize, stride=stride, padding=pad, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.03)
        self.act = get_activation(act, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))

#DWConv 类实现了深度可分离卷积，首先使用深度卷折（dconv），然后是逐点卷积（pconv）。
#深度可分离卷积:一深度可分离卷积种减少模型计算量和参数数量的技术，通常用于提高模型的效率
#kernel_sizes：一个元组，包含用于池化层的不同大小的内核尺寸
class DWConv(nn.Module):
    def __init__(self, in_channels, out_channels, ksize, stride=1, act="silu"):
        super().__init__()
        #深度卷积：in_channels 和 out_channels 相等，groups 参数设置为 in_channels，表示每个输入通道独立卷积
        self.dconv = BaseConv(in_channels, in_channels, ksize=ksize, stride=stride, groups=in_channels, act=act,)
        #逐点卷积：in_channels 等于深度卷积的输出通道数，out_channels 为所需的输出通道数，卷积核大小为 1
        self.pconv = BaseConv(in_channels, out_channels, ksize=1, stride=1, groups=1, act=act)

    def forward(self, x):
        x = self.dconv(x)
        return self.pconv(x)

#SPPBottleneck 类实现了一个带有不同大小的池化窗口的 Spatial Pyramid Pooling 模块，用于提取多尺度的特征。
class SPPBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes=(5, 9, 13), activation="silu"):
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=activation)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes])
        conv2_channels = hidden_channels * (len(kernel_sizes) + 1)
        self.conv2 = BaseConv(conv2_channels, out_channels, 1, stride=1, act=activation)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.cat([x] + [m(x) for m in self.m], dim=1)
        x = self.conv2(x)
        return x

#定义了一个残差连接的标准瓶颈结构，它包含两个卷积层和一个可选的残差连接
class Bottleneck(nn.Module):
    # Standard bottleneck
    def __init__(self, in_channels, out_channels, shortcut=True, expansion=0.5, depthwise=False, act="silu",):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        Conv = DWConv if depthwise else BaseConv

        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)

        self.conv2 = Conv(hidden_channels, out_channels, 3, stride=1, act=act)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        if self.use_add:
            y = y + x
        return y

# CSPLayer 类实现了 Cross Stage Partial Network (CSPNet) 层，它通过多个瓶颈模块来处理特征，并在最后合并特征。
# 通常用于卷积神经网络中以提高特征提取的效率
# CSPNet 通过引入跨阶段连接和部分网络结构来减少计算量并防止过拟合
class CSPLayer(nn.Module):
    def __init__(self, in_channels, out_channels, n=1, shortcut=True, expansion=0.5, depthwise=False, act="silu",):
        # ch_in, ch_out, number, shortcut, groups, expansion
        super().__init__()

        #计算隐藏层通道数 hidden_channels 为 out_channels 的 expansion 倍
        hidden_channels = int(out_channels * expansion)

        #self.conv1 和 self.conv2 是两个独立的卷积层，用于跨阶段连接
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)

        self.conv2 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)

        #self.conv3 是一个卷积层，用于最终的特征整合。
        self.conv3 = BaseConv(2 * hidden_channels, out_channels, 1, stride=1, act=act)

        #创建一个包含 n 个 Bottleneck 模块的列表 module_list，这些模块将被应用于 self.conv1 的输出
        module_list = [Bottleneck(hidden_channels, hidden_channels, shortcut, 1.0, depthwise, act=act) for _ in range(n)]
        #self.m 是一个 nn.Sequential 模块，包含 module_list 中的所有瓶颈模块。
        self.m = nn.Sequential(*module_list)

    def forward(self, x):
        x_1 = self.conv1(x)

        x_2 = self.conv2(x)

        x_1 = self.m(x_1)

        #将 x_1 和 x_2 沿通道维度拼接，形成一个新的特征图 x
        x = torch.cat((x_1, x_2), dim=1)

        return self.conv3(x)

# Darknet 是 YOLO（You Only Look Once）算法的底层网络
# 构建了一个深度网络，使用 CSPNet 层作为其构建块。它输出多个特征图，这些特征图可以用于 YOLO 模型的不同阶段
class CSPDarknet(nn.Module):
    # dep_mul: 深度乘数，用于控制网络深度。
    # wid_mul: 宽度乘数，用于控制网络宽度。
    # out_features: 一个元组，指定网络中哪些层的输出将被保留。
    # depthwise: 一个布尔值，决定是否使用深度可分离卷积。
    # act: 默认激活函数的名称，这里是 "silu"。
    def __init__(self, dep_mul, wid_mul, out_features=("dark3", "dark4", "dark5"), depthwise=False, act="silu",):
        super().__init__()
        assert out_features, "please provide output features of Darknet"
        self.out_features = out_features
        Conv = DWConv if depthwise else BaseConv

        base_channels = int(wid_mul * 64)  # 64
        base_depth = max(round(dep_mul * 3), 1)  # 3

        #初始化特征
        self.stem = Focus(3, base_channels, ksize=3, act=act)

        #每个层都是由一个卷积层和一个 CSPLayer 组成的序列
        self.dark2 = nn.Sequential(
            Conv(base_channels, base_channels * 2, 3, 2, act=act),
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth, depthwise=depthwise, act=act),
        )

        self.dark3 = nn.Sequential(
            Conv(base_channels * 2, base_channels * 4, 3, 2, act=act),
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3, depthwise=depthwise, act=act),
        )

        self.dark4 = nn.Sequential(
            Conv(base_channels * 4, base_channels * 8, 3, 2, act=act),
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3, depthwise=depthwise, act=act),
        )
        #dark5多一个 SPPBottleneck 层，用于捕获不同尺度的特征
        self.dark5 = nn.Sequential(
            Conv(base_channels * 8, base_channels * 16, 3, 2, act=act),
            SPPBottleneck(base_channels * 16, base_channels * 16, activation=act),
            CSPLayer(base_channels * 16, base_channels * 16, n=base_depth, shortcut=False, depthwise=depthwise, act=act),
        )

    def forward(self, x):
        #按顺序通过 stem 和每个 dark 层进行前向传播。
        outputs = {}
        x = self.stem(x)
        outputs["stem"] = x
        x = self.dark2(x)
        outputs["dark2"] = x

        x = self.dark3(x)
        outputs["dark3"] = x

        x = self.dark4(x)
        outputs["dark4"] = x

        x = self.dark5(x)
        outputs["dark5"] = x
        return {k: v for k, v in outputs.items() if k in self.out_features}


if __name__ == '__main__':
    print(CSPDarknet(1, 1))