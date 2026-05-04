#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

#实现了一个用于目标检测的 YOLO 模型，它通过特征金字塔网络提取多尺度的特征，并使用独立的检测头对不同尺度的特征图进行分类和定位预测

import torch
import torch.nn as nn

from .darknet import BaseConv, CSPDarknet, CSPLayer, DWConv

#YOLOXHead 类构建了 YOLO 模型的检测头，负责对特征图进行分类和回归（定位）。
class YOLOXHead(nn.Module):
    #__init__ 方法初始化分类和回归卷积层，以及对应的预测层。
    def __init__(self, num_classes, width=1.0, in_channels=[256, 512, 1024], act="silu", depthwise=False, ):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv    #BaseConv 和 DWConv 是自定义的卷积模块，分别用于普通卷积和深度可分离卷积

        # cls_convs处理分类任务
        # reg_convs处理回归任务
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()

        #stems用于特征图的预处理模块，通常是一个 1x1 卷积
        for i in range(len(in_channels)):
            self.stems.append(
                BaseConv(in_channels=int(in_channels[i] * width), out_channels=int(256 * width), ksize=1, stride=1,
                         act=act))
            self.cls_convs.append(nn.Sequential(*[
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act),
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act),
            ]))
            self.cls_preds.append(
                nn.Conv2d(in_channels=int(256 * width), out_channels=num_classes, kernel_size=1, stride=1, padding=0)
            )

            self.reg_convs.append(nn.Sequential(*[
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act),
                Conv(in_channels=int(256 * width), out_channels=int(256 * width), ksize=3, stride=1, act=act)
            ]))
            self.reg_preds.append(
                nn.Conv2d(in_channels=int(256 * width), out_channels=4, kernel_size=1, stride=1, padding=0)
            )
            self.obj_preds.append(
                nn.Conv2d(in_channels=int(256 * width), out_channels=1, kernel_size=1, stride=1, padding=0)
            )
    #forward 方法接收多个尺度的特征图作为输入，并通过卷积层和预测层生成分类、定位和目标存在概率的输出。
    def forward(self, inputs):

        outputs = []
        for k, x in enumerate(inputs):
            x = self.stems[k](x)

            cls_feat = self.cls_convs[k](x)

            cls_output = self.cls_preds[k](cls_feat)

            reg_feat = self.reg_convs[k](x)

            reg_output = self.reg_preds[k](reg_feat)

            obj_output = self.obj_preds[k](reg_feat)

            output = torch.cat([reg_output, obj_output, cls_output], 1)
            outputs.append(output)
        return outputs

#YOLOPAFPN 类实现了特征金字塔网络（FPN），用于提取并组合不同尺度的特征图。
class YOLOPAFPN(nn.Module):
    #__init__ 方法初始化特征金字塔的各个组件，包括上采样、横向连接和 CSPLayers。
    def __init__(self, depth=1.0, width=1.0, in_features=("dark3", "dark4", "dark5"), in_channels=[256, 512, 1024],
                 depthwise=False, act="silu"):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv
        self.backbone = CSPDarknet(depth, width, depthwise=depthwise, act=act)  #用于特征提取
        self.in_features = in_features

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.lateral_conv0 = BaseConv(int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act)

        self.C3_p4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )   #用于特征提取

        self.reduce_conv1 = BaseConv(int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act)

        self.C3_p3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[0] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )   #用于特征提取

        self.bu_conv2 = Conv(int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act)

        self.C3_n3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )   #用于特征提取

        self.bu_conv1 = Conv(int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act)

        self.C3_n4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[2] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )   #用于特征提取
    #forward 方法执行特征金字塔的前向传播，通过上采样和横向连接组合不同层级的特征图，生成多尺度的特征输出。
    def forward(self, input):
        out_features = self.backbone.forward(input)
        [feat1, feat2, feat3] = [out_features[f] for f in self.in_features]

        P5 = self.lateral_conv0(feat3)

        P5_upsample = self.upsample(P5)

        P5_upsample = torch.cat([P5_upsample, feat2], 1)

        P5_upsample = self.C3_p4(P5_upsample)

        P4 = self.reduce_conv1(P5_upsample)

        P4_upsample = self.upsample(P4)

        P4_upsample = torch.cat([P4_upsample, feat1], 1)

        P3_out = self.C3_p3(P4_upsample)

        P3_downsample = self.bu_conv2(P3_out)

        P3_downsample = torch.cat([P3_downsample, P4], 1)

        P4_out = self.C3_n3(P3_downsample)

        P4_downsample = self.bu_conv1(P4_out)

        P4_downsample = torch.cat([P4_downsample, P5], 1)

        P5_out = self.C3_n4(P4_downsample)

        return (P3_out, P4_out, P5_out)

#YoloBody 类组合了 YOLOPAFPN 和 YOLOXHead，构建完整的 YOLO 模型。
class YoloBody(nn.Module):
    #__init__ 方法根据模型大小（phi）初始化模型的深度和宽度参数，创建特征提取的 backbone 和检测头。
    def __init__(self, num_classes, phi):
        super().__init__()
        depth_dict = {'nano': 0.33, 'tiny': 0.33, 's': 0.33, 'm': 0.67, 'l': 1.00, 'x': 1.33, }
        width_dict = {'nano': 0.25, 'tiny': 0.375, 's': 0.50, 'm': 0.75, 'l': 1.00, 'x': 1.25, }
        depth, width = depth_dict[phi], width_dict[phi]
        depthwise = True if phi == 'nano' else False
        
        # 初始化骨干网络
        self.backbone = YOLOPAFPN(depth, width, depthwise=depthwise)
        # 初始化检测头
        self.head = YOLOXHead(num_classes, width, depthwise=depthwise)
    #forward 方法定义了模型的前向传播流程，首先通过 backbone 提取特征，然后通过 head 进行目标检测。
    def forward(self, x):
        fpn_outs = self.backbone.forward(x)
        outputs = self.head.forward(fpn_outs)
        return outputs
