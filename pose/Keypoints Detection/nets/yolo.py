#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import torch
import torch.nn as nn

from .darknet import BaseConv, CSPDarknet, CSPLayer, DWConv


class YOLOXHead(nn.Module):
    def __init__(self, num_classes, width=1.0, in_channels=[256, 512, 1024], act="silu", depthwise=False, ):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.coplanar_preds = nn.ModuleList()  # 新增分支预测共面信息
        self.uncertainty_stems = nn.ModuleList()
        self.uncertainty_preds = nn.ModuleList()

        self.stems = nn.ModuleList()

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
            self.coplanar_preds.append(  # 新增分支预测共面信息
                nn.Conv2d(in_channels=int(256 * width), out_channels=1, kernel_size=1, stride=1, padding=0)
                #nn.Conv2d(in_channels=int(256 * width), out_channels=120, kernel_size=1, stride=1, padding=0)
            )
            self.uncertainty_stems.append(
                Conv(in_channels=int(256* width * 2), out_channels=int(256 * width), ksize=3, stride=1, act=act))
            self.uncertainty_preds.append(  # 新增分支预测不确定度信息
                # nn.Conv2d(in_channels=int(256 * width), out_channels=1, kernel_size=1, stride=1, padding=0)
                nn.Conv2d(in_channels=int(256 * width), out_channels=1, kernel_size=1, stride=1, padding=0)
            )

    def forward(self, inputs):

        outputs = []
        coplanar_outputs = []  # 存储共面信息的输出
        for k, x in enumerate(inputs):  #inputs应该指的是经过特征提取和融合网络后的3个尺度的特征图
            x = self.stems[k](x)

            cls_feat = self.cls_convs[k](x)

            cls_output = self.cls_preds[k](cls_feat)#输出分类信息

            reg_feat = self.reg_convs[k](x)

            reg_output = self.reg_preds[k](reg_feat) #输出位置信息

            obj_output = self.obj_preds[k](reg_feat) #输出置信度信息

            coplanar_output = self.coplanar_preds[k](reg_feat)  # 预测共面信息

            # 融合：分类特征 + 回归特征（同时看到位置与分类）
            fusion_feat = torch.cat([cls_feat, reg_feat], dim=1)
            fusion_feat = self.uncertainty_stems[k](fusion_feat)
            #uncertainty_output = self.uncertainty[k](reg_feat)   #输出不确定度
            # 预测不确定度 0~1
            uncertainty_output = self.uncertainty_preds[k](fusion_feat)

            output = torch.cat([reg_output, obj_output, cls_output, coplanar_output,uncertainty_output], 1)  # 将共面信息加入输出
            #output = torch.cat([reg_output, obj_output, cls_output], 1)
            #output = torch.cat([reg_output, obj_output, cls_output], 1)
            #coplanar_outputs.append(coplanar_output)

            outputs.append(output)#输出为一个列表，列表的每个元素是一批次所有图像的不同尺寸特征图的预测结果，如某个元素是一批次所有图片的80×80特征图共计6400个网格的由位置到共面的预测结果
        # print(type(outputs))
        # print(f"outputs元组长度: {len(outputs)}")  # 看有几个元素（通常是3）
        # for i, out in enumerate(outputs):
        #     print(f"outputs[{i}] 类型: {type(out)}")
        #     if isinstance(out, torch.Tensor):
        #         print(f"outputs[{i}] 维度: {out.shape}")
        #     else:
        #         print(f"outputs[{i}] 不是张量，值为: {out}")
        # print("已到达此处2")
        return outputs #coplanar_outputs


class YOLOPAFPN(nn.Module):
    def __init__(self, depth=1.0, width=1.0, in_features=("dark3", "dark4", "dark5"), in_channels=[256, 512, 1024],
                 depthwise=False, act="silu"):
        super().__init__()
        Conv = DWConv if depthwise else BaseConv
        self.backbone = CSPDarknet(depth, width, depthwise=depthwise, act=act)
        self.in_features = in_features

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.lateral_conv0 = BaseConv(int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act)

        self.C3_p4 = CSPLayer(
            int(2 * in_channels[1] * width),##输入通道为2倍in_channels[1]是因为在进行csp操作前与backbone中对应特征图进行了concat
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        self.reduce_conv1 = BaseConv(int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act)

        self.C3_p3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[0] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        self.bu_conv2 = Conv(int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act)#downsampling

        self.C3_n3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        self.bu_conv1 = Conv(int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act)#downsampling

        self.C3_n4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[2] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

    def forward(self, input):
        out_features = self.backbone.forward(input)
        [feat1, feat2, feat3] = [out_features[f] for f in self.in_features]#分别对应需要与FPN阶段特征图进行融合的backbone中的三个不同大小的特征图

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

        return (P3_out, P4_out, P5_out)#P3_out为特征图尺度最大的那个


class YoloBody(nn.Module):#整个框架
    def __init__(self, num_classes, phi):
        super().__init__()
        depth_dict = {'nano': 0.33, 'tiny': 0.33, 's': 0.33, 'm': 0.67, 'l': 1.00, 'x': 1.33, }
        width_dict = {'nano': 0.25, 'tiny': 0.375, 's': 0.50, 'm': 0.75, 'l': 1.00, 'x': 1.25, }
        depth, width = depth_dict[phi], width_dict[phi]
        depthwise = True if phi == 'nano' else False

        self.backbone = YOLOPAFPN(depth, width, depthwise=depthwise)
        self.head = YOLOXHead(num_classes, width, depthwise=depthwise)

    def forward(self, x):
        fpn_outs = self.backbone.forward(x)
        outputs = self.head.forward(fpn_outs)
        # print(type(outputs))
        # print(f"outputs元组长度: {len(outputs)}")  # 看有几个元素（通常是3）
        # for i, out in enumerate(outputs):
        #     print(f"outputs[{i}] 类型: {type(out)}")
        #     if isinstance(out, torch.Tensor):
        #         print(f"outputs[{i}] 维度: {out.shape}")
        #     else:
        #         print(f"outputs[{i}] 不是张量，值为: {out}")
        # print("已到达此处2")
        return outputs#最终预测输出为两部分，一部分是一个列表，列表的每个元素是一批次所有图像的不同尺寸特征图的预测结果，如某个元素是一批次所有图片的80×80特征图共计6400个网格的由位置到共面的预测结果，
                        #而另一部分也是一个列表，每个元素是一批次所有图像某一尺度特征图的共面信息预测结果
