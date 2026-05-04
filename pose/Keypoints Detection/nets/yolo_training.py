#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


class IOUloss(nn.Module):
    def __init__(self, reduction="none", loss_type="iou"):
        super(IOUloss, self).__init__()
        self.reduction = reduction
        self.loss_type = loss_type

    def forward(self, pred, target):#pred是模型预测的边界框，target是标注的真实边界框
        assert pred.shape[0] == target.shape[0]#：断言校验 —— 预测框和真实框的数量必须相等

        pred = pred.view(-1, 4)
        target = target.view(-1, 4)
        tl = torch.max(
            (pred[:, :2] - pred[:, 2:] / 2), (target[:, :2] - target[:, 2:] / 2)
        )#对预测框和真实框的左上角坐标逐元素取最大值
        br = torch.min(
            (pred[:, :2] + pred[:, 2:] / 2), (target[:, :2] + target[:, 2:] / 2)
        )#对预测框和真实框的右下角坐标逐元素取最小值

        area_p = torch.prod(pred[:, 2:], 1)
        area_g = torch.prod(target[:, 2:], 1)#计算预测框（p=pred）和真实框（g=ground truth）的面积

        en = (tl < br).type(tl.type()).prod(dim=1)
        #判断每个框对是否存在有效交集，tl < br：逐元素比较交集的左上角和右下角坐标 —— 只有当tl的x < br的x且tl的y < br的y时，交集才存在；
        #结果是布尔张量，形状(N, 2)（N个框，每个框有x / y两个比较结果）；.type(tl.type())：将布尔张量转为和tl相同类型的张量（比如 float32），True→1.0，False→0.0
        #.prod(dim=1)：在维度 1 上乘积 —— 只有 x 和 y 都满足tl < br（即乘积为 1.0），才表示交集存在；en：形状(N,)，值为 1.0（有交集）或 0.0（无交集）
        area_i = torch.prod(br - tl, 1) * en#计算预测框和真实框的交集面积
        area_u = area_p + area_g - area_i#两框的并集
        iou = (area_i) / (area_u + 1e-16)#计算交并比

        if self.loss_type == "iou":
            loss = 1 - iou ** 2
        elif self.loss_type == "giou":#若损失类型为 GIOU，计算 GIOU Loss（解决 IOU 对不重叠框无梯度的问题）
            c_tl = torch.min(
                (pred[:, :2] - pred[:, 2:] / 2), (target[:, :2] - target[:, 2:] / 2)
            )
            c_br = torch.max(
                (pred[:, :2] + pred[:, 2:] / 2), (target[:, :2] + target[:, 2:] / 2)
            )
            area_c = torch.prod(c_br - c_tl, 1)
            giou = iou - (area_c - area_u) / area_c.clamp(1e-16)
            loss = 1 - giou.clamp(min=-1.0, max=1.0)

        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()

        return loss


class YOLOLoss(nn.Module):
    def __init__(self, num_classes, strides=[8, 16, 32], start_weights=100):
        super().__init__()
        self.num_classes = num_classes
        self.strides = strides

        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")#核心特点是将 Sigmoid 激活和 BCELoss（二分类交叉熵损失）合并为一步
        self.iou_loss = IOUloss(reduction="none")
        self.coplanar_loss = nn.BCEWithLogitsLoss(reduction="none")  # 新增共面损失
        self.uncertainty_loss = nn.BCEWithLogitsLoss(reduction="none")#不确定度损失
        self.grids = [torch.zeros(1)] * len(strides)#Python 中列表 * 整数的逻辑是：复制列表元素的引用，而非创建新的对象
        #self.grids =[tensor(0.), tensor(0.), tensor(0.)]
        self.epoch = 0
        self.start_weights = start_weights

    def forward(self, inputs, labels=None, coplanar_labels=None):
        outputs = []
        x_shifts = []
        y_shifts = []
        expanded_strides = []

        # -----------------------------------------------#
        # inputs    [[batch_size, num_classes + 5, 28, 28]#此处第一个维度应为num_classes + 6
        #            [batch_size, num_classes + 5, 14, 14]
        #            [batch_size, num_classes + 5, 7, 7]] #这块应该是第一个为80×80，第三个为20*20
        # outputs   [[batch_size, 784, num_classes + 5]
        #            [batch_size, 196, num_classes + 5]
        #            [batch_size, 49, num_classes + 5]]#此处第二个维度应为num_classes + 6
        # x_shifts  [[batch_size, 784]
        #            [batch_size, 196]
        #            [batch_size, 49]]
        # -----------------------------------------------#
        for k, (stride, output) in enumerate(zip(self.strides, inputs)):
            output, grid = self.get_output_and_grid(output, k, stride)
            x_shifts.append(grid[:, :, 0])#网格所有坐标的x，每个元素是一个列表
            y_shifts.append(grid[:, :, 1])#网格所有坐标的y
            expanded_strides.append(torch.ones_like(grid[:, :, 0]) * stride)#torch.ones_like(...) * stride：生成和框数一致的步长张量
            outputs.append(output)#此处的output的框坐标格式为[cx，cy，w，h]

        return self.get_losses(x_shifts, y_shifts, expanded_strides, labels, torch.cat(outputs, 1), coplanar_labels)
    #torch.cat(outputs, 1)在第一个维度拼接，表示所有一批次的图片的所有特征图网格之和，其每一个网格对应的解码后坐标和框的宽高以及分类得分；
    #形状为[batch_size,8400,num_classes + 4+1+120]

    def get_output_and_grid(self, output, k, stride):#生成网格坐标并解码预测框
        grid = self.grids[k]
        hsize, wsize = output.shape[-2:]#取输入图的w和h
        if grid.shape[2:4] != output.shape[2:4]:#判断网格张量的尺寸是否和当前特征图匹配
            yv, xv = torch.meshgrid([torch.arange(hsize), torch.arange(wsize)])
            #torch.arange(hsize)：生成 0 到 hsize-1 的序列（如 20→[0,1,...,19]），torch.meshgrid：生成 H×W 的网格坐标矩阵，xv是 x 方向坐标（列），yv是 y 方向坐标（行）
            grid = torch.stack((xv, yv), 2).view(1, hsize, wsize, 2).type(output.type())
            #torch.stack((xv, yv), 2)：拼接 x/y 坐标，形状[hsize, wsize, 2]（每个网格点存储 (x,y)）；
            self.grids[k] = grid#将生成的网格张量存入self.grids
        grid = grid.view(1, -1, 2)#网格维度变为1×（H×W）×2

        output = output.flatten(start_dim=2).permute(0, 2, 1)#维度交换，[batch, C, 框数]→[batch, 框数, C]
        output[..., :2] = (output[..., :2] + grid) * stride#output[..., :2]：模型预测的网格内偏移量（x,y），取值范围约 [-0.5, 1.5]；
        #加上网格坐标（得到网格内的绝对坐标），乘以stride得到相对于224×224的像素坐标
        output[..., 2:4] = torch.exp(output[..., 2:4]) * stride#解码边界框的宽高（w,h）
        return output, grid

    def get_losses(self, x_shifts, y_shifts, expanded_strides, labels, outputs, coplanar_labels):#这里的labels存储的是真实框信息
        # -----------------------------------------------#
        #   [batch, n_anchors_all, 4]
        # -----------------------------------------------#
        bbox_preds = outputs[:, :, :4]#预测的框（解码后）
        # -----------------------------------------------#
        #   [batch, n_anchors_all, 1]
        # -----------------------------------------------#
        obj_preds = outputs[:, :, 4:5]#预测的网格是否存在物体的置信度
        # -----------------------------------------------#
        #   [batch, n_anchors_all, n_cls]
        # -----------------------------------------------#
        #cls_preds = outputs[:, :, 5:]#预测的分类得分
        cls_preds = outputs[:,:,5:16]
        coplanar_preds = outputs[:, :, 16:17]  # 提取共面信息
        #coplanar_preds = outputs[:, :, -1]
        uncertainty_preds = outputs[:, :, -1] #提取不确定度信息
        total_num_anchors = outputs.shape[1]
        # -----------------------------------------------#
        #   x_shifts            [1, n_anchors_all]
        #   y_shifts            [1, n_anchors_all]
        #   expanded_strides    [1, n_anchors_all]
        # -----------------------------------------------#
        x_shifts = torch.cat(x_shifts, 1)#x_shifts为[0,1,...79(前面所有循环80次),0,1,...39(前面所有循环40次)0,1,...,19(前面所有循环20次)]
        y_shifts = torch.cat(y_shifts, 1)
        expanded_strides = torch.cat(expanded_strides, 1)#为[8,8,...(共6400个),16,16...,(共1600个),32,32,...(共400个)]

        cls_targets = []
        reg_targets = []
        obj_targets = []
        coplanar_targets = []  # 新增共面目标
        fg_masks = []#fg_mask：前景掩码，True表示该锚框是正样本（负责预测目标），False为负样本（无目标）

        num_fg = 0.0  #全局正样本总数
        num_fgs = []

        # 存储正样本的IOU和分类损失（用于计算真实不确定度）
        positive_iou = []
        positive_cls_loss = []
        for batch_idx in range(outputs.shape[0]):
            num_gt = len(labels[batch_idx])## 当前图片的真实框数
            if num_gt == 0:
                cls_target = outputs.new_zeros((0, self.num_classes))
                reg_target = outputs.new_zeros((0, 4))
                obj_target = outputs.new_zeros((total_num_anchors, 1))
                coplanar_target = outputs.new_zeros((0, 1))  # 新增共面目标
                #coplanar_target = outputs.new_zeros((0, 120))  # 新增共面目标
                fg_mask = outputs.new_zeros(total_num_anchors).bool()
                #positive_cls_loss=outputs.new_zeros((0, self.num_classes))
                #positive_iou=outputs.new_zeros((0, self.num_classes))
            else:## 情况2：当前批次有真实目标（需要分配正负样本）
                # -----------------------------------------------#
                #   gt_bboxes_per_image     [num_gt, num_classes]
                #   gt_classes              [num_gt]
                #  gt_coplanar_labels       [num_gt,120]
                #   bboxes_preds_per_image  [n_anchors_all, 4]
                #   cls_preds_per_image     [n_anchors_all, num_classes]
                #   obj_preds_per_image     [n_anchors_all, 1]
                # -----------------------------------------------#
                gt_bboxes_per_image = labels[batch_idx][..., :4]
                gt_classes = labels[batch_idx][..., 4]## 拆分当前批次的真实标注：[num_gt,4] 边框 + [num_gt] 类别
                gt_coplanar_labels = coplanar_labels[batch_idx][..., :]#真实共面标签
                bboxes_preds_per_image = bbox_preds[batch_idx]
                cls_preds_per_image = cls_preds[batch_idx]
                obj_preds_per_image = obj_preds[batch_idx]
                coplanar_preds_per_image = coplanar_preds[batch_idx]  # 提取共面信息

                gt_matched_classes, fg_mask, pred_ious_this_matching, matched_gt_inds, num_fg_img,gt_matched_coplanar_labels = self.get_assignments(
                    num_gt, total_num_anchors, gt_bboxes_per_image, gt_classes,gt_coplanar_labels, bboxes_preds_per_image,
                    cls_preds_per_image, obj_preds_per_image,
                    expanded_strides, x_shifts, y_shifts,
                )
                #输入：num_gt为当前图片的真实框数；total_num_anchors为一张图上总网格数(8400);gt_bboxes_per_image为一张图上的真实框的坐标以及框的宽高；
                #gt_classes为一张图上所有真实框的类别；bboxes_preds_per_image为一张图上所有预测框解码后的框中心坐标以及框的宽高；cls_preds_per_image为
                #为一张图上所有预测框的预测类别；obj_preds_per_image为一张图上所有预测框是否存在物体的置信度；expanded_strides为一张图上所有预测框（网格，共8400）
                #的默认步长； x_shifts, y_shifts为一张图上所有网格（8400）的x，y坐标
                #输出：gt_matched_classes为一张图所有最终正样本匹配的真实框的类别，维度为[最终正样本]；fg_mask将8400个网格框中为最终正样本的设为true，其余为false；pred_ious_this_matching
                #为一张图所有最终正样本与其对应真实框的iou；matched_gt_inds为所有最终正样本匹配的真实框的索引；num_fg_img为一张图片的最终正样本总数；
                #gt_matched_coplanar_labels为一张图上所有最终正样本匹配的真实框的共面标签，大小为[最终正样本数量，120]
                torch.cuda.empty_cache()## 释放GPU缓存，避免显存溢出
                num_fg += num_fg_img# # 累计全局正样本数
                num_fgs.append(num_fg_img + num_fgs[-1] if len(num_fgs) != 0 else num_fg_img)#记录每个批次的正样本累计数
                cls_target = F.one_hot(gt_matched_classes.to(torch.int64),
                                       self.num_classes).float() * pred_ious_this_matching.unsqueeze(-1)
                #将类别转为 one-hot 向量[num_fg_img, num_classes]；每个正样本匹配的真实框类别为[0,0,0,1,0....];
                # * pred_ious_this_matching.unsqueeze(-1)：用 IOU 值加权（IOU 越高，标签权重越大）；
                #最终维度为[一张图的最终正样本数，11]
                obj_target = fg_mask.unsqueeze(-1)#构建目标置信度真实标签（正样本 = 1，负样本 = 0）,维度：[8400, 1]（布尔转 float）
                reg_target = gt_bboxes_per_image[matched_gt_inds]#构建框回归真实标签（正样本匹配的真实框参数）；维度：[num_fg_img, 4]
                #coplanar_target = coplanar_labels[batch_idx][fg_mask].unsqueeze(-1)  # 新增共面目标，在最后增加一个维度
                coplanar_target = gt_matched_coplanar_labels


                # 1. 从原始输出中获取有梯度的预测框/分类预测（避开torch.no_grad()上下文）
                bbox_preds_gradient = outputs[batch_idx, :, :4]  # 直接从模型输出取，有梯度
                cls_preds_gradient = outputs[batch_idx, :, 5:16]  # 同上
                pos_bbox_pred = bbox_preds_gradient[fg_mask]  # [num_fg_img, 4]
                pos_bbox_true = reg_target  # [num_fg_img, 4]         #无梯度
                pair_wise_iou = 1 - self.bboxes_iou(pos_bbox_pred, pos_bbox_true,xyxy=False)  # [num_fg_img,]
                pos_iou = 1 - torch.diag(pair_wise_iou).detach() # 取对角线 → [num_fg,],将标签设为无梯度
                pos_cls_pred = cls_preds_gradient[fg_mask]  # [num_fg_img, num_classes]
                pos_cls_true = cls_target  # [num_fg_img, num_classes]
                pos_cls_loss = self.bcewithlog_loss(pos_cls_pred, pos_cls_true).detach()  # [num_fg_img, num_classes]#分类损失，将标签设为无梯度
                positive_cls_loss.append(pos_cls_loss)##将一张图的所有预测和真实的类别交叉损失信息存放到里面
                positive_iou.append(pos_iou)#将一张图的所有预测和真实的iou信息存放到里面
            cls_targets.append(cls_target)
            reg_targets.append(reg_target)
            obj_targets.append(obj_target.type(cls_target.type()))
            coplanar_targets.append(coplanar_target) # 新增共面目标
            fg_masks.append(fg_mask)
            #将当前图片的真实标签添加到列表中，后续拼接为批次级张量


        cls_targets = torch.cat(cls_targets, 0)#cls_targets：[total_num_fg, num_classes]（total_num_fg = 批次总正样本数）
        reg_targets = torch.cat(reg_targets, 0)#reg_targets：[total_num_fg, 4]；
        obj_targets = torch.cat(obj_targets, 0)#obj_targets：[batch×8400, 1]；
        coplanar_targets = torch.cat(coplanar_targets, 0)#[total_num_fg, 1]#[total_num_fg, 120]
        fg_masks = torch.cat(fg_masks, 0)#fg_masks：[batch×8400]（布尔张量）。
        positive_iou = torch.cat(positive_iou, 0)
        positive_cls_loss = torch.cat(positive_cls_loss, 0) if len(positive_cls_loss) > 0 else torch.tensor([],
                                                                                                             device=outputs.device)
        #print(positive_iou.requires_grad)
        #print(positive_cls_loss.requires_grad)
        if len(positive_iou) > 0:
            # 核心：用IOU和分类损失计算真实不确定度
            true_uncertainty = self.calculate_true_uncertainty(
                iou=positive_iou,
                cls_loss=positive_cls_loss,
                num_classes=self.num_classes
            )
            # 计算不确定度损失（仅正样本）
            loss_uncertainty = self.uncertainty_loss(
                uncertainty_preds.view(-1, 1)[fg_masks],  # 预测的不确定度
                true_uncertainty  # 动态生成的真实不确定度
            )
        else:
            # 无正样本：不确定度损失为0
            loss_uncertainty = torch.tensor(0.0, device=outputs.device)


        num_fg = max(num_fg, 1)
        device = outputs.device
        loss_cls = self.bcewithlog_loss(cls_preds.view(-1, self.num_classes)[fg_masks], cls_targets)#计算分类损失（仅正样本）
        #其中cls_targets为真实分类标签，即对正样本的预测分类结果和正样本匹配的真实框分类结果进行二元交叉熵损失计算，计算结果维度为[total_num_fg, num_classes]
        loss_iou = self.iou_loss(bbox_preds.view(-1, 4)[fg_masks], reg_targets)#计算框回归损失
        loss_coplanar = self.coplanar_loss(coplanar_preds.view(-1, 1)[fg_masks], coplanar_targets)  # 新增共面损失
        #loss_coplanar = loss_coplanar.mean(dim=1) * 10  # 均值+缩放

        if self.epoch > self.start_weights:#训练轮数超过start_weights，启用动态加权
            weights = torch.Tensor()#初始化加权张量；
            weights = weights.to(device)
            # coplanar_weights = torch.Tensor()#初始化加权张量；
            # coplanar_weights = coplanar_weights.to(device)
            # uncertainty_weights = torch.Tensor()
            # uncertainty_weights = uncertainty_weights.to(device)
            loss_iou_detach = loss_iou.detach()#分离损失张量（不参与梯度回传，仅用于计算权重）
            loss_cls_detach = loss_cls.detach().sum(dim=1)#按正样本求和分类损失，维度[total_num_fg]
            weight_factor = 1
            loss_combine = weight_factor * loss_cls_detach + loss_iou_detach#融合分类损失和 IOU 损失，作为加权依据；
            last_num_fg = 0
            for one_num_gf in num_fgs:#循环一个批次的每张图片的正样本
                loss_combine_one_num_fg = loss_combine[last_num_fg:one_num_gf]#当前图片的融合损失
                plain_weights = (-loss_combine_one_num_fg).softmax(dim=0)#损失越小，权重越大（负号反转），softmax 归一化；一张图上的所有正样本的损失，损失越小对应值越大
                if len(plain_weights) > 0:
                    _, topk = torch.topk(plain_weights, one_num_gf - last_num_fg)#topk是plain_weights 张量的全部索引，只是按「权重值从大到小」排序后的结果
                    topk_idx = max(1, int(0.1 * len(plain_weights)))  # 取10%的样本作为阈值参考
                    threshold = 1 - plain_weights[topk[topk_idx]]
                    #threshold = 1 - plain_weights[topk[8]]
                    new_weights = plain_weights + threshold#调整权重（提升低损失样本的权重，抑制高损失样本）
                else:
                    new_weights =plain_weights
                weights = torch.cat(
                    (weights, new_weights))#拼接当前图片的权重到批次级权重张量
                last_num_fg = one_num_gf
            #print(weights)
            # 步骤2：为共面损失设计独立权重（不再复用检测权重）
            # 逻辑：共面损失越低，权重越高（但保留保底权重）
            #coplanar_weights = torch.sigmoid(-loss_coplanar.sum(dim=1).detach() * 3) * 0.8 + 0.2  # 保底0.2
            # 反向加权：损失越高，权重越大
            #uncertainty_weights = torch.sigmoid(loss_combine * 2) * 0.8 + 0.2  # 保底0.2
        else:
            weights = torch.ones(int(num_fg))#权重全 1（等权损失），保证设备一致。
            weights = weights.to(device)
            coplanar_weights = torch.ones(int(num_fg))#权重全 1（等权损失），保证设备一致。
            coplanar_weights = coplanar_weights.to(device)
            uncertainty_weights = torch.ones(int(num_fg))#权重全 1（等权损失），保证设备一致。
            uncertainty_weights = uncertainty_weights.to(device)
        weights = weights.clamp(max=2.5)#限制权重最大值为 2.5（避免个别样本权重过大）
        coplanar_weights = coplanar_weights.clamp(max=2.5)
        uncertainty_weights = uncertainty_weights.clamp(max=2.5)
        loss_cls = loss_cls.sum(dim=1)
        loss_cls = loss_cls * weights
        loss_iou = loss_iou * weights
        loss_coplanar = loss_coplanar.sum(dim=1)
        loss_coplanar = loss_coplanar * coplanar_weights  # 新增共面损失

        loss_uncertainty = loss_uncertainty.squeeze(-1) * uncertainty_weights


        loss_cls = loss_cls.sum()
        loss_iou = loss_iou.sum()
        loss_obj = (self.bcewithlog_loss(obj_preds.view(-1, 1), obj_targets)).sum()
        #loss_obj = (self.bcewithlog_loss(obj_preds.view(-1, 1), obj_targets)).mean()
        loss_coplanar = loss_coplanar.sum()  # 新增共面损失
        loss_uncertainty = loss_uncertainty.sum()
        # print(loss_obj.requires_grad)
        # print(loss_iou.requires_grad)
        # print(loss_cls.requires_grad)
        # print(loss_coplanar.requires_grad)
        # print(loss_uncertainty.requires_grad)
        reg_weight = 5.0
        #-------新增
        obj_weight = 1.0
        cls_weight = 1.0
        if self.epoch < self.start_weights:
            coplanar_weight = 0.1
            uncertainty_weight = 0
        else:
            scale = min((self.epoch - self.start_weights) / 20, 0.5)  # 20轮渐进
            scale1= min((self.epoch - self.start_weights) / 40, 0.3)
            coplanar_weight = scale
            uncertainty_weight = scale1
        #-------

        loss = reg_weight * loss_iou + obj_weight*loss_obj + cls_weight * loss_cls + coplanar_weight*loss_coplanar+uncertainty_weight*loss_uncertainty
        # print("obj:", loss_obj.item())
        # print("iou:", loss_iou.item())
        # print("cls:", loss_cls.item())
        # print("coplanar",loss_coplanar.item())
        # print("uncertainty",loss_uncertainty.item())
        # print("num_fg:", num_fg)
        # print(obj_preds.view(-1, 1).shape[0])
        return loss / num_fg


    def calculate_true_uncertainty(self, iou, cls_loss,num_classes):
        """
                动态计算真实不确定度（核心公式）
                :param iou: 正样本的IOU值 [num_fg,]
                :param cls_loss: 正样本的分类损失 [num_fg, num_classes]
                :param num_classes: 类别数
                :return: true_uncertainty: 真实不确定度 [num_fg, 1]
                """
        # 1. 归一化分类损失：L_cls / log(K)
        log_K = torch.log(torch.tensor(num_classes, dtype=torch.float32, device=iou.device))
        normalized_cls_loss = cls_loss.sum(dim=1) / log_K  # [num_fg,]

        # 2. 条件1：归一化分类损失 > 1 → 不确定度=1
        condition1 = normalized_cls_loss > 1.0
        # 3. 条件2：否则 → (1 - IOU)/2 + 归一化分类损失
        condition2_val = ((1 - iou) + normalized_cls_loss)/2.0

        # 4. 合并条件并约束在0~1之间
        true_uncertainty = torch.where(
            condition1,
            torch.ones_like(normalized_cls_loss),
            condition2_val
        )
        true_uncertainty = torch.clamp(true_uncertainty, 0.0, 1.0)

        return true_uncertainty.unsqueeze(-1)  # [num_fg, 1]

    def focal_loss(self, pred, target, gamma=2.0, alpha=0.25):
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p = torch.sigmoid(pred)
        p_t = target * p + (1 - target) * (1 - p)
        # 加入alpha，平衡正负样本权重
        alpha_t = alpha * target + (1 - alpha) * (1 - target)
        loss = alpha_t * bce * ((1 - p_t) ** gamma)
        return loss

    @torch.no_grad()
    def get_assignments(self, num_gt, total_num_anchors, gt_bboxes_per_image, gt_classes,gt_coplanar_labels, bboxes_preds_per_image,
                        cls_preds_per_image, obj_preds_per_image, expanded_strides, x_shifts, y_shifts):
        # -------------------------------------------------------#
        #   fg_mask                 [n_anchors_all]
        #   is_in_boxes_and_center  [num_gt, len(fg_mask)]
        # -------------------------------------------------------#
        fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(gt_bboxes_per_image, expanded_strides, x_shifts,
                                                                 y_shifts, total_num_anchors, num_gt)
        #fg_mask是一张图上所有网格框中将正负样本区分开，正样本的网格框为true，负样本为false；is_in_boxes_and_center 则表示一张图上所有真实框分别对应的正样本

        # -------------------------------------------------------#
        #   fg_mask                 [n_anchors_all]
        #   bboxes_preds_per_image  [fg_mask, 4]
        #   cls_preds_              [fg_mask, num_classes]
        #   obj_preds_              [fg_mask, 1]
        # -------------------------------------------------------#
        bboxes_preds_per_image = bboxes_preds_per_image[fg_mask]#找到一张图上所有正样本网格对应的预测框的解码后的中心坐标和宽高,大小为[粗筛出的正样本个数，4]
        cls_preds_ = cls_preds_per_image[fg_mask]
        obj_preds_ = obj_preds_per_image[fg_mask]
        num_in_boxes_anchor = bboxes_preds_per_image.shape[0]

        # -------------------------------------------------------#
        #   pair_wise_ious      [num_gt, fg_mask]
        # -------------------------------------------------------#
        pair_wise_ious = self.bboxes_iou(gt_bboxes_per_image, bboxes_preds_per_image, False)#计算一张图上的真实框与预测框的iou
        pair_wise_ious_loss = -torch.log(pair_wise_ious + 1e-8)#计算交并比损失

        # -------------------------------------------------------#
        #   cls_preds_          [num_gt, fg_mask, num_classes]
        #   gt_cls_per_image    [num_gt, fg_mask, num_classes]
        # -------------------------------------------------------#
        cls_preds_ = cls_preds_.float().unsqueeze(0).repeat(num_gt, 1, 1).sigmoid_() * obj_preds_.unsqueeze(0).repeat(
            num_gt, 1, 1).sigmoid_()# 步骤1：融合类别预测+目标置信度，得到最终类别得分（shape: [num_gt, fg_mask_num, num_classes]）
        gt_cls_per_image = F.one_hot(gt_classes.to(torch.int64), self.num_classes).float().unsqueeze(1).repeat(1,
                                                                                                               num_in_boxes_anchor,
                                                                                                               1)
        # 步骤2：构建真实框的one-hot类别标签（shape: [num_gt, fg_mask_num, num_classes]），将整数类别标签转为 one-hot 向量（如类别 3→[0,0,0,1,0,...]）
        pair_wise_cls_loss = F.binary_cross_entropy(cls_preds_.sqrt_(), gt_cls_per_image, reduction="none").sum(-1)
        #计算二元交叉熵分类损失（按类别求和，shape: [num_gt, fg_mask_num]）
        del cls_preds_    ## 释放显存，工程优化

        cost = pair_wise_cls_loss + 3.0 * pair_wise_ious_loss + 100000.0 * (~is_in_boxes_and_center).float()
        #~is_in_boxes_and_center：对精筛掩码取反（False→True，True→False），非精筛锚框的惩罚项生效
        #cost为[num_gt, fg_mask_num]，cost[i,j]表示第 i 个真实框匹配第 j 个锚框的总代价（代价越小，匹配度越高）；
        num_fg, gt_matched_classes,gt_matched_coplanar_labels, pred_ious_this_matching, matched_gt_inds = self.dynamic_k_matching(cost,
                                                                    pair_wise_ious,gt_classes,gt_coplanar_labels,num_gt, fg_mask)
        del pair_wise_cls_loss, cost, pair_wise_ious, pair_wise_ious_loss
        return gt_matched_classes, fg_mask, pred_ious_this_matching, matched_gt_inds, num_fg,gt_matched_coplanar_labels

    def bboxes_iou(self, bboxes_a, bboxes_b, xyxy=True):
        if bboxes_a.shape[1] != 4 or bboxes_b.shape[1] != 4:
            raise IndexError

        if xyxy:
            tl = torch.max(bboxes_a[:, None, :2], bboxes_b[:, :2])
            br = torch.min(bboxes_a[:, None, 2:], bboxes_b[:, 2:])
            area_a = torch.prod(bboxes_a[:, 2:] - bboxes_a[:, :2], 1)
            area_b = torch.prod(bboxes_b[:, 2:] - bboxes_b[:, :2], 1)
        else:
            tl = torch.max(
                (bboxes_a[:, None, :2] - bboxes_a[:, None, 2:] / 2),
                (bboxes_b[:, :2] - bboxes_b[:, 2:] / 2),
            )#求出真实框和预测框左上角坐标的较大者
            br = torch.min(
                (bboxes_a[:, None, :2] + bboxes_a[:, None, 2:] / 2),
                (bboxes_b[:, :2] + bboxes_b[:, 2:] / 2),
            )#求出真实框和预测框右下角坐标的较小者

            area_a = torch.prod(bboxes_a[:, 2:], 1)
            area_b = torch.prod(bboxes_b[:, 2:], 1)
        en = (tl < br).type(tl.type()).prod(dim=2)#判断交集是否有效（tl < br）→ 逐元素比较，再按最后一维求乘积
        area_i = torch.prod(br - tl, 2) * en
        return area_i / (area_a[:, None] + area_b - area_i)#返回交并比

    def get_in_boxes_info(self, gt_bboxes_per_image, expanded_strides, x_shifts, y_shifts, total_num_anchors, num_gt,
                          center_radius=2.5):
        # -------------------------------------------------------#
        #   expanded_strides_per_image  [n_anchors_all]
        #   x_centers_per_image         [num_gt, n_anchors_all]
        #   x_centers_per_image         [num_gt, n_anchors_all]
        # -------------------------------------------------------#
        expanded_strides_per_image = expanded_strides[0]
        #二维张量（带 batch 维）转成一维张量，去掉了无用的 batch 维度，得到单张图片所有 8400 个锚框对应的步长。
        x_centers_per_image = ((x_shifts[0] + 0.5) * expanded_strides_per_image).unsqueeze(0).repeat(num_gt, 1)
        y_centers_per_image = ((y_shifts[0] + 0.5) * expanded_strides_per_image).unsqueeze(0).repeat(num_gt, 1)
        #YOLO 的网格是整数索引（比如 32 倍步长的网格 x 取 0/1/.../19），每个网格的物理中心在「整数索引 + 0.5」的位置
        #.unsqueeze(0) → 增加 batch 维度，适配后续重复操作
        #.repeat(num_gt, 1):在第 0 维重复 num_gt 次，第 1 维保持不变，形状从 **[1, 8400]** → [num_gt, 8400]
        #x_centers_per_image即表示num_gt个真实框下，所有网格对应的原始图像上的中心x坐标
        # -------------------------------------------------------#
        #   gt_bboxes_per_image_x       [num_gt, n_anchors_all]
        # -------------------------------------------------------#真实框边界筛选
        gt_bboxes_per_image_l = (gt_bboxes_per_image[:, 0] - 0.5 * gt_bboxes_per_image[:, 2]).unsqueeze(1).repeat(1,
                                                                                                                  total_num_anchors)
        gt_bboxes_per_image_r = (gt_bboxes_per_image[:, 0] + 0.5 * gt_bboxes_per_image[:, 2]).unsqueeze(1).repeat(1,
                                                                                                                  total_num_anchors)
        gt_bboxes_per_image_t = (gt_bboxes_per_image[:, 1] - 0.5 * gt_bboxes_per_image[:, 3]).unsqueeze(1).repeat(1,
                                                                                                                  total_num_anchors)
        gt_bboxes_per_image_b = (gt_bboxes_per_image[:, 1] + 0.5 * gt_bboxes_per_image[:, 3]).unsqueeze(1).repeat(1,
                                                                                                     total_num_anchors)
        # #计算真实框的左上角x，右下角x，左上角y，右下角y真实坐标 ，[num_gt] → [num_gt, 1] → [num_gt, 8400]
        #同一真实框对应的所有锚框，使用的是同一个边界值（行内所有列值相同）
        # -------------------------------------------------------#
        #   bbox_deltas     [num_gt, n_anchors_all, 4]
        # -------------------------------------------------------#
        b_l = x_centers_per_image - gt_bboxes_per_image_l#每个网格的真实中心点x坐标减去真实框左上角x坐标
        b_r = gt_bboxes_per_image_r - x_centers_per_image#真实框右下角x坐标减去每个网格的真实中心点x坐标
        b_t  = y_centers_per_image - gt_bboxes_per_image_t#每个网格的真实中心点y坐标减去真实框左上角y坐标
        b_b = gt_bboxes_per_image_b - y_centers_per_image#真实框右下角y坐标减去每个网格的真实中心点y坐标#均为偏移量
        bbox_deltas = torch.stack([b_l, b_t, b_r, b_b], 2)#在第二个维度将其拼接起来，代表含义：第num_gt个真实框与第n_anchors_all个网格框（不是预测框）的4个偏差

        # -------------------------------------------------------#
        #   is_in_boxes     [num_gt, n_anchors_all]
        #   is_in_boxes_all [n_anchors_all]
        # -------------------------------------------------------#中心区域筛选
        is_in_boxes = bbox_deltas.min(dim=-1).values > 0.0#筛选偏差均大于零的真实框对应的网格框
        is_in_boxes_all = is_in_boxes.sum(dim=0) > 0#按网格框维度求和（统计每个网格框被多少个真实框选中），筛选正样本

        gt_bboxes_per_image_l = (gt_bboxes_per_image[:, 0]).unsqueeze(1).repeat(1,
                                                                                total_num_anchors) - center_radius * expanded_strides_per_image.unsqueeze(
            0)
        #提取所有真实框的中心x坐标，并在第一维重复8400次，即每个真实框的所有网格框，x中心值相同，然后减去（中心半径乘以每个网格框步长），得到中心区域左边界；
        gt_bboxes_per_image_r = (gt_bboxes_per_image[:, 0]).unsqueeze(1).repeat(1,
                                                                                total_num_anchors) + center_radius * expanded_strides_per_image.unsqueeze(
            0)
        gt_bboxes_per_image_t = (gt_bboxes_per_image[:, 1]).unsqueeze(1).repeat(1,
                                                                                total_num_anchors) - center_radius * expanded_strides_per_image.unsqueeze(
            0)
        gt_bboxes_per_image_b = (gt_bboxes_per_image[:, 1]).unsqueeze(1).repeat(1,
                                                                                total_num_anchors) + center_radius * expanded_strides_per_image.unsqueeze(
            0)

        # -------------------------------------------------------#
        #   center_deltas   [num_gt, n_anchors_all, 4]
        # -------------------------------------------------------#
        c_l = x_centers_per_image - gt_bboxes_per_image_l
        c_r = gt_bboxes_per_image_r - x_centers_per_image
        c_t = y_centers_per_image - gt_bboxes_per_image_t
        c_b = gt_bboxes_per_image_b - y_centers_per_image
        center_deltas = torch.stack([c_l, c_t, c_r, c_b], 2)

        # -------------------------------------------------------#
        #   is_in_centers       [num_gt, n_anchors_all]
        #   is_in_centers_all   [n_anchors_all]
        # -------------------------------------------------------#
        is_in_centers = center_deltas.min(dim=-1).values > 0.0 #四个偏移量全部 > 0 → 锚框中心落在真实框的中心候选区域内（正样本候选）
        is_in_centers_all = is_in_centers.sum(dim=0) > 0#“中心区域筛选” 只聚焦真实框中心周边的锚框（按步长动态调整区域大小），让正样本更精准，减少冗余计算，提升模型收敛速度和检测精度；

        # -------------------------------------------------------#
        #   is_in_boxes_anchor      [n_anchors_all]
        #   is_in_boxes_and_center  [num_gt, is_in_boxes_anchor]
        # -------------------------------------------------------#
        is_in_boxes_anchor = is_in_boxes_all | is_in_centers_all#通过 “或运算” 合并「真实框边界候选」和「中心区域候选」得到全局候选锚框，布尔张量
        #True：该锚框至少满足 “边界筛选” 或 “中心区域筛选” 中的一个 → 纳入全局粗筛候选锚框；
        #False：该锚框既不满足边界筛选，也不满足中心区域筛选 → 直接排除（负样本）
        is_in_boxes_and_center = is_in_boxes[:, is_in_boxes_anchor] & is_in_centers[:, is_in_boxes_anchor]
        #is_in_boxes_and_center[i,j] = True：第 i 个真实框对应第 j 个粗筛候选锚框（网格框），同时满足边界筛选和中心区域筛选 → 该锚框是第 i 个真实框的高精度正样本候选；
        return is_in_boxes_anchor, is_in_boxes_and_center

    def dynamic_k_matching(self, cost, pair_wise_ious, gt_classes, gt_coplanar_labels,num_gt, fg_mask):
        # -------------------------------------------------------#
        #   cost                [num_gt, fg_mask]一张图片上每个真实框与每个精筛后的网格框的匹配代价
        #   pair_wise_ious      [num_gt, fg_mask]一张图片上每个真实框与每个精筛后的网格框的交并比
        #   gt_classes          [num_gt]        一张图片上真实框的类别
        #   fg_mask             [n_anchors_all]一张图片上所有网格框精筛得到的正样本标记
        #   matching_matrix     [num_gt, fg_mask]
        # -------------------------------------------------------#
        matching_matrix = torch.zeros_like(cost)

        # ------------------------------------------------------------#
        #   选取iou最大的n_candidate_k个点
        #   然后求和，判断应该有多少点用于该框预测
        #   topk_ious           [num_gt, n_candidate_k]
        #   dynamic_ks          [num_gt]
        #   matching_matrix     [num_gt, fg_mask]
        # ------------------------------------------------------------#
        n_candidate_k = min(10, pair_wise_ious.size(1))
        topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=1)#对每个真实框，选取 IOU 最大的n_candidate_k个候选锚框，topk_ious：形状[num_gt, n_candidate_k]，每个真实框的 topk IOU 值
        dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)#取每个真实框最匹配的候选锚框的 IOU，用于计算动态 k，求出每个真实框对应的所有待匹配框的iou之和，
        #dynamic_ks[i]表示第 i 个真实框应匹配的正样本锚框数量（自适应，比如 IOU 总和大则 k 大，匹配更多锚框）。

        for gt_idx in range(num_gt):
            # ------------------------------------------------------------#
            #   给每个真实框选取最小的动态k个点
            # ------------------------------------------------------------#
            _, pos_idx = torch.topk(cost[gt_idx], k=dynamic_ks[gt_idx].item(), largest=False)#largest=False：选取代价最小的 k 个锚框
            #返回值：_（最小代价的数值）、pos_idx（最小代价的锚框索引）
            matching_matrix[gt_idx][pos_idx] = 1.0
        del topk_ious, dynamic_ks, pos_idx

        # ------------------------------------------------------------#
        #   anchor_matching_gt  [fg_mask]
        # ------------------------------------------------------------#
        anchor_matching_gt = matching_matrix.sum(0)
        if (anchor_matching_gt > 1).sum() > 0:
            # ------------------------------------------------------------#
            #   当某一个特征点指向多个真实框的时候
            #   选取cost最小的真实框。
            # ------------------------------------------------------------#
            _, cost_argmin = torch.min(cost[:, anchor_matching_gt > 1], dim=0)#对于所有待匹配框对应多个真实框的这些，找到每个待匹配框与所有真实框的代价最小的真实框索引
            matching_matrix[:, anchor_matching_gt > 1] *= 0.0#清空该待匹配框的所有匹配标记；
            matching_matrix[cost_argmin, anchor_matching_gt > 1] = 1.0#仅保留代价最小的真实框匹配该锚框
            #实现了一个真实框对应多个匹配框，但一个匹配框只能对应一个真实框
        # ------------------------------------------------------------#
        #   fg_mask_inboxes  [fg_mask]
        #   num_fg为正样本的特征点个数
        # ------------------------------------------------------------#
        fg_mask_inboxes = matching_matrix.sum(0) > 0.0#筛选出最终的正样本锚框（被至少一个真实框匹配），物理意义：fg_mask_inboxes[j]=True表示第 j 个候选锚框是最终正样本，False则为负样本
        num_fg = fg_mask_inboxes.sum().item()#统计当前图片的最终正样本锚框总数

        # ------------------------------------------------------------#
        #   对fg_mask进行更新！！！！！！！！（注意这里）
        # ------------------------------------------------------------#
        fg_mask[fg_mask.clone()] = fg_mask_inboxes#对经粗筛得到的8400个正负样本标记进行修改，只留下最终正样本标记为true，其余均为false

        # ------------------------------------------------------------#
        #   获得特征点对应的物品种类
        # ------------------------------------------------------------#
        matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(0)#找到最终正样本锚框匹配的真实框的索引
        gt_matched_classes = gt_classes[matched_gt_inds]#将最终正样本锚框匹配的真实框的类别存入
        gt_matched_coplanar_labels = gt_coplanar_labels[matched_gt_inds]#最终正样本锚框匹配的真实框的共面标签
        pred_ious_this_matching = (matching_matrix * pair_wise_ious).sum(0)[fg_mask_inboxes]#此时的matching_matrix的第0个维度为所有真实框，第1个维度为所有精筛框，
        # 矩阵中值1代表该位置对应的真实框和精筛框成功匹配，0则不匹配，且每个精筛框只能匹配一个真实框，并且并非所有精筛框都有匹配；pred_ious_this_matching为筛选出的每个最终正样本和真实框的交并比，维度：[num_fg]
        return num_fg, gt_matched_classes, gt_matched_coplanar_labels,pred_ious_this_matching, matched_gt_inds


def weights_init(net, init_type='normal', init_gain=0.02):#权重初始化
    def init_func(m):#参数 m 代表神经网络中的单个层 / 模块（比如 Conv2d、BatchNorm2d），PyTorch 的 net.apply() 方法会遍历模型的所有模块，并把每个模块传入这个函数
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and classname.find('Conv') != -1:#检查当前模块是否有 weight（权重）属性，
            # classname.find('Conv') != -1：检查类名中是否包含 Conv 字符串（匹配所有卷积层，比如 Conv2d、ConvTranspose2d）
            if init_type == 'normal':
                torch.nn.init.normal_(m.weight.data, 0.0, init_gain)#将卷积层的权重数据初始化为均值为 0、标准差为 init_gain（默认 0.02） 的正态分布。
            elif init_type == 'xavier':
                torch.nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                torch.nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
        elif classname.find('BatchNorm2d') != -1:
            torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
            torch.nn.init.constant_(m.bias.data, 0.0)

    print('initialize network with %s type' % init_type)
    net.apply(init_func)
    #调用 PyTorch 模型的 apply() 方法，将 init_func 函数应用到模型的所有子模块上。
    #作用：遍历 net 中的每一层（卷积、BN、全连接等），逐个执行 init_func 的初始化逻辑。

#实现了动态调整神经网络优化器学习率的功能
#非 cos：等步长的阶梯式学习率（step decay）
#cos：带预热（warmup）的余弦退火学习率（YOLOX 风格）
def get_lr_scheduler(lr_decay_type, lr, min_lr, total_iters, warmup_iters_ratio=0.1, warmup_lr_ratio=0.1,
                     no_aug_iter_ratio=0.3, step_num=10):
    # lr_decay_type学习率衰减类型，支持"cos"（余弦退火） / 其他（阶梯衰减）;lr初始学习率（峰值学习率）;min_lr学习率的最小值（衰减的下限）
    # total_iters训练的总epoch数（总迭代次数）;warmup_iters_ratio预热阶段占总epoch的比例（默认 10 %）
    # warmup_lr_ratio预热起始学习率占初始lr的比例（默认10 %）;no_aug_iter_ratio最后无数据增强阶段占总epoch的比例（默认30 %）
    # step_num阶梯衰减的步数（默认10个阶梯）
    def yolox_warm_cos_lr(lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter, iters):
        #iters：当前训练的 epoch 数（输入参数）
        if iters <= warmup_total_iters:
            # lr = (lr - warmup_lr_start) * iters / float(warmup_total_iters) + warmup_lr_start
            lr = (lr - warmup_lr_start) * pow(iters / float(warmup_total_iters), 2) + warmup_lr_start
            #实际用的是二次函数预热（pow (...,2)）：学习率增长先慢后快，比线性更温和，避免初始学习率突变。
        elif iters >= total_iters - no_aug_iter:
            lr = min_lr#训练后期（最后 no_aug_iter 个 epoch），学习率固定为最小值 min_lr，稳定训练
        else:
            lr = min_lr + 0.5 * (lr - min_lr) * (
                    1.0 + math.cos(
                math.pi * (iters - warmup_total_iters) / (total_iters - warmup_total_iters - no_aug_iter))
            )#余弦衰减阶段：预热结束后、无增强阶段前的核心衰减逻辑,学习率从初始 lr 按余弦曲线平滑衰减到 min_lr
        return lr#返回当前epoch对应的学习率

    def step_lr(lr, decay_rate, step_size, iters):#（阶梯衰减核心逻辑）
        if step_size < 1:
            raise ValueError("step_size must above 1.")
        n = iters // step_size
        out_lr = lr * decay_rate ** n
        return out_lr

    if lr_decay_type == "cos":
        warmup_total_iters = min(max(warmup_iters_ratio * total_iters, 1), 3)
        warmup_lr_start = max(warmup_lr_ratio * lr, 1e-6)
        no_aug_iter = min(max(no_aug_iter_ratio * total_iters, 1), 15)
        func = partial(yolox_warm_cos_lr, lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter)
    else:
        decay_rate = (min_lr / lr) ** (1 / (step_num - 1))
        step_size = total_iters / step_num
        func = partial(step_lr, lr, decay_rate, step_size)

    return func

def set_optimizer_lr(optimizer, lr_scheduler_func, epoch):
    lr = lr_scheduler_func(epoch)#调用调度函数，计算当前 epoch 对应的学习率。
    for param_group in optimizer.param_groups:#遍历优化器的所有参数组（param_groups），将每个参数组的 lr 设置为计算出的学习率
        param_group['lr'] = lr
