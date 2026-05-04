import numpy as np
import torch
from torchvision.ops import nms, boxes

#边界框坐标校正，把模型输出的归一化坐标（基于 letterbox 填充后的输入尺寸）还原到原始图像的像素坐标
def yolo_correct_boxes(box_xy, box_wh, input_shape, image_shape, letterbox_image):

    box_yx = box_xy[..., ::-1]#输出的预测结果为640×640的输入尺寸下的归一化框坐标，即该坐标乘以640得到640×640尺寸下的像素坐标
    box_hw = box_wh[..., ::-1]
    input_shape = np.array(input_shape)## 模型输入尺寸（如640,640）
    image_shape = np.array(image_shape)# 裁剪后的尺寸

    if letterbox_image:

        new_shape = np.round(image_shape * np.min(input_shape/image_shape))
        offset = (input_shape - new_shape)/2./input_shape
        scale = input_shape/new_shape

        box_yx = (box_yx - offset) * scale
        box_hw *= scale

    box_mins = box_yx - (box_hw / 2.)
    box_maxes = box_yx + (box_hw / 2.)
    boxes1 = np.concatenate([box_mins[..., 0:1], box_mins[..., 1:2], box_maxes[..., 0:1], box_maxes[..., 1:2]], axis=-1)## 拼接成 [y_min, x_min, y_max, x_max] 格式
    boxes1 *= np.concatenate([image_shape, image_shape], axis=-1)## 乘以原始图像尺寸，从归一化坐标转换为像素坐标
    return boxes1

#解码 YOLO 模型原始输出，将 YOLO 模型输出的「相对网格的偏移值」转换为「归一化的绝对坐标」
def decode_outputs(outputs, input_shape):
    # outputs    [[1，num_classes + 4+1+1+1, 28, 28]
    #            [1，num_classes + 4+1+1+1, 14, 14]
    #            [1，num_classes + 4+1+1+1, 7, 7]]
    grids = []
    strides = []
    hw = [x.shape[-2:] for x in outputs]## 获取各尺度输出的特征图尺寸（如80x80,40x40,20x20）

    outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)# 拼接所有尺度的输出，并调整维度 [batch, num_anchors*h*w, num_attributes]

    #outputs[:, :, 4:] = torch.sigmoid(outputs[:, :, 4:])## 对类别概率进行sigmoid激活（YOLOv5/YOLOv8的输出格式）
    outputs[:, :, 4:5] = torch.sigmoid(outputs[:, :, 4:5])## 对置信度进行sigmoid激活（YOLOv5/YOLOv8的输出格式）
    outputs[:, :, 5:16] = torch.softmax(outputs[:, :, 5:16],dim=2)#类别分类
    outputs[:, :, 16:17] = torch.sigmoid(outputs[:, :, 16:17])#共面性，越高说明与其他点共面的可能性越大
    outputs[:, :, -1] = torch.sigmoid(outputs[:, :, -1])#不确定度
    for h, w in hw:

        grid_y, grid_x = torch.meshgrid([torch.arange(h), torch.arange(w)])
        # # 生成网格坐标 (h, w, 2) → (1, h*w, 2)

        grid = torch.stack((grid_x, grid_y), 2).view(1, -1, 2)
        shape = grid.shape[:2]

        grids.append(grid)
        strides.append(torch.full((shape[0], shape[1], 1), input_shape[0] / h)) # 计算步长

    grids = torch.cat(grids, dim=1).type(outputs.type())
    strides = torch.cat(strides, dim=1).type(outputs.type())# 拼接所有尺度的网格和步长

    outputs[..., :2] = (outputs[..., :2] + grids) * strides#解码预测偏移量得到预测的框坐标
    outputs[..., 2:4] = torch.exp(outputs[..., 2:4]) * strides#解码预测宽度和高度因子得到宽高

    outputs[..., [0,2]] = outputs[..., [0,2]] / input_shape[1]# 归一化到0-1范围（除以输入图像尺寸）
    outputs[..., [1,3]] = outputs[..., [1,3]] / input_shape[0]
    return outputs#[1,28*28+14*14+7*7,4+1+11+120+1]


def non_max_suppression(prediction, num_classes, input_shape, image_shape, letterbox_image, conf_thres=0.5, nms_thres=0.4):

    box_corner = prediction.new(prediction.shape)
    box_corner[:, :, 0] = prediction[:, :, 0] - prediction[:, :, 2] / 2
    box_corner[:, :, 1] = prediction[:, :, 1] - prediction[:, :, 3] / 2
    box_corner[:, :, 2] = prediction[:, :, 0] + prediction[:, :, 2] / 2
    box_corner[:, :, 3] = prediction[:, :, 1] + prediction[:, :, 3] / 2
    prediction[:, :, :4] = box_corner[:, :, :4]## 将 [x,y,w,h] 中心坐标转换为 [x1,y1,x2,y2] 左上角+右下角坐标
    
    output = [None for _ in range(len(prediction))]# 初始化输出（适配批量推理）

    for i, image_pred in enumerate(prediction):## 遍历每张图片的预测结果

        class_conf, class_pred = torch.max(image_pred[:, 5:5 + num_classes], 1, keepdim=True)# 获取每个预测框的最大类别置信度和对应的类别索引

        conf_mask = (image_pred[:, 4] * class_conf[:, 0] >= conf_thres).squeeze()# 计算综合置信度（目标置信度 * 类别置信度），过滤低置信度框

        if not image_pred.size(0):# 无有效预测框则跳过
            continue

        #detections = torch.cat((image_pred[:, :5], class_conf, class_pred.float()), 1)
        detections = torch.cat((image_pred[:, :5], class_conf, class_pred.float(),image_pred[:,16].unsqueeze(1),image_pred[:,-1].unsqueeze(1)), 1)
        # 拼接预测结果：[x1,y1,x2,y2, obj_conf, class_conf, class_idx,共面预测结果，不确定度]
        detections = detections[conf_mask]# 应用置信度过滤
        
        nms_out_index = boxes.batched_nms(
            detections[:, :4],
            detections[:, 4] * detections[:, 5],
            detections[:, 6],
            nms_thres,
        )#执行非极大值抑制（NMS）去除重复框

        output[i] = detections[nms_out_index]#保留NMS后的结果
        
        if output[i] is not None:
            output[i] = output[i].cpu().numpy()
            box_xy, box_wh = (output[i][:, 0:2] + output[i][:, 2:4])/2, output[i][:, 2:4] - output[i][:, 0:2]
            output[i][:, :4] = yolo_correct_boxes(box_xy, box_wh, input_shape, image_shape, letterbox_image)
    return output
