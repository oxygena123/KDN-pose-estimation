import colorsys
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import ImageDraw, ImageFont

from nets.yolo import YoloBody
from utils.utils import cvtColor, get_classes, preprocess_input, resize_image
from utils.utils_bbox import decode_outputs, non_max_suppression

class YOLO(object):
    _defaults = {
        #"model_path": 'logs20240530/ep232-loss4.648-val_loss5.948.pth',
        "model_path": 'ep300-loss2.957-val_loss2.521.pth',
        "classes_path": 'model_data/point_classes.txt',

        "input_shape": [224, 224],

        "phi": 's',

        "confidence": 0.0,

        "nms_iou": 0.3,

        "letterbox_image": True,#是否保持图片比例缩放，填充黑边

        "cuda": True,
    }

    # _defaults 是【类属性】—— 属于整个YOLO类，所有实例共享，访问方式是 YOLO._defaults 或 self._defaults
    #把 _defaults 定义为类属性，是让所有 YOLO 实例共享这一份默认配置，更高效

    @classmethod
    def get_defaults(cls, n):
        if n in cls._defaults:
            return cls._defaults[n]
        else:
            return "Unrecognized attribute name '" + n + "'"

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)

        self.class_names, self.num_classes = get_classes(self.classes_path)

        hsv_tuples = [(x / self.num_classes, 1., 1.) for x in range(self.num_classes)]
        self.colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
        self.colors = list(map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)), self.colors))#为每个类别框设置不同的颜色
        self.generate()# 调用generate方法加载模型

    def generate(self):
        self.net = YoloBody(self.num_classes, self.phi)#主要检测网络设置
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net.load_state_dict(torch.load(self.model_path, map_location=device))#加载训练权重
        self.net = self.net.eval()#设为评估模式
        print('{} model, and classes loaded.'.format(self.model_path))

        if self.cuda:
            self.net = nn.DataParallel(self.net)
            self.net = self.net.cuda()

    def detect_image(self, image, crop = False):
        image_shape = np.array(np.shape(image)[0:2])

        image = cvtColor(image)

        image_data = resize_image(image, (self.input_shape[1],self.input_shape[0]), self.letterbox_image)#将裁剪后的图像又缩放到224×224大小

        image_data = np.expand_dims(np.transpose(preprocess_input(np.array(image_data, dtype='float32')), (2, 0, 1)), 0)
        #将输入图像转为numpy数组之后进行归一化，然后改为CHW维度格式，最终添加一个batch维度在第一维
        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            outputs = self.net(images)
            outputs = decode_outputs(outputs, self.input_shape)#对yolo模型的偏移值预测进行解码并计算归一化坐标（是224×224的归一化坐标）（中心坐标和宽高），类别得分同样进行sigmoid激活

            results = non_max_suppression(outputs, self.num_classes, self.input_shape,
                        image_shape, self.letterbox_image, conf_thres=self.confidence, nms_thres=self.nms_iou)
            #对预测框进行低置信度过滤以及非极大抑制，并将模型输出的归一化坐标转为原始图像的像素坐标，输出为[框的个数，（y_min, x_min, y_max, x_max（原始图像坐标），目标置信度，类别置信度，对应类别索引，1维共面标签，不确定度）]
            #results = [array(shape=(M, 128), dtype=np.float32)]  # M为检测到的目标数量,results为一个列表
            if results[0] is None:
                return image
            # # 定义存储结果的变量（单张图中每个框对应的高置信共面标签索引）
            # coplanar_high_conf_indices = []
            # # 2. 提取单张图所有框的120维共面标签（转为tensor方便计算）
            # # 维度：[num_boxes, 120]
            # coplanar_labels = torch.tensor(results[0][:, 7:127], dtype=torch.float32)
            # # 3. 遍历每个预测框，提取>0.7的共面标签索引
            # for box_idx in range(len(coplanar_labels)):
            #     # 筛选当前框中预测值>0.7的共面标签索引
            #     # where返回元组，[0]取索引数组，tolist()转为列表（方便后续使用）
            #     high_conf_idx = torch.where(coplanar_labels[box_idx] > 0.7)[0].tolist()
            #     # 将当前框的索引结果加入列表
            #     coplanar_high_conf_indices.append(high_conf_idx)
            top_label = np.array(results[0][:, 6], dtype='int32')
            top_conf = results[0][:, 4] * results[0][:, 5]
            top_boxes = results[0][:, :4]
            top_coplanar_labels = results[0][:, 7]
            top_uncertainty = results[0][:, -1]
        # 设置绘制字体和检测框厚度
        font = ImageFont.truetype(font='model_data/simhei.ttf', size=np.floor(3e-2 * image.size[1] + 0.5).astype('int32'))
        thickness = int(max((image.size[0] + image.size[1]) // np.mean(self.input_shape), 1))
        draw = ImageDraw.Draw(image)  # 仅创建一次Draw对象，所有框都画在这张图上
        if crop:# 如果开启裁剪，保存检测到的目标区域
            for i, c in list(enumerate(top_label)):
                top, left, bottom, right = top_boxes[i]
                top = max(0, np.floor(top).astype('int32'))
                left = max(0, np.floor(left).astype('int32'))
                bottom = min(image.size[1], np.floor(bottom).astype('int32'))
                right = min(image.size[0], np.floor(right).astype('int32'))

                dir_save_path = "img_crop"
                if not os.path.exists(dir_save_path):
                    os.makedirs(dir_save_path)
                crop_image = image.crop([left, top, right, bottom])
                crop_image.save(os.path.join(dir_save_path, "crop_" + str(i) + ".png"), quality=95, subsampling=0)
                print("save crop_" + str(i) + ".png to " + dir_save_path)

        lines = ''
        for i, c in list(enumerate(top_label)):#对一张图上的每个最终预测框进行遍历绘制
            predicted_class = self.class_names[int(c)]
            box = top_boxes[i]
            score = top_conf[i]
            uncertainty = top_uncertainty[i]
            coplanar = top_coplanar_labels[i]#是个列表
            #coplanar = ' '.join(str(a) for a in coplanar)
            print("Label: {}, Box: {}, Score: {}".format(predicted_class, box, score))

            if score <= 0.3:
                continue

            top, left, bottom, right = box

            top = max(0, np.floor(top).astype('int32'))
            left = max(0, np.floor(left).astype('int32'))
            bottom = min(image.size[1], np.floor(bottom).astype('int32'))
            right = min(image.size[0], np.floor(right).astype('int32'))

            # 确保边界框坐标正确
            #print("Top: {}, Left: {}, Bottom: {}, Right: {}".format(top, left, bottom, right))

            label = 'b\'{} {:.2f}\''.format(predicted_class, score)
            #draw = ImageDraw.Draw(image)
            #label_size = draw.textsize(label, font)
            #label = label.encode('utf-8')
            #print(label, top, left, bottom, right)
            #lines += ' ' + str(label) + ' ' + str(top) + ' ' + str(left) + ' ' + str(bottom) + ' ' + str(right)#将每个框的最终坐标和类别置信度存入lines中
            lines += ' ' + label + ' ' + str(left) + ' ' + str(top) + ' ' + str(right) + ' ' + str(bottom) + ' ' + "{:.2f}".format(coplanar)+ ' '+ "{:.2f}".format(uncertainty) #将每个框的最终坐标和类别置信度存入lines中
        #     if top - label_size[1] >= 0:
        #         text_origin = np.array([left, top - label_size[1]])
        #     else:
        #         text_origin = np.array([left, top + 1])
        #
        #     for i in range(thickness):# 绘制检测框（按厚度多次绘制，增加线条宽度）
        #         draw.rectangle([left + i, top + i, right - i, bottom - i], outline=self.colors[c])
        #     draw.rectangle([tuple(text_origin), tuple(text_origin + label_size)], fill=self.colors[c])# 绘制标签背景框（填充类别对应的颜色
        #     draw.text(text_origin, str(label, 'UTF-8'), fill=(0, 0, 0), font=font)# 绘制标签文字（黑色字体）
        # del draw

        return image, lines#返回画框后的图像和一张图像上的所有最终预测框的坐标和类别置信度信息