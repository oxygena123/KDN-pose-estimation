from random import sample, shuffle
from utils.utils import cvtColor , preprocess_input
import cv2
import numpy as np
from PIL import Image
from torch.utils.data.dataset import Dataset
import torch




#，主要用于 YOLO 目标检测模型的数据集加载，支持Mosaic 数据增强、常规数据增强、不同任务（reg / 其他）的数据预处理，还新增了生成 “共面标签” 的逻辑，最终返回预处理后的图像、目标框和共面标签
class YoloDataset(Dataset):
    def __init__(self, annotation_lines,coplanar_lines,input_shape, num_classes, epoch_length, mosaic, train, mosaic_ratio = 0.7, task='reg'):
        super(YoloDataset, self).__init__()#你看到的 super(YoloDataset, self).__init__() 是 Python 2.x 的写法，在 Python 3.x 中可以简化为更简洁的形式，效果完全一致：
        #super().__init__()
        self.annotation_lines   = annotation_lines# 标注行列表：每行是"图片路径 x1 y1 x2 y2 类别"格式，每行有一张图片的所有真实框数据（该真实框的坐标是相对于航天器标注框而言，）
        self.input_shape        = input_shape
        self.num_classes        = num_classes
        self.epoch_length       = epoch_length
        self.mosaic             = mosaic
        self.train              = train
        self.mosaic_ratio       = mosaic_ratio## Mosaic增强的启用轮数比例（前70%轮次用）
        self.coplanar_lines     = coplanar_lines##传入共面标签,         #[11,120]
        self.epoch_now          = -1
        self.length             = len(self.annotation_lines)
        self.task = task

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        index = index % self.length

        #---------------------------------------------------#
        #   训练时进行数据的随机增强
        #   验证时不进行数据的随机增强
        #---------------------------------------------------#
        if self.mosaic:
            if self.rand() < 0.5 and self.epoch_now < self.epoch_length * self.mosaic_ratio:#随机概率50% + 当前轮次 < 总轮数*0.7 → 满足则用Mosaic增强
                lines = sample(self.annotation_lines, 3)
                lines.append(self.annotation_lines[index])# 从标注列表中随机选3个样本 + 当前index的样本，共4个（Mosaic需要4张图拼接）
                shuffle(lines)
                image, box  = self.get_random_data_with_Mosaic(lines, self.input_shape)# 调用Mosaic增强函数，返回拼接后的图像和合并后的目标框
            else:
                image, box, coplanar_labels  = self.get_random_data(self.annotation_lines[index],self.coplanar_lines,self.input_shape, random = self.train)
        else:
            if self.task == 'reg':
                image, box,coplanar_labels    = self.get_random_data_from_paper(self.annotation_lines[index], self.coplanar_lines,self.coplanar_lines,self.input_shape, random = self.train)
            else:
                image, box, coplanar_labels  = self.get_random_data(self.annotation_lines[index],self.coplanar_lines,self.input_shape, random = self.train)
        image       = np.transpose(preprocess_input(np.array(image, dtype=np.float32)), (2, 0, 1))
        # 图像预处理：转numpy数组→预处理（归一化等）→转置通道（HWC→CHW，适配PyTorch）
        box         = np.array(box, dtype=np.float32)
        coplanar_labels = np.array(coplanar_labels, dtype=np.float32)
        if len(box) != 0:# 如果目标框非空（有检测目标），调整框的格式：从(x1,y1,x2,y2)→(cx,cy,w,h)，box[4]是类别id
            box[:, 2:4] = box[:, 2:4] - box[:, 0:2]
            box[:, 0:2] = box[:, 0:2] + box[:, 2:4] / 2

        # # 生成共面标签
        # coplanar_labels = self.generate_coplanar_labels(box)

        return image, box , coplanar_labels




    # def generate_coplanar_labels(self, boxes):
    #     # boxes: [x1, y1, x2, y2, class_id]
    #     coplanar_labels = []
    #     for i in range(len(boxes)):
    #         coplanar_label = []
    #         for j in range(len(boxes)):
    #             if i != j:
    #                 # 判断 boxes[i] 和 boxes[j] 是否共面
    #                 if self.is_coplanar(boxes[i], boxes[j]):
    #                     coplanar_label.append(1.0)
    #                 else:
    #                     coplanar_label.append(0.0)
    #             else:
    #                 continue
    #         coplanar_labels.append(coplanar_label)#coplanar_labels的每个元素是一个列表，第i个列表表示boxes[i]和其他所有boxes的共面性判断，为1则代表共面。为0则代表不共面
    #     return torch.tensor(coplanar_labels, dtype=torch.float32)#（原）
    #     #return np.array(coplanar_labels, dtype=np.float32)

    # def is_coplanar(self, box1, box2, threshold=50):
    # #def is_coplanar(self, box1, box2, threshold=0.5):
    #     # 实现共面判断逻辑
    #     # 这里可以使用简单的距离或角度判断
    #     # 例如：如果两个框的中心距离小于某个阈值，则认为它们共面
    #     center1 = [(box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2]
    #     center2 = [(box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2]
    #     distance = np.linalg.norm(np.array(center1) - np.array(center2))
    #     return distance < threshold  # 例如，阈值可以设置为50像素


    def rand(self, a=0, b=1):
        return np.random.rand()*(b-a) + a

    def get_random_data(self, annotation_line,coplanar_line,input_shape, jitter=.3, hue=.1, sat=0.7, val=0.4, random=True):
        line    = annotation_line.split(' ')#以任意空白字符分割，如空格，换行符，分割成为列表
        coplanar_label = np.array(coplanar_line).reshape(11,1)
        #------------------------------#
        #   读取图像并转换成RGB图像
        #------------------------------#
        image   = Image.open(line[0])#line[0]为图片文件路径
        image   = cvtColor(image)
        #------------------------------#
        #   获得图像的高宽与目标高宽
        #------------------------------#
        #iw, ih  = image.size
        h, w    = input_shape
        #------------------------------#
        #   获得预测框
        #------------------------------#
        #box     = np.array([np.array(list(map(int, box.split(',')))) for box in line[1:]])
        box     = np.array([np.array(list(map(int,box.split(',')))) for box in line[1:12]])#box的最终形状：(N,5)，N=11 是目标框数量，每一行是[x1, y1, x2, y2, 类别id]
        box     =np.concatenate((box, coplanar_label), axis=1)
        spacecraft_box = np.array(list(map(int, line[-1].split(','))))
        # 提取航天器框在原始图上的坐标
        sp_x1, sp_y1, sp_x2, sp_y2, sp_cls = spacecraft_box
        #   第一步：裁剪原始图 → 只保留航天器区域（核心！解决不匹配问题）
        # ------------------------------#
        image = image.crop((sp_x1, sp_y1, sp_x2, sp_y2))
        ciw, cih = image.size
        # 裁剪后，图像变成航天器区域，关键点坐标正好是相对于这个小图的局部坐标
        if not random:#验证模式不需要数据增强
            scale = min(w/ciw, h/cih)
            nw = int(ciw*scale)
            nh = int(cih*scale)
            dx = (w-nw)//2
            dy = (h-nh)//2

            #---------------------------------#
            #   将图像多余的部分加上灰条
            #---------------------------------#
            image       = image.resize((nw,nh), Image.BICUBIC)
            new_image   = Image.new('RGB', (w,h), (128,128,128))
            new_image.paste(image, (dx, dy))
            image_data  = np.array(new_image, np.float32)#缩放并补充至标准输入大小（224×224）

            #---------------------------------#
            #   对真实框进行调整
            #---------------------------------#
            if len(box)>0:
                np.random.shuffle(box)
                box[:, [0,2]] = box[:, [0,2]]*nw/ciw + dx
                box[:, [1,3]] = box[:, [1,3]]*nh/cih + dy#将标注真实框坐标转化到经缩放和padding后的640×640图像坐标系上
                box[:, 0:2][box[:, 0:2]<0] = 0
                box[:, 2][box[:, 2]>w] = w
                box[:, 3][box[:, 3]>h] = h# 限制坐标范围：小于0的设为0，大于输入尺寸的设为输入尺寸
                box_w = box[:, 2] - box[:, 0]
                box_h = box[:, 3] - box[:, 1]# 计算框的宽高，过滤掉宽/高小于1的无效框
                box = box[np.logical_and(box_w>1, box_h>1)] # discard invalid box
                box1 = box[:, :5]
                coplanar_label = box[:, 5:]
            return image_data, box1, coplanar_label
                
        #------------------------------------------#
        #   对图像进行缩放并且进行长和宽的扭曲
        #------------------------------------------#
        new_ar = ciw/cih * self.rand(1-jitter,1+jitter) / self.rand(1-jitter,1+jitter)
        # 随机调整长宽比：原始比例 * 随机系数（1-jitter~1+jitter）/ 随机系数 → 实现长宽扭曲
        scale = self.rand(.25, 2)# 随机缩放系数（0.25~2倍
        if new_ar < 1:
            nh = int(scale*h)
            nw = int(nh*new_ar)
        else:
            nw = int(scale*w)
            nh = int(nw/new_ar)
        image = image.resize((nw,nh), Image.BICUBIC) # 扭曲后缩放

        #------------------------------------------#
        #   将图像多余的部分加上灰条
        #------------------------------------------#
        dx = int(self.rand(0, w-nw))
        dy = int(self.rand(0, h-nh))
        new_image = Image.new('RGB', (w,h), (128,128,128))
        new_image.paste(image, (dx, dy))# 随机位置粘贴图像
        image = new_image

        #------------------------------------------#
        #   翻转图像
        #------------------------------------------#
        flip = self.rand()<.5 # 50%概率左右翻转
        if flip: image = image.transpose(Image.FLIP_LEFT_RIGHT)
        flip_2 = self.rand() < .5 # 50%概率上下翻转
        if flip_2: image = image.transpose(Image.FLIP_TOP_BOTTOM)
        
        beta = np.random.uniform(-25, 25)# 亮度偏移值（-25~25）
        alpha = np.random.uniform(0.5, 2.0)# 对比度系数（0.5~2倍）
        image_data = np.array(image, np.float32) * alpha + beta
        
        gaussion_noise = np.random.normal(loc=0.0, scale=25, size=image_data.shape)
        image_data = image_data + gaussion_noise
        image_data[image_data < 0] = 0.0
        image_data[image_data > 255] = 255.0

        #---------------------------------#
        #   对真实框进行调整
        #---------------------------------#
        if len(box)>0:
            np.random.shuffle(box)
            box[:, [0,2]] = box[:, [0,2]]*nw/ciw + dx
            box[:, [1,3]] = box[:, [1,3]]*nh/cih + dy
            if flip: box[:, [0,2]] = w - box[:, [2,0]]
            if flip_2: box[:, [1,3]] = h - box[:, [3,1]]
            box[:, 0:2][box[:, 0:2]<0] = 0
            box[:, 2][box[:, 2]>w] = w
            box[:, 3][box[:, 3]>h] = h
            box_w = box[:, 2] - box[:, 0]
            box_h = box[:, 3] - box[:, 1]
            box = box[np.logical_and(box_w>1, box_h>1)]
            box1 = box[:,:5]
            coplanar_label = box[:,5:]
            # print(box.shape)
            # print(coplanar_label.shape)
        return image_data, box1, coplanar_label
    
    
    def get_random_data_from_paper(self, annotation_line, coplanar_line,input_shape, jitter=.3, hue=.1, sat=0.7, val=0.4, random=True):
        line    = annotation_line.split()
        coplanar_label = np.array(coplanar_line)
        #------------------------------#
        #   读取图像并转换成RGB图像
        #------------------------------#
        image   = Image.open(line[0])
        image   = cvtColor(image)
        #------------------------------#
        #   获得图像的高宽与目标高宽
        #------------------------------#
        iw, ih  = image.size
        h, w    = input_shape
        #------------------------------#
        #   获得预测框
        #------------------------------#
        #box     = np.array([np.array(list(map(int,box.split(',')))) for box in line[1:]])#box为（N,5）
        box     = np.array([np.array(list(map(int,box.split(',')))) for box in line[1:12]])#box为（N,5）
        box = np.concatenate((box, coplanar_label), axis=1)
        gt_box = box[-1]#取出最后一个标注框作为「基准框」（后续裁剪会围绕这个框展开）
        box = box[:-1]#剩下的标注框作为「普通框」，后续会同步调整坐标
        spacecraft_box = np.array(list(map(int, line[-1].split(','))))
        # 提取航天器框在原始图上的坐标
        sp_x1, sp_y1, sp_x2, sp_y2, sp_cls = spacecraft_box
        #   第一步：裁剪原始图 → 只保留航天器区域（核心！解决不匹配问题）
        # ------------------------------#
        image = image.crop((sp_x1, sp_y1, sp_x2, sp_y2))
        ciw , cih=image.size
        # 裁剪后，图像变成航天器区域，关键点坐标正好是相对于这个小图的局部坐标
        if not random:# 关闭随机增强，执行固定规则的预处理
            xmin, ymin, xmax, ymax = gt_box[:4]
            xmin_, ymin_, xmax_, ymax_ = xmin, ymin, xmax, ymax
            wh_ratio = 0.5
            crop_w = xmax_ - xmin_
            crop_h = ymax_ - ymin_
            if crop_w > crop_h:
                ymin_ -= (crop_w - crop_h) * wh_ratio# 扩展裁剪框的高度，让裁剪框更接近正方形# 上边界上移
                ymax_ += (crop_w - crop_h) * (1 - wh_ratio)# 下边界下移
                xmin_ -= (xmax_ - xmin_) * 0.2 / 2# 额外扩展裁剪框的边界（各方向扩展10%）
                xmax_ += (xmax_ - xmin_) * 0.2 / 2
                ymin_ -= (ymax_ - ymin_) * 0.2 / 2
                ymax_ += (ymax_ - ymin_) * 0.2 / 2
            else:
                xmin_ -= (crop_h - crop_w) * wh_ratio
                xmax_ += (crop_h - crop_w) * (1 - wh_ratio)
                xmin_ -= (xmax_ - xmin_) * 0.2 / 2
                xmax_ += (xmax_ - xmin_) * 0.2 / 2
                ymin_ -= (ymax_ - ymin_) * 0.2 / 2
                ymax_ += (ymax_ - ymin_) * 0.2 / 2
            xmin_ = int(max(0, xmin_))
            ymin_ = int(max(0, ymin_))
            xmax_ = int(min(xmax_, 1920))
            ymax_ = int(min(ymax_, 1200))#限制裁剪框在原始坐标范围内
            image = image.crop((int(xmin_), int(ymin_), int(xmax_), int(ymax_)))# 裁剪图像到指定区域
            iw, ih = image.size
            dx = xmin - xmin_# 裁剪后基准框x坐标的偏移量（原xmin - 裁剪框左边界）
            dy = ymin - ymin_# 裁剪后基准框y坐标的偏移量（原ymin - 裁剪框上边界）
            box[:, [0,2]] += dx # 所有普通框的x1/x2加上x偏移量，同步坐标
            box[:, [1,3]] += dy
            scale = min(w / iw, h / ih)
            nw = int(iw * scale)
            nh = int(ih * scale)
            dx = (w - nw) // 2# x方向填充灰条的宽度（居中对齐）
            dy = (h - nh) // 2

            #---------------------------------#
            #   将图像多余的部分加上灰条
            #---------------------------------#
            image       = image.resize((nw,nh), Image.BICUBIC)
            new_image   = Image.new('RGB', (w,h), (128,128,128))
            new_image.paste(image, (dx, dy))
            image_data  = np.array(new_image, np.float32)

            #---------------------------------#
            #   对真实框进行调整
            #---------------------------------#
            if len(box)>0:
                np.random.shuffle(box)
                box[:, [0,2]] = box[:, [0,2]]*nw/iw + dx
                box[:, [1,3]] = box[:, [1,3]]*nh/ih + dy
                box[:, 0:2][box[:, 0:2]<0] = 0
                box[:, 2][box[:, 2]>w] = w
                box[:, 3][box[:, 3]>h] = h
                box_w = box[:, 2] - box[:, 0]
                box_h = box[:, 3] - box[:, 1]
                box = box[np.logical_and(box_w>1, box_h>1)] # discard invalid box
                box1 = box[:, :5]
                coplanar_label = box[:, 5:]
            return image_data, box1, coplanar_label
                
        #------------------------------------------#
        #   对图像进行缩放并且进行长和宽的扭曲
        #------------------------------------------#
        xmin, ymin, xmax, ymax = gt_box[:4]
        xmin_, ymin_, xmax_, ymax_ = xmin, ymin, xmax, ymax
        enlarge_factor = np.random.uniform(0, 0.5)
        wh_ratio = self.rand()
        crop_w = xmax_ - xmin_
        crop_h = ymax_ - ymin_
        if crop_w > crop_h:
            ymin_ -= (crop_w - crop_h) * wh_ratio
            ymax_ += (crop_w - crop_h) * (1 - wh_ratio)
        else:
            xmin_ -= (crop_h - crop_w) * wh_ratio
            xmax_ += (crop_h - crop_w) * (1 - wh_ratio)
        square_r = xmax_ - xmin_# 扩展后裁剪框的宽度
        xmin_ -= square_r * enlarge_factor / 2# 随机扩展裁剪框的四个边界（基于扩展因子）
        xmax_ += square_r * enlarge_factor / 2
        ymin_ -= square_r * enlarge_factor / 2
        ymax_ += square_r * enlarge_factor / 2
        xmin_ = int(max(0, xmin_))
        ymin_ = int(max(0, ymin_))
        xmax_ = int(min(xmax_, iw))
        ymax_ = int(min(ymax_, ih))
        dx = xmin - xmin_
        dy = ymin - ymin_
        box[:, [0,2]] += dx
        box[:, [1,3]] += dy
        image = image.crop((xmin_, ymin_, xmax_, ymax_))
        iw, ih = image.size
        
        new_ar = w / h
        scale = 1
        if new_ar < 1:
            nh = int(scale*h)
            nw = int(nh*new_ar)
        else:
            nw = int(scale*w)
            nh = int(nw/new_ar)
        image = image.resize((nw,nh), Image.BICUBIC)

        #------------------------------------------#
        #   将图像多余的部分加上灰条
        #------------------------------------------#
        dx = int(self.rand(0, w-nw))
        dy = int(self.rand(0, h-nh))
        new_image = Image.new('RGB', (w,h), (128,128,128))
        new_image.paste(image, (dx, dy))
        image = new_image

        #------------------------------------------#
        #   翻转图像
        #------------------------------------------#
        flip = self.rand()<.5
        if flip: image = image.transpose(Image.FLIP_LEFT_RIGHT)
        flip_2 = self.rand() < .5
        if flip_2: image = image.transpose(Image.FLIP_TOP_BOTTOM)
        
        beta = np.random.uniform(-25, 25)
        alpha = np.random.uniform(0.5, 2.0)
        image_data = np.array(image, np.float32) * alpha + beta
        
        gaussion_noise = np.random.normal(loc=0.0, scale=25, size=image_data.shape)
        image_data = image_data + gaussion_noise
        image_data[image_data < 0] = 0.0
        image_data[image_data > 255] = 255.0

        #---------------------------------#
        #   对真实框进行调整
        #---------------------------------#
        if len(box)>0:
            np.random.shuffle(box)
            box[:, [0,2]] = box[:, [0,2]]*nw/iw + dx
            box[:, [1,3]] = box[:, [1,3]]*nh/ih + dy
            if flip: box[:, [0,2]] = w - box[:, [2,0]]
            if flip_2: box[:, [1,3]] = h - box[:, [3,1]]
            box[:, 0:2][box[:, 0:2]<0] = 0
            box[:, 2][box[:, 2]>w] = w
            box[:, 3][box[:, 3]>h] = h
            box_w = box[:, 2] - box[:, 0]
            box_h = box[:, 3] - box[:, 1]
            box = box[np.logical_and(box_w>1, box_h>1)]
            box1 = box[:, :5]
            coplanar_label = box[:, 5:]
        return image_data, box1, coplanar_label
            
    def merge_bboxes(self, bboxes, cutx, cuty):
        merge_bbox = []
        for i in range(len(bboxes)):#循环四张图像
            for box in bboxes[i]:#对一张图像的所有真实框进行循环遍历，逐行遍历
                tmp_box = []
                x1, y1, x2, y2 = box[0], box[1], box[2], box[3]

                if i == 0:#第一张图位于拼接图像左上角，需对超出左上角的坐标进行裁剪修改
                    if y1 > cuty or x1 > cutx:
                        continue
                    if y2 >= cuty and y1 <= cuty:
                        y2 = cuty
                    if x2 >= cutx and x1 <= cutx:
                        x2 = cutx

                if i == 1:#第二张图位于左下角
                    if y2 < cuty or x1 > cutx:
                        continue
                    if y2 >= cuty and y1 <= cuty:
                        y1 = cuty
                    if x2 >= cutx and x1 <= cutx:
                        x2 = cutx

                if i == 2:#第三张图位于右下角
                    if y2 < cuty or x2 < cutx:
                        continue
                    if y2 >= cuty and y1 <= cuty:
                        y1 = cuty
                    if x2 >= cutx and x1 <= cutx:
                        x1 = cutx

                if i == 3:#第四张图位于右上角
                    if y1 > cuty or x2 < cutx:
                        continue
                    if y2 >= cuty and y1 <= cuty:
                        y2 = cuty
                    if x2 >= cutx and x1 <= cutx:
                        x1 = cutx
                tmp_box.append(x1)
                tmp_box.append(y1)
                tmp_box.append(x2)
                tmp_box.append(y2)
                tmp_box.append(box[-1])
                merge_bbox.append(tmp_box)
        return merge_bbox#返回一个列表，列表中每个元素也是一个列表，代表四张图片中所有真实框的坐标和类别

    def get_random_data_with_Mosaic(self, annotation_line, input_shape, jitter=0.3, hue=.1, sat=0.7, val=0.4):
        h, w = input_shape
        min_offset_x = self.rand(0.3, 0.7)
        min_offset_y = self.rand(0.3, 0.7)

        image_datas = [] 
        box_datas   = []
        index       = 0
        for line in annotation_line:
            #---------------------------------#
            #   每一行进行分割
            #---------------------------------#
            line_content = line.split()
            #---------------------------------#
            #   打开图片
            #---------------------------------#
            image = Image.open(line_content[0])
            image = cvtColor(image)
            
            #---------------------------------#
            #   图片的大小
            #---------------------------------#
            iw, ih = image.size
            #---------------------------------#
            #   保存框的位置
            #---------------------------------#
            box = np.array([np.array(list(map(int,box.split(',')))) for box in line_content[1:12]])
            #box = np.array([np.array(list(map(int, box.split(',')))) for box in line_content[1:]])
            
            #---------------------------------#
            #   是否翻转图片
            #---------------------------------#
            flip = self.rand()<.5
            if flip and len(box)>0:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                box[:, [0,2]] = iw - box[:, [2,0]]

            #------------------------------------------#
            #   对图像进行缩放并且进行长和宽的扭曲
            #------------------------------------------#
            new_ar = iw/ih * self.rand(1-jitter,1+jitter) / self.rand(1-jitter,1+jitter)
            scale = self.rand(.4, 1)
            if new_ar < 1:
                nh = int(scale*h)
                nw = int(nh*new_ar)
            else:
                nw = int(scale*w)
                nh = int(nw/new_ar)
            image = image.resize((nw, nh), Image.BICUBIC)

            #-----------------------------------------------#
            #   将图片进行放置，分别对应四张分割图片的位置
            #-----------------------------------------------#
            if index == 0:
                dx = int(w*min_offset_x) - nw
                dy = int(h*min_offset_y) - nh
            elif index == 1:
                dx = int(w*min_offset_x) - nw
                dy = int(h*min_offset_y)
            elif index == 2:
                dx = int(w*min_offset_x)
                dy = int(h*min_offset_y)
            elif index == 3:
                dx = int(w*min_offset_x)
                dy = int(h*min_offset_y) - nh
            
            new_image = Image.new('RGB', (w,h), (128,128,128))
            new_image.paste(image, (dx, dy))
            image_data = np.array(new_image)

            index = index + 1
            box_data = []
            #---------------------------------#
            #   对box进行重新处理
            #---------------------------------#
            if len(box)>0:
                np.random.shuffle(box)
                box[:, [0,2]] = box[:, [0,2]]*nw/iw + dx#iw为原始图像宽，nw为缩放后的图像宽
                box[:, [1,3]] = box[:, [1,3]]*nh/ih + dy
                box[:, 0:2][box[:, 0:2]<0] = 0
                box[:, 2][box[:, 2]>w] = w
                box[:, 3][box[:, 3]>h] = h
                box_w = box[:, 2] - box[:, 0]
                box_h = box[:, 3] - box[:, 1]
                box = box[np.logical_and(box_w>1, box_h>1)]
                box_data = np.zeros((len(box),5))
                box_data[:len(box)] = box
            
            image_datas.append(image_data)#将处理后的每张图片存入
            box_datas.append(box_data)#将每张图片的处理后的真实框坐标和类别存入；最终的box_datas存储了每张图像的所有真实框坐标和类别，共计四张图像

        #---------------------------------#
        #   将图片分割，放在一起
        #---------------------------------#
        cutx = int(w * min_offset_x)
        cuty = int(h * min_offset_y)

        new_image = np.zeros([h, w, 3])
        new_image[:cuty, :cutx, :] = image_datas[0][:cuty, :cutx, :]
        new_image[cuty:, :cutx, :] = image_datas[1][cuty:, :cutx, :]
        new_image[cuty:, cutx:, :] = image_datas[2][cuty:, cutx:, :]
        new_image[:cuty, cutx:, :] = image_datas[3][:cuty, cutx:, :]

        new_image       = np.array(new_image, np.uint8)
        #---------------------------------#
        #   对图像进行色域变换
        #   计算色域变换的参数
        #---------------------------------#
        #对一张RGB格式的图像进行色域随机变换，具体是在HSV色彩空间中对色调（Hue）、饱和度（Saturation）、明度（Value）三个通道分别应用随机的缩放系数，最后再转回RGB格式
        r               = np.random.uniform(-1, 1, 3) * [hue, sat, val] + 1# r是3个随机数，范围在 [1-hue, 1+hue]、[1-sat, 1+sat]、[1-val, 1+val] 之间
        #---------------------------------#
        #   将图像转到HSV上
        #---------------------------------#
        hue, sat, val   = cv2.split(cv2.cvtColor(new_image, cv2.COLOR_RGB2HSV))
        dtype           = new_image.dtype
        #---------------------------------#
        #   应用变换
        #---------------------------------#
        x       = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

        new_image = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        new_image = cv2.cvtColor(new_image, cv2.COLOR_HSV2RGB)

        #---------------------------------#
        #   对框进行进一步的处理
        #---------------------------------#
        new_boxes = self.merge_bboxes(box_datas, cutx, cuty)

        return new_image, new_boxes

# DataLoader中collate_fn使用
def yolo_dataset_collate(batch):
    images = []
    bboxes = []
    coplanar_labels = []  # 添加共面标签列表
    for img, box,coplanar_label in batch:
        images.append(img)
        bboxes.append(box)
        # coplanar_label_np = coplanar_label.cpu().numpy()  # 转为纯float32 numpy数组
        # coplanar_labels.append(coplanar_label_np)  # 列表中存的是数值数组，而非tensor
        coplanar_labels.append(coplanar_label)  # 添加共面标签（原）
    images = np.array(images)
    #bboxes = np.array(bboxes)
    #coplanar_labels = np.array(coplanar_labels, dtype=np.float32)
    #coplanar_labels = np.array(coplanar_labels)  # 将共面标签转换为numpy数组(原)
    return images, bboxes,coplanar_labels# 返回图像、框和共面标签


