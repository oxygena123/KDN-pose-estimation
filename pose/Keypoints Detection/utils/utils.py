import numpy as np
from PIL import Image


def cvtColor(image):#确保输入图像是 RGB 格式
    if len(np.shape(image)) == 3 and np.shape(image)[2] == 3:
        return image 
    else:
        image = image.convert('RGB')
        return image 


def resize_image(image, size, letterbox_image):#图像缩放
    iw, ih  = image.size
    w, h    = size
    if letterbox_image:#是否保持比例缩放
        scale   = min(w/iw, h/ih)#计算最小缩放比
        nw      = int(iw*scale)#缩放后宽度
        nh      = int(ih*scale)#缩放后高度

        image   = image.resize((nw,nh), Image.BICUBIC)## 双三次插值缩放
        new_image = Image.new('RGB', size, (128,128,128))# 创建灰色背景的新图
        new_image.paste(image, ((w-nw)//2, (h-nh)//2))## 将缩放后的图粘贴到中心
    else:
        new_image = image.resize((w, h), Image.BICUBIC)
    return new_image


def get_classes(classes_path):#从 txt 文件读取类别名称（每行一个类别）
    with open(classes_path, encoding='utf-8') as f:
        class_names = f.readlines()
    class_names = [c.strip() for c in class_names]
    return class_names, len(class_names)


def preprocess_input(image):#图像归一化
    image /= 255.0
    image -= np.array([0.485, 0.456, 0.406])
    image /= np.array([0.229, 0.224, 0.225])
    return image


def get_lr(optimizer):#获得学习率
    for param_group in optimizer.param_groups:
        return param_group['lr']