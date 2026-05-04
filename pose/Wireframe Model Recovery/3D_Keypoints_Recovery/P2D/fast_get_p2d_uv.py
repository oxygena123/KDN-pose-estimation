#!/usr/bin/env python 
# -*- coding:utf-8 -*-

#将3D关键点投影到2D图像上，并在图像上绘制这些关键点的位置

import numpy as np
import cv2
import json
import os

#相机参数
class Camera:
    def __init__(self):
        self.f_x = float(0.0176)  # m
        self.f_y = float(0.0176)  # m
        self.cx = float(960)
        self.cy = float(600)
        self.du = float(5.86e-6)  # m
        self.dv = float(5.86e-6)  # m
        self.fx = self.f_x/self.du
        self.fy = self.f_y/self.dv

    def K(self):
        k = np.array([[self.fx, 0.0, self.cx],
                      [0.0, self.fy, self.cy],
                      [0.0, 0.0, 1.0]])
        return k

#将四元数 q 转换为一个3x4的旋转矩阵 Rti
#输出 Rti 可以用于将三维空间中的点从一个坐标系转换到另一个坐标系，通过矩阵乘法实现
def q_to_Rt0(q, t):
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    Rti = np.arange(12, dtype=np.float64).reshape([3, 4])
    Rti[0, 0] = 1-2*y*y-2*z*z
    Rti[0, 1] = 2*x*y-2*z*w
    Rti[0, 2] = 2*x*z+2*y*w
    Rti[1, 0] = 2*x*y+2*z*w
    Rti[1, 1] = 1-2*x*x-2*z*z
    Rti[1, 2] = 2*y*z-2*x*w
    Rti[2, 0] = 2*x*z-2*y*w
    Rti[2, 1] = 2*y*z+2*x*w
    Rti[2, 2] = 1-2*x*x-2*y*y
    for j in range(3):
        Rti[j][3] = t[j]
    return Rti


#path_p3d = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\3D_Keypoints_Recovery\P2D\train.json'             #speed数据集给出
path_p3d=r'D:\deep-learning\positionmeasure\speed\real.json'
path_recov_p3d = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\k_location.txt'
K_3D = {}
camera = Camera()
can_point = []
name = []
p3d_q = []
p3d_r = []
with open(path_recov_p3d, 'r') as f:
    data = f.readlines()
    for i in data:
        Ki = i.split(' ')[0]
        K_xyz = eval(i.split(' ')[1])
        K_3D[Ki] = K_xyz
with open(path_p3d, 'r') as f:
    data = json.load(f)
    for i in data:
        name.append(i['filename'])
        p3d_q.append(i['q_vbs2tango'])
        p3d_r.append(i['r_Vo2To_vbs_true'])
K_info = {}
#label_txt_path=r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\real_box.txt"
#save_picture_path =r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\showkeypointpicture"
yolobox_path = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Satellite Detection\real.txt"
#ind=0
yoloboxes=[]
with open(yolobox_path , 'r') as f:
    for line in f.readlines():
        line = line.strip()
        if not line:
            continue
        box_str= line.split(' ')[3]
        yoloboxes.append(box_str)
for img_name in name:#对所有3d标注过的图像遍历
    #存储每个图像中三维点的二维投影坐标
    K_2D = {}
    boxes = {}
    img = cv2.imread(os.path.join(r'D:\deep-learning\positionmeasure\speed\images\real', img_name))
    img_index = name.index(img_name)
    rt = q_to_Rt0(p3d_q[img_index], p3d_r[img_index])
    #将 rt 矩阵展平成一维数组，并复制该数组
    rt = rt.flatten().copy()
    if img_name=="img000187real.jpg":
        k=0
    else:
        k=k+1
    x1, y1, x2, y2 = yoloboxes[k].split(',')
    x1, y1, x2, y2 = map(float, [x1, y1, x2, y2])
    scale = max(abs(x2 - x1), abs(y2 - y1))
    scale_factor = round(scale * 0.025)
    guanjiandian=0
    for i in K_3D.keys():
        x, y, z = K_3D[i]
        #计算三维点在二维图像上的投影坐标 u 和 v，可自行推导
        u = (x*camera.fx*rt[0]+x*camera.cx*rt[8]+
            y*camera.fx*rt[1]+y*camera.cx*rt[9]+
            z*camera.fx*rt[2]+z*camera.cx*rt[10]+
            camera.fx*rt[3]+camera.cx*rt[11])/(x*rt[8]+y*rt[9]+z*rt[10]+rt[11])
        v = (x*camera.fy*rt[4]+x*camera.cy*rt[8]+
            y*camera.fy*rt[5]+y*camera.cy*rt[9]+
            z*camera.fy*rt[6]+z*camera.cy*rt[10]+
            camera.fy*rt[7]+camera.cy*rt[11])/(x*rt[8]+y*rt[9]+z*rt[10]+rt[11])
        #将计算得到的浮点数坐标转换为整数
        u, v = int(u), int(v)
        #将计算得到的二维坐标存储在字典 K_2D 中
        K_2D[i] = [u, v]
        boxes[i] = [u-scale_factor,v-scale_factor,u+scale_factor,v+scale_factor,guanjiandian]
        guanjiandian+=1
    # line_prefix = f"./train/{img_name}"
    # boxes_str_list = []
    # for box_vals in boxes.values():
    #     # 将列表转为逗号分隔的字符串
    #     box_str = ",".join(map(str, box_vals))
    #     boxes_str_list.append(box_str)
    # # 合并前缀和所有框信息（空格分隔）
    # line_content = f"{line_prefix} {' '.join(boxes_str_list)}"
    # with open(label_txt_path, "a", encoding="utf-8") as f:
    #     f.write(line_content + "\n")  # 末尾加换行符
        #格式化字符串，用于显示三维点的坐标
    #     xyz = "%f,%f,%f" % (x, y, z)#%f是浮点数格式化符，默认保留6 位小数
    #     cv2.circle(img, (u, v), 1, (0, 255, 255), thickness=3)#调用 OpenCV 的circle函数绘制圆形，所有坐标 / 尺寸参数需为整数
    #     #1代表圆形的像素半径，(0, 255, 255)圆形的颜色（OpenCV 中为BGR 通道顺序）；thickness：3像素线宽
    #     cv2.putText(img, xyz, (u, v), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 255, 255), thickness=1)
    #     cv2.imshow("image", img)
    #     #cv2.waitKey(0)
    # cv2.imwrite(os.path.join(save_picture_path,img_name), img)
    # ind+=1
    # if ind>100:
    #     break
    K_info[img_name] = K_2D#保存每张图片的所有2d投影坐标，构成一个字典，每个元素又是一个字典，包含从k1到k11的所有点的2d坐标
with open(r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\real_bbox.json', 'w') as f:
    json.dump(K_info, f)


