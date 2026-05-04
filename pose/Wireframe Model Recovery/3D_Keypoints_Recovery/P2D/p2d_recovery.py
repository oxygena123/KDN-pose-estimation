#!/usr/bin/env python 
# -*- coding:utf-8 -*-

#计算3D坐标最优解，最佳3D坐标

import json
import numpy as np
import random
from scipy.optimize import dual_annealing

#标定相机内参和外参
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

    def K(self):#相机内参矩阵
        k = np.array([[self.fx, 0.0, self.cx],
                      [0.0, self.fy, self.cy],
                      [0.0, 0.0, 1.0]])
        return k


#获取2D坐标数据：位置
def get_p2d_data(path):
    name = []
    p2df = []
    with open(path, 'r') as f:
        data = json.load(f)
    for i in data:
        name.append(i)
        p2df.append(data[i])
    return name, p2df

#获取3D坐标数据：四元数、欧拉角
def get_p3d_data(path, p2d_name):#p2d_name：需要匹配位姿的2D 图片文件名列表（如['img000001.jpg', 'img000002.jpg']），是你实际加载的图片集文件名；
    p3df_q = []
    p3df_r = []
    with open(path, 'r') as f:
        #以只读模式打开path对应的 JSON 标注文件，使用with语句的核心优势是文件操作完成后自动关闭文件，避免手动写f.close()，防止文件句柄泄漏
        data = json.load(f)#将 JSON 文件中的字符串数据解析为Python 原生数据结构，data的每个元素都是一个字典
    for i in range(len(data)):
        if len(p3df_q) == len(p2d_name):#判断所挑选的不同视角的坐标个数为0，则直接结束循环。
            break
        if data[i]['filename'] not in p2d_name:#如果当前标注的文件名不在需要匹配的p2d_name列表中，执行continue（跳过本次循环，不处理该标注）；
            continue
        p3df_q.append(data[i]['q_vbs2tango'])
        p3df_r.append(data[i]['r_Vo2To_vbs_true'])
    return p3df_q, p3df_r #返回选择的不同视角的2d图像对应的由世界坐标系到相机坐标系的旋转四元数和平移向量

#旋转矩阵
def q_to_Rt(q, t):#将四元数转化为外参矩阵
    Rt0 = []
    for i in range(len(q)):
        w = q[i][0]
        x = q[i][1]
        y = q[i][2]
        z = q[i][3]
        Rti = np.arange(12, dtype=np.float64).reshape([3, 4])#创建一个3 行 4 列、数据类型为 64 位浮点数的 numpy 数组，作为第i张图片的外参矩阵容器
        Rti[0, 0] = 1-2*y*y-2*z*z
        Rti[0, 1] = 2*x*y-2*z*w
        Rti[0, 2] = 2*x*z+2*y*w
        Rti[1, 0] = 2*x*y+2*z*w
        Rti[1, 1] = 1-2*x*x-2*z*z
        Rti[1, 2] = 2*y*z-2*x*w
        Rti[2, 0] = 2*x*z-2*y*w
        Rti[2, 1] = 2*y*z+2*x*w
        Rti[2, 2] = 1-2*x*x-2*y*y#四元数转旋转矩阵的标准数学公式，计算 3×3 旋转矩阵
        for j in range(3):
            Rti[j][3] = t[i][j]
        Rt0.append(Rti)#将所有图片的外参矩阵都放到Rt0中
    return Rt0


def object(v):
    global B
    global count
    global p2d
    s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12 = v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14]
    x, y, z = v[0], v[1], v[2]
    los1 = np.linalg.norm(s1*np.array([p2d[count[0]][0], p2d[count[0]][1], 1.0]).reshape([3, 1])-np.dot(B[count[0]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los2 = np.linalg.norm(s2*np.array([p2d[count[1]][0], p2d[count[1]][1], 1.0]).reshape([3, 1])-np.dot(B[count[1]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los3 = np.linalg.norm(s3*np.array([p2d[count[2]][0], p2d[count[2]][1], 1.0]).reshape([3, 1])-np.dot(B[count[2]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los4 = np.linalg.norm(s4*np.array([p2d[count[3]][0], p2d[count[3]][1], 1.0]).reshape([3, 1])-np.dot(B[count[3]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los5 = np.linalg.norm(s5*np.array([p2d[count[4]][0], p2d[count[4]][1], 1.0]).reshape([3, 1])-np.dot(B[count[4]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los6 = np.linalg.norm(s6*np.array([p2d[count[5]][0], p2d[count[5]][1], 1.0]).reshape([3, 1])-np.dot(B[count[5]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los7 = np.linalg.norm(s7*np.array([p2d[count[6]][0], p2d[count[6]][1], 1.0]).reshape([3, 1])-np.dot(B[count[6]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los8 = np.linalg.norm(s8*np.array([p2d[count[7]][0], p2d[count[7]][1], 1.0]).reshape([3, 1])-np.dot(B[count[7]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los9 = np.linalg.norm(s9*np.array([p2d[count[8]][0], p2d[count[8]][1], 1.0]).reshape([3, 1])-np.dot(B[count[8]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los10 = np.linalg.norm(s10*np.array([p2d[count[9]][0], p2d[count[9]][1], 1.0]).reshape([3, 1])-np.dot(B[count[9]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los11 = np.linalg.norm(s11*np.array([p2d[count[10]][0], p2d[count[10]][1], 1.0]).reshape([3, 1])-np.dot(B[count[10]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    los12 = np.linalg.norm(s12*np.array([p2d[count[11]][0], p2d[count[11]][1], 1.0]).reshape([3, 1])-np.dot(B[count[11]], np.array([x, y, z, 1.0]).reshape([4, 1])))
    fx = los1+los2+los3+los4+los5+los6+los7+los8+los9+los10+los11+los12
    return fx


path_2d = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\1-10pointtxt\K3.json'      #2D数据
path_3d = 'train.json'      #3D坐标数据
camera = Camera()
B = []
p2d_name, p2d = get_p2d_data(path_2d)#p2d_name是图片文件名列表，p2d是对应文件名的 2D 像素点，在该代码中p2d只对应一个关键点在不同图片中的2d坐标
p3d_q, p3d_r = get_p3d_data(path_3d, p2d_name)#返回精心选择的二维图像对应的单位四元数和平移向量
Rt = q_to_Rt(p3d_q, p3d_r)#得到外参矩阵
for i in range(24):
    B.append(np.dot(camera.K(), Rt[i]))#B为每个二维图像对应的3×4 投影矩阵（B=K⋅Rt），且一共有24个不同视角的2d图像来估计某一关键点的三维坐标
# 优化参数设置
r_min, r_max = -1, 1
s_min, s_max = 0, 30

res = []
list = []
for i in range(24):#遍历 0-23，将视角索引添加到list，最终list=[0,1,2,...,23]，代表 24 个可选视角
    list.append(i)
bounds = [[r_min, r_max], [r_min, r_max], [r_min, r_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max], [s_min, s_max]]
#定义15维待优化参数的边界列表
best_solu = ''#best_solu：存储全局最优的 15 维参数向量（初始为空字符串）；
best_error = 99999#best_error：存储全局最优解对应的总重投影误差
while True:
    count = random.sample(list, 12)#从24个视角中随机选取12个，输出索引
    #调用 dual_annealing 函数进行优化，传入目标函数 object 和参数的边界 bounds
    result = dual_annealing(object, bounds)#优化结果字典，包含最优参数、最优损失、优化状态等关键信息（Scipy 优化器的标准输出）
    # 从优化结果中获取最优解的参数值
    solution = result['x']
    evaluation = object(solution)#计算重投影误差
    if evaluation < best_error:
        best_solu = solution
        best_error = evaluation
        print(count)
        print('Status : %s' % result['message'])#打印优化状态信息（如success表示优化成功，maxiter表示达到最大迭代次数）；
        print('Total Evaluations: %d' % result['nfev'])#print('Total Evaluations: %d' % result['nfev'])：打印目标函数的总调用次数（nfev=number of function evaluations），次数越多表示搜索越充分
        print('Solution: f(%s) = %.5f' % (solution, evaluation))