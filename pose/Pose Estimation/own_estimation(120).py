import json
import os
#from itertools import combinations
import itertools
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib
import time
from PIL import Image

matplotlib.use("Agg")

#真实
gt_rt_path = r'D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\Spacecrafts-6D-Pose-Estimation-main\Pose Estimation\speed\train.json'
#获得的二维点
gt_p2d_path = r'D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\Spacecrafts-6D-Pose-Estimation-main\Wireframe Model Recovery\2D_Reproject\K2D_uv.json'

with open(gt_rt_path, 'r') as f:
    gt_rt = json.load(f)#每个元素是一个字典
with open(gt_p2d_path, 'r') as f:
    gt_p2d = json.load(f)

#误差
def get_error(image_name_, r_, t_):
    if r_[-1] < 0:
        r_ = -r_
    global gt_rt
    for gt in gt_rt:
        if gt['filename'] == image_name_:
            break
    r_gt = np.array(gt['q_vbs2tango'][-3:]) / gt['q_vbs2tango'][0]#计算真实的旋转方向矢量，
    t_gt = np.array(gt['r_Vo2To_vbs_true'])
    error_position = np.linalg.norm(t_gt - t_) / np.linalg.norm(t_)#平移误差，np.linalg.norm计算二范数
    # error_position = error_position if error_position >= 0.002173 * np.linalg.norm(t_gt) else 0
    error_orientation = 2 * np.arccos(np.abs(np.dot(r_gt, r_) / (np.linalg.norm(r_gt) * np.linalg.norm(r_))))#求真实方向矢量与预测方向矢量的夹角
    # error_orientation = error_orientation if error_orientation >= 0.169 * 2 * np.pi / 360 else 0
    return error_position, error_orientation

difficult_str = 'img007499.jpg'

#关键点检测结果
regression_test = 'satellite_regression_test_s224_0threshold_best_bydet_0179.txt'
#航天器检测结果
detection_test = r'D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\Spacecrafts-6D-Pose-Estimation-main\Satellite Detection\satellite_regression_test_best.txt'
#共面真实标签
coplanar_labels = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\sequence.txt'
bad_bygt = []
bad_bydet = ['img009756.jpg', 'img012553.jpg', 'img012157.jpg']
regression_gt = []
regression_pred = []
regression_template = {'K1': None, 'K2': None, 'K3': None, 'K4': None, 'K5': None,
                       'K6': None, 'K7': None, 'K8': None, 'K9': None, 'K10': None, 'K11': None}
detection_pred = []
coplanar_data = []
with open(regression_test, 'r') as f:
    regression_lines = f.readlines()
with open(detection_test, 'r') as f:
    detection_lines = f.readlines()
with open(coplanar_labels, 'r') as f:
    coplanar_lines = f.readlines()
    for line in coplanar_lines:
        coplanar_data.append(eval(line.strip()))
boxes_gt = []
boxes_det = []
for line in detection_lines:
    line = line.strip().split(' ')#line为一个列表，包含一行由空格分开的元素
    boxes_gt.append(eval(line[1])[:4])#boxes_gt存储每个图片的航天器标注真实框坐标如509,556,1434,1002
    if len(line) == 8:
        ymin, xmin, ymax, xmax = line[-4:]#获取由yolo预测的航天器位置
    else:
        xmin = ymin = 0
        xmax = 1920
        ymax = 1200
    # ymin, xmin, ymax, xmax = line[-4:]
    # xmin, ymin, xmax, ymax = eval(line[-1])[:4]
    boxes_det.append([int(xmin), int(ymin), int(xmax), int(ymax)])
boxes = boxes_det#存储相对于原始图像的预测航天器坐标

new_path_1 = r'D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\Spacecrafts-6D-Pose-Estimation-main\Pose Estimation\speed\images\train'
# count = 0
# points_r = [1, 6, 6, 1, 5, 1, 1]
# points_t = [2, 10, 10, 2, 8, 2, 2]
# points_r_real = [6, 6, 6, 6, 6, 1, 1]
# points_t_real = [10, 10, 10, 10, 10, 2, 2]
c = 0
for line in regression_lines:
    box = boxes[regression_lines.index(line)]
    line = line.strip().split(' ')
    image_name = line[0].split('/')[-1]#获取图片名

    # new_w, new_h = 224, 224
    # xmin, ymin, xmax, ymax = box[:4]#每张图片的由yolo预测的航天器框坐标
    # xmin_, ymin_, xmax_, ymax_ = box[:4]
    # crop_w = xmax_ - xmin_
    # crop_h = ymax_ - ymin_#要裁剪的大小
    # wh_ratio = 0.5
    # if crop_w > crop_h:#扩大裁剪框，并尽量扩大为正方形
    #     ymin_ -= (crop_w - crop_h) * wh_ratio
    #     ymax_ += (crop_w - crop_h) * (1 - wh_ratio)
    #     xmin_ -= (xmax_ - xmin_) * 0.2 / 2
    #     xmax_ += (xmax_ - xmin_) * 0.2 / 2
    #     ymin_ -= (ymax_ - ymin_) * 0.2 / 2
    #     ymax_ += (ymax_ - ymin_) * 0.2 / 2
    # else:
    #     xmin_ -= (crop_h - crop_w) * wh_ratio
    #     xmax_ += (crop_h - crop_w) * (1 - wh_ratio)
    #     xmin_ -= (xmax_ - xmin_) * 0.2 / 2
    #     xmax_ += (xmax_ - xmin_) * 0.2 / 2
    #     ymin_ -= (ymax_ - ymin_) * 0.2 / 2
    #     ymax_ += (ymax_ - ymin_) * 0.2 / 2
    # xmin_ = int(max(0, xmin_))
    # ymin_ = int(max(0, ymin_))
    # xmax_ = int(min(xmax_, 1920))
    # ymax_ = int(min(ymax_, 1200))
    # #crop_image = ori_image[ymin_:ymax_, xmin_:xmax_]
    # crop_w = xmax_ - xmin_
    # crop_h = ymax_ - ymin_
    # dx_ = xmin - xmin_
    # dy_ = ymin - ymin_
    # scale = min(new_w / crop_w, new_h / crop_h)#224的尺度和裁剪大小比较，选较小的比例
    # nw = int(crop_w * scale)
    # nh = int(crop_h * scale)
    # dx = (new_w - nw) // 2#宽度方向的偏移量
    # dy = (new_h - nh) // 2#高度方向的偏移量
    # left, top = xmin_, ymin_
    # right, bottom = xmax_, ymax_

    regression_template = {'image_name': None, 'K1': None, 'K2': None, 'K3': None, 'K4': None, 'K5': None,
                           'K6': None, 'K7': None, 'K8': None, 'K9': None, 'K10': None, 'K11': None}
    regression_template['image_name'] = image_name
    for i in range(len(line)):#这里的line已经是被空格拆开后的列表了
        if 'b\'' in line[i]:#判断字符串中是否有  b',这里的\'为转义字符，其本身含义就是“'”
            coplanar = []
            point_class = line[i].split('\'')[1]
            if point_class == 'satellite':
                continue
            score = float(line[i+1].replace('\'', ''))#获取每个关键点的预测置信度
            # y = (float(line[i+2]) + float(line[i+4]))/2 + top
            # x = (float(line[i+3]) + float(line[i+5]))/2 + left
            x = (float(line[i + 2]) + float(line[i + 4])) / 2
            y = (float(line[i + 3]) + float(line[i + 5])) / 2
            uncertainty = float(line[i+6])
            if uncertainty >0.5:
                continue
            m=i+7
            if 'b\'' in line[i+7]:
                coplanar = []
            else:
                while('b\''  not in line[m]):
                    coplanar.append(int(line[m]))
                    m+=1
            if regression_template[point_class] is None or regression_template[point_class][2] < score:
                regression_template[point_class] = [x, y, score, uncertainty, coplanar]
    regression_pred.append(regression_template)#每张图片作为一个字典被存入regression_pred列表中，每个字典包括图片名称，每一类的最大置信度关键点对应预测框的中心坐标及置信度得分


'''根据预测的关键点计算出位姿'''
score_t_100 = []
refuse_num = []
for threshold in range(1):
    threshold /= 100
    threshold = 0.5
    pred_pose = []
    refuse_pic = []
    # threshold = 0.5
    point3s = np.array(
                       [[0.306, -0.58, 0.254],
                        [0.544, 0.490, 0.254],
                        [-0.54, 0.487, 0.253],
                        [0.37, -0.383, 0.321],
                        [0.3635, 0.385, 0.317],
                        [-0.3658, 0.3845, 0.32],
                        [-0.3655, -0.384, 0.321],
                        [0.368, -0.264, 0.0003],
                        [0.3686, 0.3033, -0.00135],
                        [-0.367, 0.301, -0.00182],
                        [-0.368, -0.264, 0.00116]], dtype=np.double)#11个关键点的3d真实坐标

    # point3s = np.array(
    #                    [[0.449, 1.178, 0.973],
    #                     [0.420, 0.851, 0.974],
    #                     [-0.808, 1.145, 0.977],
    #                     [-0.44, 1.077, 1.031],
    #                     [-0.783, 0.822, 0.977]],dtype=np.double)

    class Camera:
        def __init__(self):
            self.f_x = float(0.0176)  # x轴方向焦距 m
            self.f_y = float(0.0176)  # y轴方向焦距 m
            self.cx = float(960)      # x轴方向像素偏移
            self.cy = float(600)      # y轴方向像素偏移
            self.du = float(5.86e-6)  # 沿 X 轴方向像素宽度m
            self.dv = float(5.86e-6)  # 沿 Y 轴方向像素宽度m
            self.fx = self.f_x/self.du
            self.fy = self.f_y/self.dv

        def K(self):
            k = np.array([[self.fx, 0.0, self.cx],
                          [0.0, self.fy, self.cy],
                          [0.0, 0.0, 1.0]])
            return k

        # def K(self):
        #     k = np.array([[8553.64605107739, 0.0, 1105.7471348627382],
        #                   [0.0, 8558.667158403417, 500.0017512032675],
        #                   [0.0, 0.0, 1.0]])
        #     return k

    # camera_matrix:
    #     - - 8553.64605107739
    #       - 0.0
    #       - 1105.7471348627382
    #     - - 0.0
    #       - 8558.667158403417
    #       - 500.0017512032675
    #     - - 0.0
    #       - 0.0
    #       - 1.0
    #     camera_u: 1080
    #     camera_v: 1920

    #像元大小：2.9um✖️2.9um

    # dist_coeff:
    #     - - 0.5530127738567122
    #     - -100.57999586296323
    #     - -0.00777375641781221
    #     - 0.01292671707587358
    #     - -0.30783112490348913


    camera = Camera()
    dist = None

    for j in range(len(regression_pred)):
        error_list = []
        for topk in [7]:        #从七个点中找五个非共面点求解，循环里的数字就确定了该位姿求解算法用到的最大点个数
            reg_pred = regression_pred[j]#一张图片的预测关键点字典，keys：{image_name,K1,K2,....,K11}，所有点每个的value：{x，y,score,uncertainty,coplanar},其中coplanar是个包含共面索引的列表
            points_3d = []
            points_2d = []
            score = []
            coplanar = []
            combinations_data=[]
            point_idx=[]
            image_name = detection_lines[j].split(' ')[0].split('/')[-1]
            for i in range(11):
                pred = list(reg_pred.values())[i+1]#从一张图的预测关键点字典循环提取出所有的关键点坐标中心值及得分，先提取k1
                if pred is None or pred[2] < threshold:#若该关键点没有预测值或者置信度低于0.5，直接跳过
                    continue
                if len(score) >= topk:#topk为11时，进入不到这个if中，当topk为7时，一旦达成判断条件，关键点的个数将保持为7不变
                    if pred[2] > min(score):
                        idx = np.argmin(score)#找到score 中最小值对应的索引，并将该索引赋值给变量 idx
                        score.pop(idx)#删除这个得分最小的元素
                        points_3d.pop(idx)
                        points_2d.pop(idx)
                        point_idx.pop(idx)
                    else:
                        continue
                combination_data=coplanar_data[i]
                if pred[4] == []:#如果预测的共面信息为空
                    score.append(pred[2])  # 这个关键点的预测得分
                    points_3d.append(point3s[i])  # 这个关键点的3d真实坐标存入points_3d
                    points_2d.append([pred[0], pred[1]])  # 这个关键点的2d预测坐标存入points_2d
                    point_idx.append(i + 1)  # 共有哪几个点被记入
                    continue
                else:
                    for id in pred[4]:
                        combinations_data.append(combination_data[id])#
                score.append(pred[2])#这个关键点的预测得分
                points_3d.append(point3s[i])#这个关键点的3d真实坐标存入points_3d
                points_2d.append([pred[0], pred[1]])#这个关键点的2d预测坐标存入points_2d
                point_idx.append(i+1)#共有哪几类点被记入
            if len(points_2d)<5:
                refuse_pic.append(reg_pred['image_name'])  # 将由于预测关键点数量不够导致无法利用epnp求解的图片名放到列表
                continue
            forbidden_4sets = set()
            for combo in combinations_data:
                # 转frozenset是因为普通list不能作为集合元素
                forbidden_4sets.add(frozenset(combo))
            # ===================== 核心逻辑：筛选符合条件的5数组合 =====================
            valid_5combos = []  # 存储最终符合条件的5数组合
            # 1. 生成point_idx中所有5个数的组合
            all_5combos = itertools.combinations(point_idx, 5)
            # 2. 遍历每个5数组合，检查其所有4数子集是否都不在forbidden_4sets中
            for five_nums in all_5combos:
                # 标记当前5数组合是否符合条件（初始为True）
                is_valid = True

                # 生成当前5数组合的所有长度为4的子集
                four_subsets = itertools.combinations(five_nums, 4)

                # 检查每个4数子集
                for four_nums in four_subsets:
                    # 将4数子集转为frozenset，用于和forbidden_4sets对比
                    four_set = frozenset(four_nums)
                    if four_set in forbidden_4sets:
                        # 只要有一个4数子集在禁止列表中，该5数组合就无效
                        is_valid = False
                        break  # 无需检查剩余子集，直接退出

                # 如果所有4数子集都不在禁止列表中，加入有效列表
                if is_valid:
                    # 转成列表（方便后续使用），也可以保留tuple
                    valid_5combos.append(list(five_nums))

            total_score_list=[]
            if valid_5combos == []:
                refuse_pic.append(reg_pred['image_name'])  # 将由于预测关键点数量不够导致无法利用epnp求解的图片名放到列表
                continue
            else:
                for five_combine in valid_5combos:
                    total_score = 0
                    for number in five_combine:
                        indi =point_idx.index(number)
                        total_score += score[indi]
                    total_score_list.append(total_score)
                final_points = valid_5combos[total_score_list.index(max(total_score_list))]#得到最终筛选的5个点组合，存储[1,3,4,5,7],意思就是用K1,K3,K4,K5,K7进行估计
            indices = [point_idx.index(num) for num in final_points]#返回每个点对应原始point——idx的索引
            points_3d = [points_3d[idx] for idx in indices]
            points_2d = [points_2d[idx] for idx in indices]
            points_3d_array = np.array(points_3d, dtype=np.double)
            points_2d_array = np.array(points_2d, dtype=np.double)
            found, r, t = cv2.solvePnP(points_3d_array, points_2d_array, camera.K(), dist, flags=cv2.SOLVEPNP_EPNP)
            #r,t分别为求解的旋转向量和平移向量
            pred_pose.append({'image_name': reg_pred['image_name'], 'r': r, 't': t})  # 存储预测旋转和平移









        #     a, b = get_error(image_name, r.reshape(-1), t.reshape(-1))#计算误差
        #     error_list.append([a, b])#正常情况下最终共有两组误差，一组是用7个以上的点计算的，一组是用7个点计算的
        # if len(error_list) == 2 and sum(error_list[0]) - sum(error_list[1]) > 0.05:
        #     print(image_name, (error_list[0][0] - error_list[1][0])/error_list[0][0],
        #           (error_list[0][1] - error_list[1][1])/error_list[0][1],
        #           (sum(error_list[0]) - sum(error_list[1]))/sum(error_list[0]))

            #读图片，画出预测关键点
            image = cv2.imread(os.path.join(new_path_1, image_name))
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            fig = plt.figure()
            ax = fig.subplots()
            ax.imshow(image)
            for i in range(11):
                pred = list(reg_pred.values())[i + 1]
                if [pred[0], pred[1]] in points_2d:
                    ax.scatter(int(pred[0]), int(pred[1]), color=(0, 1, 1))
                else:
                    gt_p2d_item = list(gt_p2d[image_name].values())
                    ax.scatter(int(gt_p2d_item[i][0]), int(gt_p2d_item[i][1]), color=(1, 1, 0))
                    ax.scatter(int(pred[0]), int(pred[1]), color=(1, 0, 0))
            ax.axis('off')
            fig.savefig(r'D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\pic\point_uncertainty1/{}'.format(image_name.replace('jpg', 'pdf')))

            # # 打开视频文件
            # cap = cv2.VideoCapture(1)
            # if not cap.isOpened():
            #     print("Error opening video stream or file")
            #
            # # 初始化一些变量
            # frame_width = int(cap.get(3))
            # frame_height = int(cap.get(4))
            #
            # # 创建一个窗口来显示视频
            # cv2.namedWindow('Pose Estimation', cv2.WINDOW_NORMAL)
            # cv2.resizeWindow('Pose Estimation', 800, 600)
            #
            # while cap.isOpened():
            #     ret, frame = cap.read()
            #     if not ret:
            #         print("Can't receive frame (stream end?). Exiting ...")
            #         break
            #
            #     if isinstance(frame, np.ndarray):
            #         frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            #
            #     # 绘制关键点
            #     for i in range(11):  # 假设有11个关键点
            #         pred = list(reg_pred.values())[i + 1]
            #         color = (0, 1, 1) if [pred[0], pred[1]] in points_2d else (1, 0, 0)
            #         cv2.circle(frame, (int(pred[0]), int(pred[1])), 5, color, -1)
            #
            #     if isinstance(frame, Image.Image):
            #         frame = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
            #
            #     # 显示结果图像（如果需要的话）
            #     cv2.imshow('Pose Estimation', frame)
            #
            #     # 退出条件，例如按'q'键退出
            #     if cv2.waitKey(1) & 0xFF == ord('q'):
            #         break
            #
            # # 释放资源并关闭窗口
            # cap.release()
            # cv2.destroyAllWindows()

        # '''重投影'''
        # image = cv2.imread(os.path.join(new_path_1, image_name))
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # fig = plt.figure()
        # ax = fig.subplots()
        # ax.imshow(image)
        # reproject_p2d, _ = cv2.projectPoints(point3s, r, t, camera.K(), None)
        # reproject_p2d = reproject_p2d.reshape(-1, 2)
        # color = (233/255, 85/255, 19/255)
        # line_width = 3
        # alpha=0.8
        # '''绘制线框'''
        # ax.plot([reproject_p2d[0, 0], reproject_p2d[3, 0]], [reproject_p2d[0, 1], reproject_p2d[3, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[1, 0], reproject_p2d[4, 0]], [reproject_p2d[1, 1], reproject_p2d[4, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[2, 0], reproject_p2d[5, 0]], [reproject_p2d[2, 1], reproject_p2d[5, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[3, 0], reproject_p2d[4, 0]], [reproject_p2d[3, 1], reproject_p2d[4, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[3, 0], reproject_p2d[6, 0]], [reproject_p2d[3, 1], reproject_p2d[6, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[3, 0], reproject_p2d[7, 0]], [reproject_p2d[3, 1], reproject_p2d[7, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[4, 0], reproject_p2d[5, 0]], [reproject_p2d[4, 1], reproject_p2d[5, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[4, 0], reproject_p2d[8, 0]], [reproject_p2d[4, 1], reproject_p2d[8, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[5, 0], reproject_p2d[6, 0]], [reproject_p2d[5, 1], reproject_p2d[6, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[5, 0], reproject_p2d[9, 0]], [reproject_p2d[5, 1], reproject_p2d[9, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[6, 0], reproject_p2d[10, 0]], [reproject_p2d[6, 1], reproject_p2d[10, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[7, 0], reproject_p2d[8, 0]], [reproject_p2d[7, 1], reproject_p2d[8, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[7, 0], reproject_p2d[10, 0]], [reproject_p2d[7, 1], reproject_p2d[10, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[8, 0], reproject_p2d[9, 0]], [reproject_p2d[8, 1], reproject_p2d[9, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.plot([reproject_p2d[9, 0], reproject_p2d[10, 0]], [reproject_p2d[9, 1], reproject_p2d[10, 1]],
        #          color=color, linewidth=line_width, alpha=alpha)
        # ax.axis('off')
        # fig.savefig(r'C:\Users\Administrator\Desktop\python\local_python\Pose Estimation\pic/real_det_project_{}'.format(image_name.replace('jpg', 'pdf')))
        #pred_pose.append({'image_name': reg_pred['image_name'], 'r': r, 't': t})#存储预测旋转和平移
        # print(r, t)


    '''计算score'''
    score_position = 0
    score_orientation = 0
    with open(gt_rt_path, 'r') as f:
        gt_rt = json.load(f)#原始标注数据

    error_positions = []
    error_orientations = []
    errors = []
    error_positions_easy = []
    error_positions_diff = []
    error_orientations_easy = []
    error_orientations_diff = []
    for pred in pred_pose:
        image_name = pred['image_name']
        r_est = pred['r'].reshape(-1)
        t_est = pred['t'].reshape(-1)
        error_position, error_orientation = get_error(image_name, r_est, t_est)#计算平移误差和旋转误差
        # error_positions.append([error_position, np.linalg.norm(t_gt)])
        error_positions.append(error_position)#error_positions存储所有图片平移误差
        # error_orientations.append([error_orientation, np.linalg.norm(t_gt)]).
        error_orientations.append(error_orientation)#error_orientations存储所有图片旋转误差
        errors.append(error_orientation+error_position)#存储所有图片每张的总误差
        score_position += error_position
        score_orientation += error_orientation
        if image_name > difficult_str:#将测试图片分成了简单和困难
            error_positions_diff.append(error_position)
            error_orientations_diff.append(error_orientation)
        else:
            error_positions_easy.append(error_position)
            error_orientations_easy.append(error_orientation)
    # error_positions = np.array(sorted(error_positions, key=lambda x: x[1]))
    # error_orientations = np.array(sorted(error_orientations, key=lambda x: x[1]))
    # np.savetxt('position_error_bydet.csv', error_positions, delimiter=',')
    # np.savetxt('orientation_error_bydet.csv', error_orientations, delimiter=',')
    if len(pred_pose) == 0:
        break
    # print(np.mean(error_positions), np.mean(error_orientations), np.mean(errors))
    # print(np.median(error_positions), np.median(error_orientations), np.median(errors))            np.median计算数组的中位数（中值）
    print(' %.4f & %.4f & %.4f & %.4f & %.4f & %.4f '%(np.median(error_positions), np.median(error_orientations), np.median(errors), np.mean(error_positions), np.mean(error_orientations), np.mean(errors)))
    print('easy num:{}, error pose:{}, error orien:{}, score:{}'.format(len(error_orientations_easy), np.mean(error_positions_easy),
                                                                        np.mean(error_orientations_easy), np.mean(error_positions_easy)+np.mean(error_orientations_easy)))
    print('difficult num:{}, error pose:{}, error orien:{}, score:{}'.format(len(error_orientations_diff), np.mean(error_positions_diff),
                                                                        np.mean(error_orientations_diff), np.mean(error_positions_diff)+np.mean(error_orientations_diff)))
    score_t_100.append(score)
    refuse_num.append(len(refuse_pic))
    # break
print(score_t_100)
print(refuse_num)

    # r_gt = gt[]
