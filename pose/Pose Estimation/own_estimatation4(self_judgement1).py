import json
import os

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib
import itertools
import time
from PIL import Image

matplotlib.use("Agg")

# 真实位姿标注
gt_rt_path = r'D:\deep-learning\positionmeasure\speed\train.json'
# 2D关键点标注
gt_p2d_path = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\K2D_uv.json'

with open(gt_rt_path, 'r') as f:
    gt_rt = json.load(f)
with open(gt_p2d_path, 'r') as f:
    gt_p2d = json.load(f)


# 误差计算函数
def get_error(image_name_, r_, t_):
    if r_[-1] < 0:
        r_ = -r_
    global gt_rt
    for gt in gt_rt:
        if gt['filename'] == image_name_:
            break
    r_gt = np.array(gt['q_vbs2tango'][-3:]) / gt['q_vbs2tango'][0]
    t_gt = np.array(gt['r_Vo2To_vbs_true'])
    error_position = np.linalg.norm(t_gt - t_) / np.linalg.norm(t_)
    error_orientation = 2 * np.arccos(np.abs(np.dot(r_gt, r_) / (np.linalg.norm(r_gt) * np.linalg.norm(r_))))
    return error_position, error_orientation


difficult_str = 'img007499.jpg'

# 关键点检测结果
regression_test = 'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\satellite_regression_test.txt'
# 航天器检测结果
detection_test = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Satellite Detection\satellite_detection_test_2026.txt'

bad_bygt = []
bad_bydet = ['img009756.jpg', 'img012553.jpg', 'img012157.jpg']
regression_gt = []
regression_pred = []
regression_template = {'K1': None, 'K2': None, 'K3': None, 'K4': None, 'K5': None,
                       'K6': None, 'K7': None, 'K8': None, 'K9': None, 'K10': None, 'K11': None}
detection_pred = []

with open(regression_test, 'r') as f:
    regression_lines = f.readlines()
with open(detection_test, 'r') as f:
    detection_lines = f.readlines()

boxes_gt = []
boxes_det = []
for line in detection_lines:
    line = line.strip().split(' ')
    ymin, xmin, ymax, xmax = line[3:7]
    boxes_det.append([int(xmin), int(ymin), int(xmax), int(ymax)])
boxes = boxes_det

new_path_1 = r'D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\Spacecrafts-6D-Pose-Estimation-main\Pose Estimation\speed\images\train'
c = 0
for line in regression_lines:
    box = boxes[regression_lines.index(line)]
    line = line.strip().split(' ')
    image_name = line[0].split('/')[-1]

    new_w, new_h = 224, 224
    xmin, ymin, xmax, ymax = box[:4]
    xmin_, ymin_, xmax_, ymax_ = box[:4]
    crop_w = xmax_ - xmin_
    crop_h = ymax_ - ymin_
    wh_ratio = 0.5
    if crop_w > crop_h:
        ymin_ -= (crop_w - crop_h) * wh_ratio
        ymax_ += (crop_w - crop_h) * (1 - wh_ratio)
        xmin_ -= (xmax_ - xmin_) * 0.2 / 2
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
    ymax_ = int(min(ymax_, 1200))
    crop_w = xmax_ - xmin_
    crop_h = ymax_ - ymin_
    dx_ = xmin - xmin_
    dy_ = ymin - ymin_
    scale = min(new_w / crop_w, new_h / crop_h)
    nw = int(crop_w * scale)
    nh = int(crop_h * scale)
    dx = (new_w - nw) // 2
    dy = (new_h - nh) // 2
    left, top = xmin_, ymin_
    right, bottom = xmax_, ymax_

    regression_template = {'image_name': None, 'K1': None, 'K2': None, 'K3': None, 'K4': None, 'K5': None,
                           'K6': None, 'K7': None, 'K8': None, 'K9': None, 'K10': None, 'K11': None}
    regression_template['image_name'] = image_name
    for i in range(len(line)):
        if 'b\'' in line[i]:
            point_class = line[i].split('\'')[1]
            if point_class == 'satellite':
                continue
            score = float(line[i + 1].replace('\'', ''))
            y = (float(line[i + 3]) + float(line[i + 5])) / 2 + top
            x = (float(line[i + 2]) + float(line[i + 4])) / 2 + left
            uncertainty = float(line[i + 7])
            alpha = 0.8
            final_score = score - alpha * uncertainty
            if regression_template[point_class] is None or regression_template[point_class][4] < final_score:
                regression_template[point_class] = [x, y, score, uncertainty, final_score]
    regression_pred.append(regression_template)

# 预计算11个关键点的3D坐标（用于共面判断）
K_point = np.array(
    [[0.309, -0.58, 0.247],
     [0.546, 0.487, 0.256],
     [-0.546, 0.492, 0.254],
     [0.367, -0.384, 0.322],
     [0.365, 0.384, 0.321],
     [-0.371, 0.380, 0.322],
     [-0.368, -0.384, 0.323],
     [0.366, -0.2626, 0.0033],
     [0.370, 0.3048, 0.00039],
     [-0.3686, 0.3043, -0.000063],
     [-0.370, -0.2651, 0.00054]], dtype=np.double)


# 共面判断函数（输入4个点的索引，返回是否共面）
def is_coplanar(point_indices, k_point=K_point, threshold=0.01):
    points = k_point[point_indices,:]
    centroid = np.mean(points, axis=0)
    points_centered = points - centroid
    u, s, vh = np.linalg.svd(points_centered)
    return s[2] < threshold


# 检查5个点是否存在共面的4点子集
def check_5point_coplanar(five_indices):
    subsets_4 = list(itertools.combinations(five_indices, 4))
    for subset in subsets_4:
        if is_coplanar(subset):
            return True, subset  # 返回：是否共面、第一个共面的4点子集
    return False, None


# 位姿解算核心逻辑
score_t_100 = []
refuse_num = []
for threshold in range(1):
    threshold /= 100
    threshold = 0.5
    pred_pose = []
    refuse_pic = []

    # 3D关键点坐标（用于PnP解算）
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
         [-0.368, -0.264, 0.00116]], dtype=np.double)


    # 相机内参
    class Camera:
        def __init__(self):
            self.f_x = float(0.0176)
            self.f_y = float(0.0176)
            self.cx = float(960)
            self.cy = float(600)
            self.du = float(5.86e-6)
            self.dv = float(5.86e-6)
            self.fx = self.f_x / self.du
            self.fy = self.f_y / self.dv

        def K(self):
            k = np.array([[self.fx, 0.0, self.cx],
                          [0.0, self.fy, self.cy],
                          [0.0, 0.0, 1.0]])
            return k


    camera = Camera()
    dist = None

    for j in range(len(regression_pred)):
        reg_pred = regression_pred[j]
        image_name = detection_lines[j].split(' ')[0].split('/')[-1]

        # 步骤1：提取所有有效关键点（得分≥阈值）
        all_valid_points = []
        for i in range(11):
            pred = list(reg_pred.values())[i + 1]
            if pred is None or pred[2] < threshold:
                continue
            all_valid_points.append({
                'idx': i,  # 关键点索引（0-10）
                '2d': [pred[0], pred[1]],  # 2D坐标
                '3d': K_point[i],  # 3D坐标
                'score': pred[2],  # 原始得分
                'final_score': pred[4]  # 带不确定性惩罚的得分
            })

        # 有效点不足5个，直接跳过
        if len(all_valid_points) < 5:
            refuse_pic.append(reg_pred['image_name'])
            continue

        # 步骤2：先选Top5高分点（按final_score排序）
        all_valid_points_sorted = sorted(all_valid_points, key=lambda x: x['final_score'], reverse=True)
        top5_points = all_valid_points_sorted[:5]
        top5_indices = [p['idx'] for p in top5_points]

        # 步骤3：检查Top5是否存在共面的4点子集
        is_cp, coplanar_subset = check_5point_coplanar(top5_indices)

        # 步骤4：若共面，仅替换1个点（核心修改逻辑）
        final_5_points = top5_points
        if is_cp:
            # 找出共面子集中得分最低的点（要替换的点）
            coplanar_subset_scores = {p['idx']: p['final_score'] for p in top5_points if p['idx'] in coplanar_subset}
            replace_idx = min(coplanar_subset_scores.keys(), key=lambda x: coplanar_subset_scores[x])

            # 从剩余有效点中选得分最高的（不在Top5中）
            remaining_points = [p for p in all_valid_points_sorted if p['idx'] not in top5_indices]
            if len(remaining_points) > 0:
                replace_candidate = remaining_points[0]  # 剩余点中最高分

                # 替换Top5中得分最低的共面点
                final_5_points = [p for p in top5_points if p['idx'] != replace_idx] + [replace_candidate]

        # 步骤5：提取最终5点的3D/2D坐标用于PnP解算
        final_5_indices = [p['idx'] for p in final_5_points]
        points_3d_array = np.array([p['3d'] for p in final_5_points], dtype=np.double)
        points_2d_array = np.array([p['2d'] for p in final_5_points], dtype=np.double)

        # 步骤6：EPnP解算位姿
        found, r, t = cv2.solvePnP(points_3d_array, points_2d_array, camera.K(), dist, flags=cv2.SOLVEPNP_EPNP)
        if found:
            pred_pose.append({'image_name': reg_pred['image_name'], 'r': r, 't': t})
        else:
            refuse_pic.append(reg_pred['image_name'])

    # 误差计算（保留原有逻辑）
    score_position = 0
    score_orientation = 0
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
        error_position, error_orientation = get_error(image_name, r_est, t_est)
        error_positions.append(error_position)
        error_orientations.append(error_orientation)
        errors.append(error_orientation + error_position)
        score_position += error_position
        score_orientation += error_orientation

        if image_name > difficult_str:
            error_positions_diff.append(error_position)
            error_orientations_diff.append(error_orientation)
        else:
            error_positions_easy.append(error_position)
            error_orientations_easy.append(error_orientation)

    if len(pred_pose) == 0:
        break

    # 输出结果
    print(' %.4f & %.4f & %.4f & %.4f & %.4f & %.4f ' % (
        np.median(error_positions), np.median(error_orientations), np.median(errors),
        np.mean(error_positions), np.mean(error_orientations), np.mean(errors)
    ))
    print('easy num:{}, error pose:{}, error orien:{}, score:{}'.format(
        len(error_orientations_easy), np.mean(error_positions_easy),
        np.mean(error_orientations_easy), np.mean(error_positions_easy) + np.mean(error_orientations_easy)
    ))
    print('difficult num:{}, error pose:{}, error orien:{}, score:{}'.format(
        len(error_orientations_diff), np.mean(error_positions_diff),
        np.mean(error_orientations_diff), np.mean(error_positions_diff) + np.mean(error_orientations_diff)
    ))

    score_t_100.append(score_position + score_orientation)
    refuse_num.append(len(refuse_pic))

print(score_t_100)
print(refuse_num)