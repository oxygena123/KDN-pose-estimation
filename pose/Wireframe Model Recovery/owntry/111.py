#coplanar_labels是一张图一张图生成的，
# 在utils_fit中，coplanar_labels作为一个批量共面标签输入到损失函数的计算中，
# 而在损失函数的设计上，其是对一个批次里的每一张逐个循环来构建正样本的，此时的
#
#
# 在dataloader生成共面标签时，每张图的共面标签为一个列表，其中的每个元素代表一张图上某个真实框与其他所有真实框的共面情况，
#所以修改思路就是在dataloader生成标签时，可以先给每个真实框绑定自己的共面标签，然后在yolo_loss中对每个与真实框配对的正样本，其共面标签属性也设为与对应真实框一致；

#现在的问题是如何生成每个框的共面标签：可以对已知的11个真实点进行处理，判断在4个点共面组合下，每个点的所有组合情况，对一个点而言，除去已确定的自己本身，每个点还需再找三个点，即C(10 3),
#共有120种组合，对每种组合下，如K1,K2,K3,K4四个点，若其判断为共面，则将K1的第一个共面标签设为true（1），也就是说，K1的总共面标签为一个[1，120]的长度数组，
#对每个关键点，其组合的顺序应该是定下来的，如下
#(1,2,3,4);()
import numpy as np


# # 3. 系统 CUDA 版本（仅参考，不影响运行）
# import  random
# finallocation_path = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\finallocation.txt'
# train_path = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\shuffle_train1.txt'
# val_path = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\shuffle_val1.txt'
# test_path=r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\a.txt'
# b_path=r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\b.txt'
# c_path =r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\c.txt'
# # with open(finallocation_path, 'r') as f:
# #     lines = f.readlines()
# # with open(train_path, 'r') as f:
# #     lines_train = f.readlines()
# # with open(val_path, 'r') as f:
# #     lines_val = f.readlines()
# # with open(test_path, 'w') as f:
# #     for line in lines:
# #         if line in lines_train:
# #             continue
# #         else:
# #             f.write(line)
# with open(finallocation_path,'r') as f:
#     lines = [line for line in f.readlines() if line.strip()]
# random.shuffle(lines)
# with open(c_path, 'w') as f_test:
#     for line in lines:
#         data = line.split(' ')
#         if len(data) != 13:
#             f_test.write(line)
# # with open(val_path,'r') as f:
# #     lines = [line for line in f.readlines() if line.strip()]
# # random.shuffle(lines)
# # with open(b_path, 'w', encoding="utf-8") as f_out:
# #     for line in lines:
# #         f_out.write(line)

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 1. 基础参数（模拟代码中的分箱配置）
nr_bins_per_dim = 32  # 每个维度的分箱数（可调整）
min_lim = np.array([-180, -90])  # 简化为Yaw-Pitch二维
max_lim = np.array([180, 90])

# 2. 生成归一化分箱 → 映射到物理角度范围
# 归一化分箱边界（0~1）
norm_bins = np.linspace(0.0, 1.0, nr_bins_per_dim + 1)
# 映射到角度范围
yaw_bins = min_lim[0] + (max_lim[0] - min_lim[0]) * norm_bins
pitch_bins = min_lim[1] + (max_lim[1] - min_lim[1]) * norm_bins

# 3. 绘制分箱图
fig, ax = plt.subplots(figsize=(12, 6))

# 绘制分箱网格
for i in range(nr_bins_per_dim):
    for j in range(nr_bins_per_dim):
        # 计算每个分箱的坐标和尺寸
        x_left = yaw_bins[i]
        y_bottom = pitch_bins[j]
        width = yaw_bins[i + 1] - yaw_bins[i]
        height = pitch_bins[j + 1] - pitch_bins[j]

        # 绘制分箱矩形（区分边界/内部/奇异性区域）
        if j == 0 or j == nr_bins_per_dim - 1:  # 俯仰±90°（奇异性/万向锁区域）
            rect = patches.Rectangle((x_left, y_bottom), width, height,
                                     linewidth=1, edgecolor='red', facecolor='red', alpha=0.3)
        elif i == 0 or i == nr_bins_per_dim - 1:  # 偏航±180°（边界区域）
            rect = patches.Rectangle((x_left, y_bottom), width, height,
                                     linewidth=1, edgecolor='blue', facecolor='blue', alpha=0.2)
        else:  # 常规分箱区域
            rect = patches.Rectangle((x_left, y_bottom), width, height,
                                     linewidth=0.5, edgecolor='gray', facecolor='none')
        ax.add_patch(rect)

# 4. 图表标注（还原物理意义）
ax.set_xlabel('偏航角 Yaw (°)', fontsize=12)
ax.set_ylabel('俯仰角 Pitch (°)', fontsize=12)
ax.set_xlim(min_lim[0], max_lim[0])
ax.set_ylim(min_lim[1], max_lim[1])
ax.set_xticks(np.arange(-180, 181, 60))  # 每60°标注
ax.set_yticks(np.arange(-90, 91, 30))  # 每30°标注
ax.grid(alpha=0.3, linestyle='--')

# 图例（对应代码中的Gymbal_flags/Boundary_flags）
from matplotlib.lines import Line2D

legend_elements = [
    Line2D([0], [0], color='red', lw=2, label='俯仰±90°（万向锁/奇异性区域）'),
    Line2D([0], [0], color='blue', lw=2, label='偏航±180°（边界冗余区域）'),
    Line2D([0], [0], color='gray', lw=2, label='常规分箱区域')
]
ax.legend(handles=legend_elements, loc='upper right')

plt.title(f'欧拉角分箱示例（每维度{nr_bins_per_dim}个分箱）', fontsize=14)
plt.tight_layout()
plt.show()