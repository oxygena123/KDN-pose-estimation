import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# ===================== 核心功能：读取数据并绘制3D点 =====================
def plot_3d_points_from_txt(txt_path):
    # 1. 读取txt文件中的点数据
    points = []  # 存储所有点的坐标 (x,y,z)
    point_labels = []  # 存储点的编号（K1-K11）

    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            # 分割点编号和坐标（格式：K1 [x,y,z]）
            label, coord_str = line.split(maxsplit=1)
            # 提取坐标值（去除方括号，按逗号分割）
            coords = coord_str.strip('[]').split(',')
            # 转换为浮点数
            x, y, z = [float(c.strip()) for c in coords]
            points.append([x, y, z])
            point_labels.append(label)

    # 转换为numpy数组（方便后续处理）
    points = np.array(points)
    if len(points) == 0:
        print("错误：未从文件中读取到有效点数据")
        return

    # 2. 创建3D绘图对象
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 3. 绘制关键点（红色圆点，大小为50，边缘黑色）
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c='red', s=50, edgecolors='black', alpha=0.8, label='Key Points')

    #4. 为每个点添加标签（显示编号和坐标）
    for i, (x, y, z) in enumerate(points):
        # 标签位置轻微偏移，避免遮挡点
        ax.text(x + 0.01, y + 0.01, z + 0.01,
                f"{point_labels[i]}",
                #f"{point_labels[i]}\n({x:.3f},{y:.3f},{z:.3f})",
                fontsize=9, ha='left')

    # 5. 设置坐标系属性
    ax.set_xlabel('X Axis', fontsize=12, labelpad=10)
    ax.set_ylabel('Y Axis', fontsize=12, labelpad=10)
    ax.set_zlabel('Z Axis', fontsize=12, labelpad=10)
    ax.set_title('3D Visualization of Key Points (K1-K11)', fontsize=14, pad=20)

    # 设置坐标轴范围（根据点的分布自动调整，也可手动设置）
    ax.set_xlim(points[:, 0].min() - 0.1, points[:, 0].max() + 0.1)
    ax.set_ylim(points[:, 1].min() - 0.1, points[:, 1].max() + 0.1)
    ax.set_zlim(points[:, 2].min() - 0.01, points[:, 2].max() + 0.1)

    # 添加网格和图例
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)

    # 6. 显示图形
    plt.tight_layout()
    plt.show()


# ===================== 调用函数 =====================
if __name__ == "__main__":
    # 替换为你的k_location.txt文件路径
    txt_path = r"k_location.txt"  # 若文件不在当前目录，需写绝对路径（如：r"D:\data\k_location.txt"）

    # 检查文件是否存在
    import os

    if not os.path.exists(txt_path):
        print(f"错误：文件 {txt_path} 不存在，请检查路径")
    else:
        plot_3d_points_from_txt(txt_path)