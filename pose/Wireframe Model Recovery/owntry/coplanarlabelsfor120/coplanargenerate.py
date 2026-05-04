import numpy as np
k_points=r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\k_location.txt"
caplanar_labels=r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\caplanar_labels.txt"
sequence=r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\sequence.txt"

def generate_combinations(fixed_point):
    # 固定选中的点
    #fixed_point = 1
    # 剩余可选的点（2-11）
    remaining_points = list(range(1, 12))  # [1，2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    remaining_points.pop(fixed_point)

    # 存储所有组合
    all_combinations = []

    # 按升序规律生成所有3个点的组合（i<j<k）
    # 第一层循环：第一个可选点（最多到第8个，因为后面还要留2个点）
    for i in range(len(remaining_points)):
        # 第二层循环：第二个可选点（必须在第一个点之后）
        for j in range(i + 1, len(remaining_points)):
            # 第三层循环：第三个可选点（必须在第二个点之后）
            for k in range(j + 1, len(remaining_points)):
                # 构造组合：固定点1 + 选中的三个点
                combination = [fixed_point+1,
                               remaining_points[i],
                               remaining_points[j],
                               remaining_points[k]]#存的是每个点对应的名字
                all_combinations.append(combination)
    label=[]

    for combination in all_combinations:
        x1,x2,x3,x4 = combination#分别代表每个点的名字（1-11）
        point1=k_point[x1-1]
        point2=k_point[x2-1]
        point3=k_point[x3-1]
        point4=k_point[x4-1]
        points_3d=np.array([point1,point2,point3,point4])
        """
           检查3D关键点是否共面
           points_3d: 形状为 (n, 3) 的数组
           """
        # 方法1: 使用SVD分解，计算点的协方差矩阵的最小奇异值
        # 如果最小奇异值接近0，说明点近似共面
        centroid = np.mean(points_3d, axis=0)
        points_centered = points_3d - centroid
        u, s, vh = np.linalg.svd(points_centered)
        # s[2] 是最小的奇异值，如果它很小，说明数据在第三个维度上变化很小（即在一个平面上）
        if s[2] < 0.01:
            label.append(1)
        else:
            label.append(0)
    return all_combinations, label



# 执行函数
if __name__ == "__main__":
    with open(k_points, 'r') as f:
        k_points_lines = f.readlines()
    k_point=[]
    labels=[]
    all_combinations=[]
    for points in k_points_lines:
        point = eval(points.split(' ')[1])
        k_point.append(point)
    for i in range(11):
        combinations,label=generate_combinations(i)
        print(f"固定点为K{i+1}，所有4点组合有：{combinations}")
        labels.append(str(label))
        all_combinations.append(str(combinations))
    with open(caplanar_labels, 'w') as f:
        f.write("\n".join(labels))
    with open(sequence, 'w') as f:
        f.write("\n".join(all_combinations))
