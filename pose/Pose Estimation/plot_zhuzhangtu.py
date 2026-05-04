import matplotlib.pyplot as plt
import numpy as np
# coplanar_4=[0.0311,0.1005,0.1650,0.0636,0.3232,0.3868]
# coplanar_5=[0.0075,0.0248,0.0356,0.0157,0.0443,0.0600]
# uncoplanar_5=[0.0047,0.0117,0.0175,0.0089,0.0320,0.0409]
# uncoplanar_7=[0.0042,0.0096,0.0145,0.0066,0.0182,0.0248]

ours=[0.0147,0.0141,0.0288,0.0171,0.0279,0.0450]
chen=[0.1253,0.2342,0.3595,0.1793,0.5457,0.7250]
park=[0.0842,0.0965,0.1807,0.1135,0.1350,0.2485]
# 只取每组 后3个：meanET, meanER, meanE
meanET = [ours[3], chen[3], park[3]]
meanER = [ours[4], chen[4], park[4]]
meanE  = [ours[5], chen[5], park[5]]

# 横坐标标签
labels = ['Ours', 'Chen', 'Park']
x = np.arange(len(labels))  # 横坐标位置
width = 0.25  # 柱子宽度

# 画图
plt.figure(figsize=(10,6))
# 画三组柱状图
bars1 = plt.bar(x - width, meanET, width, label='meanET', color='#1f77b4')
bars2 = plt.bar(x,         meanER, width, label='meanER', color='#ff7f0e')
bars3 = plt.bar(x + width, meanE,  width, label='meanE',  color='#2ca02c')

# 在柱子顶部标数值，并画水平虚线到y轴
def add_labels_and_hlines(bars):
    for bar in bars:
        height = bar.get_height()
        # 标数值
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                 f'{height:.4f}', ha='center', fontsize=9)

add_labels_and_hlines(bars1)
add_labels_and_hlines(bars2)
add_labels_and_hlines(bars3)

plt.xlabel('Group')
plt.ylabel('Error')
plt.title('Mean Error Comparison')
plt.xticks(x, labels)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('error_compare5.png', dpi=300, bbox_inches='tight')
plt.show()