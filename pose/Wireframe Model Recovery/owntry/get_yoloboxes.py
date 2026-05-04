import os

# 定义文件路径（确保path是txt文件路径，而非文件夹）
path = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Satellite Detection\satellite_detection_all_best.txt"
save_path = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\yoloboxes.txt"

def extract_img_number(line):
    """
    从每行文本中提取图片名称中的数字（核心排序依据）
    :param line: 单行文本，如 "./train/img006866.jpg 951,505,1254,866,0"
    :return: 图片名称中的数字（如6866），提取失败返回0
    """
    try:
        # 分割出图片路径部分（如 "./train/img006866.jpg"）
        img_path = line.strip().split(' ')[0]
        # 提取图片文件名（如 "img006866.jpg"）
        img_name = os.path.basename(img_path)#返回值：路径中最后一个/或\之后的所有字符（即文件名 + 后缀）
        # 提取数字部分：去掉前缀"img"和后缀".jpg"，再转整数
        # 正则方式更通用，适配不同位数的数字
        import re
        num_str = re.findall(r'img(\d+)\.jpg', img_name)[0]
        return int(num_str)
    except (IndexError, ValueError):
        # 提取失败时返回0，确保排序不报错
        return 0

# 1. 读取文件内容并过滤空行
try:
    with open(path, "r", encoding="utf-8") as f:
        # 读取所有行并去除空行/纯空格行
        lines = [line.strip() for line in f.readlines() if line.strip()]
    print(f"✅ 成功读取文件，共{len(lines)}行有效内容")
except FileNotFoundError:
    print(f"❌ 错误：文件 {path} 不存在！")
    exit(1)
except Exception as e:
    print(f"❌ 读取文件出错：{e}")
    exit(1)

# 2. 按图片名称中的数字从小到大排序
# key=extract_img_number 表示以每行的图片数字作为排序依据
lines_sorted = sorted(lines, key=extract_img_number)

# 3. 将排序后的内容写入目标文件
try:
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        # 每行末尾添加换行符，保持格式一致
        f.write('\n'.join(lines_sorted))
    print(f"✅ 排序完成！已将结果保存到：{save_path}")
except Exception as e:
    print(f"❌ 写入文件出错：{e}")
    exit(1)
