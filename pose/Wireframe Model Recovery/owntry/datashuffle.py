import random
import os


def shuffle_txt_lines(input_path, output_path, encoding="utf-8"):
    """
    读取txt文件的所有行，打乱行顺序后写入新文件
    :param input_path: 输入txt文件路径
    :param output_path: 输出txt文件路径
    :param encoding: 文件编码（默认utf-8）
    """
    # 1. 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误：输入文件 {input_path} 不存在！")
        return

    # 2. 读取所有行（一次性读取，12000行数据量小，效率高）
    try:
        with open(input_path, 'r', encoding=encoding) as f_in:
            # 读取所有行并保留换行符，同时过滤空行（可选，根据需求调整）
            lines = [line for line in f_in.readlines() if line.strip()]
            # 若需要保留空行，改为：lines = f_in.readlines()

        print(f"成功读取 {len(lines)} 行数据（原始文件共12000行）")

        # 3. 打乱行顺序（使用random.shuffle，原地打乱，效率高）
        # 设置随机种子（可选）：固定种子可复现相同的打乱结果，注释则每次打乱结果不同
        # random.seed(42)  # 如需复现结果，取消注释
        random.shuffle(lines)


        # 4. 写入打乱后的行到输出文件
        with open(output_path, 'w', encoding=encoding) as f_out:
            for line in lines:
                data= line.split(' ')
                if len(data) != 13:
                    continue
                f_out.write(line)  # 批量写入，比逐行write更高效

        print(f"成功！打乱后的 {len(lines)} 行数据已写入 {output_path}")

    except Exception as e:
        print(f"处理过程中出错：{str(e)}")


# ===================== 调用示例 =====================
if __name__ == "__main__":
    # 替换为你的实际文件路径
    input_txt = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\finallocation.txt"  # 输入文件（12000行）
    output_txt = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\shuffle_train1.txt"  # 输出打乱后的文件

    # 执行打乱操作
    shuffle_txt_lines(input_txt, output_txt)