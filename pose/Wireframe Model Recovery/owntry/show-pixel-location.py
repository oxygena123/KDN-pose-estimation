import cv2
import os
import json

# 定义全局字典，用于存储所有标注数据（图片名: [x, y]）
annotation_dict = {}

def mouse_event_handler(event, x, y, flags, param):
    """
    鼠标事件回调函数（修改：点击时直接存入字典，不再写入txt）
    :param event: 鼠标事件类型
    :param x: 鼠标x坐标
    :param y: 鼠标y坐标
    :param flags: 鼠标状态
    :param param: 传入参数（图片副本、图片名）
    """
    img_copy, img_name = param  # 移除txt_path参数，无需再传入

    # 1. 鼠标滑动时（实时显示坐标，逻辑不变）
    if event == cv2.EVENT_MOUSEMOVE:
        display_img = img_copy.copy()
        cv2.putText(
            display_img,
            f"X: {x}, Y: {y}",
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,  # 字体大小
            (0, 255, 0),  # 字体颜色（绿色）
            2  # 字体粗细
        )
        cv2.imshow("Image with Coordinates", display_img)

    # 2. 鼠标左键点击时（直接存入全局字典，替代写入txt）
    elif event == cv2.EVENT_LBUTTONDOWN:
        # 存入字典：键=图片名，值=坐标列表（整型，符合JSON格式要求）
        annotation_dict[img_name] = [int(x), int(y)]
        print(f"已记录：{img_name}: [{x}, {y}]")


def show_image_with_coords(img_path):
    """
    显示图片并监听鼠标事件（修改：移除txt_path参数，无需处理txt）
    :param img_path: 图片文件路径
    """
    # 检查图片文件是否存在
    if not os.path.exists(img_path):
        print(f"错误：图片文件 {img_path} 不存在！")
        return

    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"错误：无法读取图片 {img_path}（可能格式不支持）！")
        return

    # 获取图片名称（从路径中提取）
    img_name = os.path.basename(img_path)

    # 创建显示窗口（命名窗口，方便绑定鼠标事件）
    cv2.namedWindow("Image with Coordinates", cv2.WINDOW_NORMAL)

    # 复制原始图片（用于滑动时重置，避免文字残留）
    img_copy = img.copy()

    # 绑定鼠标事件到窗口，传入参数（图片副本、图片名）
    cv2.setMouseCallback(
        "Image with Coordinates",
        mouse_event_handler,
        param=(img_copy, img_name)  # 移除txt_path参数
    )

    # 初始显示原始图片
    cv2.imshow("Image with Coordinates", img)

    print("操作提示：")
    print("1. 鼠标在图片上滑动，实时显示坐标")
    print("2. 左键点击图片，记录坐标到内存字典")
    print("3. 按下ESC键关闭窗口")

    # 循环监听按键，直到按下ESC键
    while True:
        if cv2.waitKey(1) & 0xFF == 27:
            cv2.destroyAllWindows()  # 关闭当前窗口后退出
            break


def save_dict_to_json(annotation_dict, json_save_path):
    """
    将内存中的标注字典保存为JSON文件
    :param annotation_dict: 存储标注数据的字典
    :param json_save_path: JSON文件保存路径
    """
    # 写入JSON文件，保证格式与K1.json一致
    with open(json_save_path, "w", encoding="utf-8") as f:
        # indent=None 生成单行紧凑格式，和原K1.json一致；如需换行缩进可改indent=4
        json.dump(annotation_dict, f, ensure_ascii=False, indent=None)
    print(f"\n✅ 标注数据已保存为JSON文件：{json_save_path}")
    print(f"📊 共记录 {len(annotation_dict)} 条标注数据")


# ------------------- 主程序入口 -------------------
if __name__ == "__main__":
    # 配置路径（保留r前缀避免转义符问题）
    IMAGE_PATH = r"D:\deep-learning\positionmeasure\speed\images\train"
    TXT_PIC_NAMES = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry/1-11pointtxt/k8.txt"
    JSON_SAVE_PATH = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry/1-11pointtxt/K11.json"

    # 检查图片名文件是否存在
    if not os.path.exists(TXT_PIC_NAMES):
        print(f"致命错误：存储图片名的文件 {TXT_PIC_NAMES} 不存在！")
        exit(1)

    # 读取图片名列表（过滤空行和无效内容）
    with open(TXT_PIC_NAMES, "r", encoding="utf-8") as f:
        pic_names = [line.strip() for line in f.readlines() if line.strip()]

    # 检查有效图片名数量
    if not pic_names:
        print("警告：k1.txt中无有效图片名！")
        exit(1)

    # 初始化标注字典（全局字典也可在此重新初始化，避免多次运行残留数据）
    annotation_dict.clear()
    print(f"共读取到 {len(pic_names)} 张图片，开始标注...")

    # 循环处理每张图片
    for idx, pic_name in enumerate(pic_names):
        image_path = os.path.join(IMAGE_PATH, pic_name)
        print(f"\n===== 处理第 {idx + 1}/{len(pic_names)} 张 =====")
        show_image_with_coords(image_path)  # 不再传入txt_path参数

    # 所有图片标注完成后，将字典转为JSON文件
    print("\n=====================================")
    print("所有图片标注完成，开始保存为JSON格式...")
    save_dict_to_json(annotation_dict, JSON_SAVE_PATH)

    print("\n🎉 全部操作完成！")