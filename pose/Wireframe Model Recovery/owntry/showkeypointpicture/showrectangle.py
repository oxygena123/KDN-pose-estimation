import cv2
import os

# ===================== 配置参数（根据实际路径修改） =====================
# 标注文件路径
boxes_txt_path = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\boxeslocation.txt"
# 原始图像根路径
img_root_path = r"D:\deep-learning\positionmeasure\speed\images\train"
# 输出带标注框的图片保存路径
save_root_path = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\annotated_images"
# 指定要绘制的3张图像名称
target_imgs = ["img014919.jpg"]

# 创建保存目录（不存在则创建）
os.makedirs(save_root_path, exist_ok=True)


# ===================== 核心绘制逻辑 =====================
def draw_annotation_boxes():
    # 读取标注文件，存储为字典：{img_name: [box1, box2,...]}
    img_boxes_dict = {}
    with open(boxes_txt_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            # 分割图像路径和框信息（按空格分割，第一个元素是图像路径）
            parts = line.split(' ', 1)
            if len(parts) != 2:
                continue
            # 提取图像名称（从路径中截取）
            img_path_str = parts[0]
            img_name = os.path.basename(img_path_str)
            # 提取所有框信息（每个框格式：x1,y1,x2,y2,cls）
            boxes_str = parts[1].split(' ')
            boxes = []
            for box_str in boxes_str:
                if ',' in box_str:
                    coords = list(map(int, box_str.split(',')))
                    if len(coords) == 5:
                        x1, y1, x2, y2, cls = coords
                        boxes.append((x1, y1, x2, y2, cls))
            img_boxes_dict[img_name] = boxes

    # 遍历指定图像，绘制框并保存
    for target_img in target_imgs:
        # 检查标注是否存在
        if target_img not in img_boxes_dict:
            print(f"警告：{target_img} 未找到对应的标注信息，跳过")
            continue

        # 读取原始图像
        img_path = os.path.join(img_root_path, target_img)
        img = cv2.imread(img_path)
        if img is None:
            print(f"警告：{target_img} 图像读取失败，跳过")
            continue

        # 获取当前图像的所有框
        boxes = img_boxes_dict[target_img]

        # 绘制每个框（绿色框+红色类别ID标注）
        for idx, (x1, y1, x2, y2, cls) in enumerate(boxes):
            # 绘制矩形框（颜色：绿色，线宽：2）
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # 绘制类别ID（位置：框左上角，颜色：红色，字体：默认，字号：1，线宽：1）
            label = f"ID:{cls}"
            cv2.putText(
                img, label, (x1, y1 - 5),  # 文字位置（框左上角上方5像素）
                cv2.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 1
            )

        # 保存带标注框的图像
        save_path = os.path.join(save_root_path, target_img)
        cv2.imwrite(save_path, img)
        print(f"成功保存：{save_path}")


# ===================== 运行绘制 =====================
if __name__ == "__main__":
    draw_annotation_boxes()
    print("\n绘制完成！所有带标注框的图片已保存到：", save_root_path)