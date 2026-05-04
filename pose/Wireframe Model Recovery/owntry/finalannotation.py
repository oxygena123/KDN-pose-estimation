

yolo_path = r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\yoloboxes.txt"
boxeslocation_path =r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\boxeslocation.txt"
save_path =r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\finallocation.txt"
##一个是yolo得到的目标大致位置框坐标，一个是训练集上每张图片的11个关键点的坐标（相对于原始图像），目标是将关键点坐标转为yolo预测框的坐标系下，形成关键点检测的标注文件
yolo_dict = {}
with open(yolo_path, 'r', encoding="utf-8") as f:
    for line in f.readlines():
        line = line.strip()
        if not line:
            continue
        # 分割图片路径和YOLO框坐标（格式：路径 x1,y1,x2,y2,cls）
        parts = line.split(maxsplit=1)  # 只分割一次，避免路径含空格（若有）
        img_path = parts[0]
        yolo_box = parts[1].split(',')
        # 转换为整数类型（x1,y1,x2,y2,cls）
        yolo_box = [int(num) for num in yolo_box]
        yolo_dict[img_path] = yolo_box
# 第二步：读取boxeslocation.txt，处理每个关键点框坐标
with open(boxeslocation_path, 'r', encoding="utf-8") as f_in, open(save_path, 'w', encoding="utf-8") as f_out:
    for line in f_in.readlines():
        line = line.strip()
        if not line:
            continue
        # 分割图片路径和所有关键点框（格式：路径 框1 框2 ... 框11）
        parts = line.split(maxsplit=1)
        img_path = parts[0]
        key_boxes_str = parts[1]
        key_boxes_list = key_boxes_str.split()  # 分割所有关键点框

        # 获取当前图片对应的YOLO框坐标（x1,y1,x2,y2,yolo_cls）
        if img_path not in yolo_dict:
            print(f"警告：{img_path} 在yoloboxes.txt中未找到对应记录，跳过该行")
            continue
        yolo_x1, yolo_y1, yolo_x2, yolo_y2, cls = yolo_dict[img_path]

        # 处理每个关键点框
        processed_boxes = []
        for box_str in key_boxes_list:
            # 分割单个关键点框的坐标和类别（格式：x1,y1,x2,y2,cls）
            box = box_str.split(',')
            if len(box) != 5:
                print(f"警告：{img_path} 中的框 {box_str} 格式错误，跳过该框")
                continue
            # 转换为整数类型
            kx1, ky1, kx2, ky2, k_cls = [int(num) for num in box]

            # 坐标转换：关键点坐标 - YOLO框左上角坐标（x1,y1）
            # 注意：x2,y2不需要减YOLO框的x2,y2，只需要统一相对于YOLO框的左上角原点
            new_kx1 = kx1 - yolo_x1
            new_ky1 = ky1 - yolo_y1
            new_kx2 = kx2 - yolo_x1
            new_ky2 = ky2 - yolo_y1

            # 边界处理：若超出原始yolo框的边界，则将该关键点舍弃
            if new_kx1 < 0 or new_ky1 < 0 or new_kx2 > yolo_x2-yolo_x1 or new_ky2 > yolo_y2-yolo_y1:
                continue

            # 重组为原格式字符串（保留类别）
            processed_box = f"{new_kx1},{new_ky1},{new_kx2},{new_ky2},{k_cls}"
            processed_boxes.append(processed_box)


        yolo_box_str = ','.join(map(str, yolo_dict[img_path]))

        # 写入结果：图片路径 + 处理后的所有关键点框
        result_line = f"{img_path} {' '.join(processed_boxes)} {yolo_box_str}\n"
        f_out.write(result_line)

print(f"处理完成！结果已保存到：{save_path}")