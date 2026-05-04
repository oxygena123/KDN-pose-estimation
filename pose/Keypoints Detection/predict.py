# import time
#
# import cv2
# import numpy as np
# from PIL import Image
#
# from yolo import YOLO
# import os
#
# if __name__ == "__main__":
#     yolo = YOLO()
#     mode = "predict"
#
#     if mode == "predict":
#
#         '''获取预测的 points'''
#         test_txt = 'satellite_detreg_test_best_withbydet.txt'
#         image_save_path = 'satellite_regression_test_2021'
#         line_save_path = 'satellite_regression_test_s224_pre_0threshold_299_best_bydet.txt'
#
#         with open(test_txt, 'r') as f:
#             test_lines = f.readlines()
#
#         with open(line_save_path, 'w') as f:
#             for test_line in test_lines:
#                 # 解析图像路径和名称
#                 parts = test_line.split(' ')
#                 image_path = parts[0]
#                 image_name = os.path.basename(image_path)
#                 image = Image.open(image_path)
#
#                 # 解析所有边界框信息
#                 boxes_info = parts[1:]
#                 boxes = [box.split(',')[:5] for box in boxes_info]
#                 boxes = [list(map(int, box)) for box in boxes]  # Convert to integers
#
#                 # 处理每个边界框
#                 detected_boxes = []
#                 for xmin, ymin, xmax, ymax, class_id in boxes:
#
#                     xmin_, ymin_, xmax_, ymax_ = xmin, ymin, xmax, ymax
#                     wh_ratio = 0.5
#                     crop_w = xmax_ - xmin_
#                     crop_h = ymax_ - ymin_
#                     if crop_w > crop_h:
#                         ymin_ -= (crop_w - crop_h) * wh_ratio
#                         ymax_ += (crop_w - crop_h) * (1 - wh_ratio)
#                         xmin_ -= (xmax_ - xmin_) * 0.2 / 2
#                         xmax_ += (xmax_ - xmin_) * 0.2 / 2
#                         ymin_ -= (ymax_ - ymin_) * 0.2 / 2
#                         ymax_ += (ymax_ - ymin_) * 0.2 / 2
#                     else:
#                         xmin_ -= (crop_h - crop_w) * wh_ratio
#                         xmax_ += (crop_h - crop_w) * (1 - wh_ratio)
#                         xmin_ -= (xmax_ - xmin_) * 0.2 / 2
#                         xmax_ += (xmax_ - xmin_) * 0.2 / 2
#                         ymin_ -= (ymax_ - ymin_) * 0.2 / 2
#                         ymax_ += (ymax_ - ymin_) * 0.2 / 2
#                     xmin_ = int(max(0, xmin_))
#                     ymin_ = int(max(0, ymin_))
#                     xmax_ = int(min(xmax_, 1920))
#                     ymax_ = int(min(ymax_, 1200))
#                     image = image.crop((int(xmin_), int(ymin_), int(xmax_), int(ymax_)))
#                     adjusted_box = (xmin_, ymin_, xmax_, ymax_)
#                     detected_boxes.append(','.join(map(str, adjusted_box + (class_id,))))
#                 r_image, lines = yolo.detect_image(image)
#                 r_image.show()
#                 for detected_box in detected_boxes:
#                     line_save = "{image_name} {detected_box}\n"
#                     f.write(line_save)

import time

import cv2
import numpy as np
from PIL import Image

from yolo import YOLO
import os

if __name__ == "__main__":
    yolo = YOLO()
    mode = "predict"

    if mode == "predict":

        '''获取预测的 points'''
        #test_txt = 'satellite_detreg_test_best_withbydet.txt'
        test_txt = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Satellite Detection\real_img.txt'
        #test_txt ='D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\shuffle_test.txt'
        image_save_path = 'satellite_regression_test_2021'
        ##line_save_path = 'satellite_regression_test_s224_pre_0threshold_299_best_bydet.txt'
        line_save_path = 'real_test.txt'
        #yolo_test_txt = 'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Satellite Detection\satellite_detection_test_2026.txt'
        yolo_test_txt = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Satellite Detection\real.txt'
        with open(test_txt, 'r') as f:
            test_lines = f.readlines()
        with open(yolo_test_txt,'r') as f:
            yolo_test = f.readlines()
        with open(line_save_path, 'w') as f:
            for test_line,yolo_test_line in zip(test_lines,yolo_test):
                image_name = test_line.split(' ')[0].split('/')[-1]#如img003558.jpg
                image = Image.open(test_line.split(' ')[0])
                #image.show()
                #box = eval(test_line.split(' ')[-1])
                # box = test_line.strip().split(' ')[-4:]
                # #xmin, ymin, xmax, ymax = box[:4]
                # ymin, xmin, ymax, xmax = box[:4]

                # 假设 bbox_info 是从每行文本中提取的边界框信息字符串
                bbox_info = test_line.strip().split(' ')[-1]  # 取最后一个空间分隔的值，是航天器标注框的位置
                bbox_info_yolo = yolo_test_line.strip().split(' ')[3:7]#是经yolov8检测出的航天器大致位置
                satellite_class =yolo_test_line.strip().split(' ')[1]
                satellite_score = yolo_test_line.strip().split(' ')[2]
                #bbox_coords = bbox_info.split(',')  # 使用逗号分割
                #xmin, ymin, xmax, ymax, class_id = [int(coord) for coord in bbox_coords[:5]]
                ymin, xmin, ymax, xmax = [int(coord) for coord in bbox_info_yolo[:4]]
                ymin, xmin, ymax, xmax = int(ymin), int(xmin), int(ymax), int(xmax)
                xmin_, ymin_, xmax_, ymax_ = xmin, ymin, xmax, ymax
                wh_ratio = 0.5
                crop_w = xmax_ - xmin_
                crop_h = ymax_ - ymin_
                if crop_w > crop_h:#若宽大于高，将裁剪框尽量变为正方形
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
                image = image.crop((int(xmin_), int(ymin_), int(xmax_), int(ymax_)))
                #image.show()

                r_image, lines = yolo.detect_image(image)
                #print(lines)
                #r_image.show()
                #r_image.save(os.path.join(image_save_path, image_name))
                line_save = test_line.strip().split(' ')[0] +' '+ str(bbox_info)+' '+str(satellite_class)+' '+str(satellite_score)+' '+ str(xmin) +' '+ str(ymin)+' '+str(xmax)+ ' '+ str(ymax)+lines + ' ' + str(xmin_) + ',' + str(ymin_) + ',' + str(xmax_) + ',' + str(ymax_) + ',' + '0' + '\n'
                f.write(line_save)