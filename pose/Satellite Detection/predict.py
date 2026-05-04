import time

import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from yolo import YOLO
import os

if __name__ == "__main__":
    yolo = YOLO()
    mode = "predict"

    if mode == "predict":
        # cap = cv2.VideoCapture(1)
        # if not cap.isOpened():
        #     print("Error opening video stream or file")
        #     exit()
        #
        # # 获取视频流的分辨率
        # frame_width = int(cap.get(3))
        # frame_height = int(cap.get(4))
        #
        # # 设置视频编码器和输出视频文件
        # fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 选择一个编码器，例如mp4v用于MP4文件
        # out = cv2.VideoWriter('output_video.mp4', fourcc, 20.0, (frame_width, frame_height))  # 20.0是帧率
        #
        # while cap.isOpened():
        #     ret, frame = cap.read()
        #     if not ret:
        #         print("Can't receive frame (stream end?). Exiting ...")
        #         break
        #
        #     if isinstance(frame, np.ndarray):
        #         frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        #
        #     detected_frame, lines = yolo.detect_image(frame)
        #
        #     if isinstance(detected_frame, Image.Image):
        #         detected_frame = cv2.cvtColor(np.array(detected_frame), cv2.COLOR_RGB2BGR)
        #
        #     # 写入处理后的帧到视频文件
        #     out.write(detected_frame)
        #
        #     # 显示结果图像（如果需要的话）
        #     cv2.imshow('Pose Estimation', detected_frame)
        #
        #     # 退出条件，例如按'q'键退出
        #     if cv2.waitKey(1) & 0xFF == ord('q'):
        #         break
        #
        # # 释放资源并关闭窗口
        # cap.release()
        # out.release()  # 释放VideoWriter对象
        # cv2.destroyAllWindows()

        '''获取预测的 crop image'''
        test_txt = 'real_img.txt'
        #test_txt=r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\shuffle_test.txt'
        image_save_path = '/crop/test/'
        #line_save_path = 'satellite_detection_test_2026.txt'
        line_save_path = 'real.txt'
        with open(test_txt, 'r') as f:
            test_lines = f.readlines()
        with open(line_save_path, 'w') as f:
            for test_line in test_lines:
                image_name = test_line.split(' ')[0].split('/')[-1]
                image = Image.open(test_line.split(' ')[0])
                #image.show()
                print(test_line.split(' ')[0])
                r_image, lines = yolo.detect_image(image)
                # r_image.show()
                # top, left, bottom, right = lines.strip().split(' ')[-4:]
                # top = int(top)
                # left = int(left)
                # bottom = int(bottom)
                # right = int(right)
                # image_save = cv2.imread(test_line.split(' ')[0])
                # top = max(0, top - 20)
                # left = max(0, left - 20)
                # bottom = min(image_save.shape[0], bottom+20)
                # right = min(image_save.shape[1], right+20)
                # image_save = image_save[top:bottom, left:right]
                # fig = plt.figure()
                # ax = fig.subplots()
                # #ax.imshow(r_image)
                # # 将 PIL Image 对象转换为 NumPy 数组
                # r_image_np = np.array(r_image)
                # fig.savefig(r"D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\Spacecrafts-6D-Pose-Estimation-main\Satellite Detection\crop\test\{}".format(image_name.replace('jpg', 'png')))
                # cv2.imwrite(r"D:\spacecraft pose estimation\Spacecrafts-6D-Pose-Estimation-main\Spacecrafts-6D-Pose-Estimation-main\Satellite Detection\crop\test\{}".format(image_name),r_image_np)
                line_save = test_line.strip().split(' ')[0] + lines + '\n'
                f.write(line_save)