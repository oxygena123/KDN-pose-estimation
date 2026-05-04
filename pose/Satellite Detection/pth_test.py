#-*- codeing = utf-8 -*-
#@Time : 2024-01-18 13:18
#@Author : 袁浩然
#@File : pth_test.py
#@Software : PyCharm
import torch
import torchvision
from PIL import Image
from yolo import YOLO
import cv2

image_path = "./train/img000001.jpg"
img = Image.open(image_path)
img = img.convert("RGB")
print(img)

yolo = YOLO(classes_path='.\model_data\satellite_classes.txt', model_path='.\logs20240530_detection\ep300-loss1.524-val_loss1.668.pth')
yolo.generate()
with torch.no_grad():
    output,line = yolo.detect_image(img)
output.show()
print(output)