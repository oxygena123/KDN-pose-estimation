#-*- codeing = utf-8 -*-
#@Time : 2024-01-16 10:47
#@Author : 袁浩然
#@File : pillow_test.py
#@Software : PyCharm
from PIL import Image, ImageDraw, ImageFont

# 创建一个空白图像
image = Image.new('RGB', (500, 500), color=(255, 255, 255))

# 创建一个ImageDraw对象
draw = ImageDraw.Draw(image)

# 选择一个字体和大小
font = ImageFont.truetype('arial.ttf', 36)

# 要测量的文本
text = "Hello, World!"

# 获取文本的尺寸
text_size = draw.textbbox(text, font)

print("Text size:", text_size)