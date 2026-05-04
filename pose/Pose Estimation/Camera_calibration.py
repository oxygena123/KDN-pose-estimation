#-*- codeing = utf-8 -*-
#@Time : 2024-05-28 10:44
#@Author : 袁浩然
#@File : Camera_calibration.py
#@Software : PyCharm
import cv2
import numpy as np
import glob
from sys import platform
##相机标定方法
def get_image_name(path):
	if platform == "win32":
		pos = path.rfind("\\")
	elif platform == "linux":
		pos = path.rfind("/")
	else:
		raise Exception("Error: Unsupported platform: {platform}")

	return path[pos+1:len(path)-4]

def camera_calibration(checkerboard_size, path):
	images = glob.glob(path)
	if len(images) == 0:
		raise Exception("Error: the requested images were not found: {path}")

	if platform == "win32":
		pos = images[0].rfind("\\")
	elif platform == "linux":
		pos = images[0].rfind("/")
	else:
		raise Exception("Error: Unsupported platform: {platform}")

	path_result = images[0][0:pos+1]

	# the world coordinates for 3D points，填充3D点的X、Y坐标（Z坐标保持0）
	pts_3d_world_coord = np.zeros((1, checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
	#pts_3d_world_coord = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)（修改后）
	pts_3d_world_coord[0,:,:2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
	#pts_3d_world_coord[:,:2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)（修改后）
	# np.mgrid[0:W, 0:H]：分别生成W行H列的网格x坐标和网格y坐标（比如W=11, H=13），输出是(2,11,13)的数组
	# .T：转置为(11,13,2)，把(X,Y)坐标对应到网格的每个位置
	# .reshape(-1, 2)：展平为(143, 2)的一维数组，每个元素是一个角点的(X,Y)坐标
	#print(f"pts_3d_world_coord: {pts_3d_world_coord}")

	# store vectors of 3D points for each checkerboard image
	pts_3d = []
	# store vectors of 2D points for each checkerboard image
	pts_2d = []

	for name in images:
		frame = cv2.imread(name)
		if frame is None:
			raise Exception("Error: fail to read image: {frame}")

		gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
		## 检测棋盘格角点，2d坐标
		#   CALIB_CB_ADAPTIVE_THRESH：自适应阈值分割
		#   CALIB_CB_FAST_CHECK：快速检查是否有棋盘格，加速检测
		#   CALIB_CB_NORMALIZE_IMAGE：归一化图像亮度和对比度
		# 返回值1：ret → 布尔值，True表示检测到所有角点，False表示检测失败
		# 返回值2：pts_corners → 检测到的角点坐标，形状(143, 1, 2)，每个角点是(x,y)像素坐标
		ret, pts_corners = cv2.findChessboardCorners(gray, checkerboard_size, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
		if ret != True:
			raise Exception("Error: fail to find chess board corners: {name}")

		#  定义亚像素角点细化的终止条件
		# TERM_CRITERIA_EPS：达到精度阈值时停止
		# TERM_CRITERIA_MAX_ITER：达到最大迭代次数时停止
		# 30：最大迭代次数
		# 0.001：精度阈值（角点坐标变化小于此值则停止）
		criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

		# refining pixel coordinates for given 2d points
		# 细化角点坐标（亚像素级）
		# 提升角点坐标的精度（从像素级到亚像素级，比如x=100.23, y=50.78）
		# 参数1：gray → 灰度图
		# 参数2：pts_corners → 初始角点坐标
		# 参数3：(11,11) → 搜索窗口大小（围绕初始角点的搜索范围）
		# 参数4：(-1,-1) → 死区大小（-1表示无死区）
		# 参数5：criteria → 终止条件
		# 返回值：细化后的角点坐标，形状仍为(143, 1, 2)，但坐标更精准
		pts_corners = cv2.cornerSubPix(gray, pts_corners, (11,11), (-1,-1), criteria)

		# displaying the detected corner points on the checker board
		frame = cv2.drawChessboardCorners(frame, checkerboard_size, pts_corners, ret)

		pts_3d.append(pts_3d_world_coord)
		pts_2d.append(pts_corners)

		#cv2.imshow("Image", frame)
		#cv2.waitKey(0)
		cv2.imwrite(path_result + "result_" + get_image_name(name) + ".png", frame)
	#cv2.calibrateCamera 是 OpenCV 中实现相机标定的核心函数，通过多组3d-2d匹配图像来计算相机内外参；
	ret, camera_matrix, dist_coeffs, R, t = cv2.calibrateCamera(pts_3d, pts_2d, gray.shape[::-1], None, None)
	print(f"Camera matrix:\n{camera_matrix}")#输出内参矩阵
	print(f"dist_coeffs:\n{dist_coeffs}")#输出畸变系数
	print(f"R:\n{R}")#输出旋转四元数
	print(f"t:\n{t}")#输出平移向量

if __name__ == "__main__":
	# the dimensions of checkerboard
	CHECKERBOARD = (11, 13)
	# images path
	path = "../../test_images/camera_calibration/*.jpg"
	camera_calibration(CHECKERBOARD, path)

	print("test finish")