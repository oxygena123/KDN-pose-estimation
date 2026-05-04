import datetime
import os

import torch
import matplotlib
matplotlib.use('Agg')
import scipy.signal
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter#PyTorch 自带的 TensorBoard 接口，用于将损失等指标写入日志，方便在 TensorBoard 中可视化。


class LossHistory():#用于管理损失的记录、保存和可视化
    def __init__(self, log_dir, model, input_shape):
        time_str        = datetime.datetime.strftime(datetime.datetime.now(),'%Y_%m_%d_%H_%M_%S')
        self.log_dir    = os.path.join(log_dir, "loss_" + str(time_str))
        self.losses     = []
        self.val_loss   = []
        
        os.makedirs(self.log_dir)
        self.writer     = SummaryWriter(self.log_dir)#初始化 SummaryWriter，将 TensorBoard 日志写入上述目录。
        try:
            dummy_input     = torch.randn(2, 3, input_shape[0], input_shape[1])#生成一个虚拟输入（批量大小 2、3 通道、input_shape 高宽），模拟模型的真实输入
            self.writer.add_graph(model, dummy_input)#add_graph：将模型的计算图写入 TensorBoard，方便可视化网络结构；
        except:
            pass

    def append_loss(self, epoch, loss, val_loss):
        #epoch：当前训练的轮数；
        #loss：当前轮的训练损失；
        #val_loss：当前轮的验证损失
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.losses.append(loss)
        self.val_loss.append(val_loss)

        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(str(loss))
            f.write("\n")#将训练损失写入 epoch_loss.txt 文件（追加模式 'a'），每行一个损失值，方便后续查看原始数据。
        with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
            f.write(str(val_loss))
            f.write("\n")

        self.writer.add_scalar('loss', loss, epoch)     #将训练 / 验证损失写入 TensorBoard：
        self.writer.add_scalar('val_loss', val_loss, epoch)
        self.loss_plot()#调用 loss_plot 方法，绘制并保存最新的损失曲线图片

    def loss_plot(self):
        iters = range(len(self.losses))#生成横坐标（轮数）

        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth = 2, label='train loss')
        plt.plot(iters, self.val_loss, 'coral', linewidth = 2, label='val loss')
        try:
            if len(self.losses) < 25:
                num = 5
            else:
                num = 15
            #萨维茨基 - 高雷滤波器，用于平滑曲线（参数：待平滑数据、窗口大小、多项式阶数）；
            #窗口大小 num：损失数据少于 25 个时用 5，否则用 15（窗口越大，曲线越平滑）；
            plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle = '--', linewidth = 2, label='smooth train loss')
            plt.plot(iters, scipy.signal.savgol_filter(self.val_loss, num, 3), '#8B4513', linestyle = '--', linewidth = 2, label='smooth val loss')
        except:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc="upper right")## 显示图例，位置在右上角

        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"))#将绘制好的图片保存到日志目录，文件名为 epoch_loss.png（每轮都会覆盖，保持最新）

        plt.cla()
        plt.close("all")
