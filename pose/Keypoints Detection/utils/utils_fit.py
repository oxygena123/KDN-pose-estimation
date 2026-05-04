import os

import torch
#from torch._dynamo.logging import pbar
from tqdm import tqdm# 可视化训练/验证进度的进度条库

from utils.utils import get_lr

# 参数名	作用
# model_train	训练模式的模型（通常开启 BN、Dropout 等训练层）
# model	原始模型（用于保存权重，避免保存训练模式的冗余参数）
# yolo_loss	YOLO 损失函数实例（已适配共面标签）
# loss_history	损失记录器（用于保存训练 / 验证损失，后续绘图）
# optimizer	优化器（如 Adam、SGD，用于更新模型参数）
# epoch	当前轮次（从 0 开始）
# epoch_step	训练集一个 Epoch 的迭代次数（训练集样本数 / 批次大小）
# epoch_step_val	验证集一个 Epoch 的迭代次数（验证集样本数 / 批次大小）
# gen	训练集数据生成器（输出：图像、目标框、共面标签）
# gen_val	验证集数据生成器（同 gen）
# Epoch	总训练轮次
# cuda	是否使用 GPU 加速（True/False）
# save_period	模型保存间隔（比如每 5 个 Epoch 保存一次）
# save_dir	模型保存目录
def fit_one_epoch(model_train, model, yolo_loss, loss_history, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, Epoch, cuda, save_period, save_dir):
    loss = 0
    val_loss = 0

    model_train.train()# 开启训练模式（BN层更新均值/方差，Dropout生效）
    print('Start Train')
    with tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3) as pbar:
        #创建进度条，total = epoch_step表示进度条总长度（迭代次数），desc显示当前Epoch信息
        for iteration, batch in enumerate(gen):
            if iteration >= epoch_step:# 防止迭代次数超过预设值（比如最后一批样本不足）
                break

            images, targets, coplanar_labels = batch  # 获取共面标签       从批次数据中解包：图像、目标框标签、共面标签

            # batch：生成器输出的一批数据，包含3部分：
            # images：批量图像（numpy
            # 数组，形状通常是[batch_size, 3, h, w]）；
            # targets：批量目标框标签（列表，每个元素是一个样本的目标框信息）；
            # coplanar_labels：批量共面标签（自定义的额外标签，用于损失计算）
            with torch.no_grad():#torch.no_grad()：该上下文内的操作不计算梯度（数据转换无需梯度，节省内存）
                if cuda:
                    images = torch.from_numpy(images).type(torch.FloatTensor).cuda()
                    targets = [torch.from_numpy(ann).type(torch.FloatTensor).cuda() for ann in targets]
                    coplanar_labels = [torch.from_numpy(a).type(torch.FloatTensor).cuda() for a in coplanar_labels]   # 转换为Tensor
                else:
                    images = torch.from_numpy(images).type(torch.FloatTensor)
                    targets = [torch.from_numpy(ann).type(torch.FloatTensor) for ann in targets]
                    coplanar_labels = [torch.from_numpy(a).type(torch.FloatTensor) for a in coplanar_labels]
                    #coplanar_labels = torch.from_numpy(coplanar_labels).type(torch.FloatTensor)  # 转换为Tensor；强制将张量的数据类型转为 torch.FloatTensor（即 32 位浮点型，等价于 torch.float32）

            optimizer.zero_grad()

            outputs= model_train(images)

            # 计算损失，传入共面标签
            loss_value = yolo_loss(outputs, targets, coplanar_labels)#yolo_loss(...)：调用自定义的 YOLO 损失函数，传入预测值、真实目标框、共面标签，计算当前批次的损失值。

            loss_value.backward()
            optimizer.step()

            loss += loss_value.item()

            # 更新进度条的显示信息：当前平均损失、当前学习率
            pbar.set_postfix(**{'loss': loss / (iteration + 1),
                                'lr': get_lr(optimizer)})

            pbar.update(1)
            # 新增：释放资源
            del images, targets, coplanar_labels, outputs, loss_value
            if cuda:
                torch.cuda.empty_cache()

    print('Finish Train')

    model_train.eval()
    print('Start Validation')
    with tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3) as pbar:
        for iteration, batch in enumerate(gen_val):
            if iteration >= epoch_step_val:
                break
            images, targets, coplanar_labels = batch # 获取共面标签
            with torch.no_grad():
                if cuda:
                    images = torch.from_numpy(images).type(torch.FloatTensor).cuda()
                    targets = [torch.from_numpy(ann).type(torch.FloatTensor).cuda() for ann in targets]
                    coplanar_labels = [torch.from_numpy(a).type(torch.FloatTensor).cuda() for a in coplanar_labels]
                    #coplanar_labels = torch.from_numpy(coplanar_labels).type(torch.FloatTensor).cuda()  # 转换为Tensor
                else:
                    images = torch.from_numpy(images).type(torch.FloatTensor)
                    targets = [torch.from_numpy(ann).type(torch.FloatTensor) for ann in targets]
                    coplanar_labels = [torch.from_numpy(a).type(torch.FloatTensor) for a in coplanar_labels]
                    #coplanar_labels = torch.from_numpy(coplanar_labels).type(torch.FloatTensor)  # 转换为Tensor

                #optimizer.zero_grad()

                outputs = model_train(images)

                loss_value = yolo_loss(outputs, targets, coplanar_labels)  # 计算损失，传入共面标签

            val_loss += loss_value.item()
            pbar.set_postfix(**{'val_loss': val_loss / (iteration + 1)})
            pbar.update(1)

    print('Finish Validation')

    loss_history.append_loss(epoch + 1, loss / epoch_step, val_loss / epoch_step_val)
    print('Epoch:'+ str(epoch + 1) + '/' + str(Epoch))
    print('Total Loss: %.3f || Val Loss: %.3f ' % (loss / epoch_step, val_loss / epoch_step_val))
    if (epoch + 1) % save_period == 0 or epoch + 1 == Epoch:
        torch.save(model.state_dict(), os.path.join(save_dir, "ep%03d-loss%.3f-val_loss%.3f.pth" % (epoch + 1, loss / epoch_step, val_loss / epoch_step_val)))
        #state_dict()：模型的 “状态字典”，本质是一个Python字典，键是层名，值是层的可训练参数（权重、偏置等）；
        #若save_dir="./weights"，文件名为ep005-loss0.234-val_loss0.345.pth，则拼接后路径为./weights/ep005-loss0.234-val_loss0.345.pth。