import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from nets.yolo import YoloBody
from nets.yolo_training import (YOLOLoss, get_lr_scheduler, set_optimizer_lr,
                                weights_init)
from utils.callbacks import LossHistory
from utils.dataloader import YoloDataset, yolo_dataset_collate
from utils.utils import get_classes
from utils.utils_fit import fit_one_epoch

import os


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    Cuda = True
    classes_path = 'model_data/point_classes.txt'
    model_path = 'model_data/yolox_s.pth'
    input_shape = [224, 224]
    phi = 's'# YOLOX 模型规模（s/m/l/x，对应不同深度/宽度系数）
    mosaic = False

    Init_Epoch = 0
    Freeze_Epoch = 50
    Freeze_batch_size = 16

    UnFreeze_Epoch = 300
    Unfreeze_batch_size = 16

    Freeze_Train = True

    Init_lr = 1e-2
    Min_lr = Init_lr * 0.01

    optimizer_type = "sgd"
    momentum = 0.937
    weight_decay = 5e-4

    lr_decay_type = "cos"

    save_period = 1

    save_dir = 'logs20241113'

    num_workers = 0## 数据加载的线程数（加速数据读取）

    # 获得图片路径和标签
    # train_annotation_path = 'satellite_detreg_train_best_withdet.txt'
    # val_annotation_path = 'satellite_detreg_val_best_withdet.txt'
    train_annotation_path = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\shuffle_train1.txt'
    val_annotation_path = r'D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\shuffle_val1.txt'
    #coplanar_annotation_path =r"D:\deep-learning\positionmeasure\Spacecrafts-6D-Pose-Estimation-main\pose\Wireframe Model Recovery\owntry\caplanar_labels2.txt"
    class_names, num_classes = get_classes(classes_path)#获得所有类别

    model = YoloBody(num_classes, phi)#获得主干网络模型
    weights_init(model)#对模型各层权重初始化
    if model_path != '':
        print('Load weights {}.'.format(model_path))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model_dict = model.state_dict()#获取模型当前的参数字典（包含模型所有层的参数名和形状）
        pretrained_dict = torch.load(model_path, map_location=device)# 加载预训练权重文件到指定设备   # map_location：确保权重加载到和模型一致的设备上，避免设备不匹配报错
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if np.shape(model_dict[k]) == np.shape(v)}
        # 关键：过滤出形状匹配的权重参数# 只保留预训练权重中，参数名和形状都与当前模型一致的条目
        model_dict.update(pretrained_dict)
        # 用匹配的预训练权重更新模型的参数字典# 未匹配的参数（如自定义分类头）会保留模型初始化的默认值
        model.load_state_dict(model_dict)#将更新后的参数字典加载到模型中，完成权重赋值

    yolo_loss = YOLOLoss(num_classes, start_weights=50)#定义损失计算实例
    loss_history = LossHistory(save_dir, model, input_shape=input_shape)#定义损失记录，#用于管理损失的记录、保存和可视化

    model_train = model.train()
    #coplanar_labels=[]
    if Cuda:
        model_train = torch.nn.DataParallel(model)# 多GPU并行训练（即使单GPU也兼容）
        cudnn.benchmark = True# 启用CUDNN基准模式，加速卷积运算
        model_train = model_train.cuda()# 将模型移到GPU

    with open(train_annotation_path, encoding='utf-8') as f:
        train_lines = f.readlines()
    with open(val_annotation_path, encoding='utf-8') as f:
        val_lines = f.readlines()
    # with open(coplanar_annotation_path,encoding='utf-8') as f:
    #     coplanar_lines = f.readlines()
    #     for line in coplanar_lines:
    #         line = line.strip()  # 去除空白字符
    #         if not line:
    #             continue  # 跳过空
    #         #arr = list(map(int, line[1:-1].split(',')))
    #         arr = float(line)
    #         coplanar_labels.append(arr)#一个包含十一个共面概率的列表
    num_train = len(train_lines)
    num_val = len(val_lines)

    if True:# 固定写法，开启训练流程
        UnFreeze_flag = False
        if Freeze_Train:# 冻结主干网络参数（不更新梯度），只训练分类/回归头
            for param in model.backbone.parameters():
                param.requires_grad = False

        batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size# 确定当前批次大小（冻结阶段用Freeze_batch_size）

        nbs = 64# 学习率按批次大小缩放（参考YOLOX官方配置，nbs=64为基准批次）
        Init_lr_fit = max(batch_size / nbs * Init_lr, 1e-4)
        Min_lr_fit = max(batch_size / nbs * Min_lr, 1e-6)

        pg0, pg1, pg2 = [], [], []  # 分三组参数：pg0(BatchNorm)、pg1(权重)、pg2(偏置)
        for k, v in model.named_modules():
            if hasattr(v, "bias") and isinstance(v.bias, nn.Parameter):# 分组1：偏置参数（无权重衰减）
                pg2.append(v.bias)    
            if isinstance(v, nn.BatchNorm2d) or "bn" in k: # 分组2：BatchNorm层权重（无权重衰减）
                pg0.append(v.weight)    
            elif hasattr(v, "weight") and isinstance(v.weight, nn.Parameter):# 分组3：其他层权重（有权重衰减）
                pg1.append(v.weight)
         # 根据优化器类型创建优化器（pg0无衰减，pg1有衰减，pg2无衰减）
        optimizer = {
            'adam'  : optim.Adam(pg0, Init_lr_fit, betas=(momentum, 0.999)),
            'sgd'   : optim.SGD(pg0, Init_lr_fit, momentum=momentum, nesterov=True)
        }[optimizer_type]
        optimizer.add_param_group({"params": pg1, "weight_decay": weight_decay})
        optimizer.add_param_group({"params": pg2})

        lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)#动态调整每一轮次的学习率

        epoch_step = num_train // batch_size
        epoch_step_val = num_val // batch_size
        
        if epoch_step == 0 or epoch_step_val == 0:
            raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

        #train_dataset = YoloDataset(train_lines, coplanar_labels,input_shape, num_classes, epoch_length=UnFreeze_Epoch, mosaic=mosaic, train=True, task='det')
        #val_dataset = YoloDataset(val_lines,coplanar_labels,input_shape, num_classes, epoch_length=UnFreeze_Epoch, mosaic=False, train=False, task='det')
        train_dataset = YoloDataset(train_lines, input_shape, num_classes, epoch_length=UnFreeze_Epoch, mosaic=mosaic, train=True, task='det')
        val_dataset = YoloDataset(val_lines,input_shape, num_classes, epoch_length=UnFreeze_Epoch, mosaic=False, train=False, task='det')
        gen = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                drop_last=True, collate_fn=yolo_dataset_collate)# 训练集数据加载器（打乱、批量、多线程、丢弃最后不足批次的样本）
        gen_val = DataLoader(val_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                    drop_last=True, collate_fn=yolo_dataset_collate)# 验证集数据加载器（同上，shuffle=True不影响验证，仅打乱顺序）

        for epoch in range(Init_Epoch, UnFreeze_Epoch):# 从初始轮数到总轮数循环
            if epoch >= Freeze_Epoch and not UnFreeze_flag and Freeze_Train:# 当轮数达到Freeze_Epoch且未解冻时，执行解冻操作
                batch_size = Unfreeze_batch_size

                nbs = 64
                Init_lr_fit = max(batch_size / nbs * Init_lr, 1e-4)
                Min_lr_fit = max(batch_size / nbs * Min_lr, 1e-6)

                lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)
                
                for param in model.backbone.parameters():
                    param.requires_grad = True

                epoch_step = num_train // batch_size
                epoch_step_val = num_val // batch_size

                if epoch_step == 0 or epoch_step_val == 0:
                    raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

                gen = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                                            drop_last=True, collate_fn=yolo_dataset_collate)
                gen_val = DataLoader(val_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                                            drop_last=True, collate_fn=yolo_dataset_collate)

                UnFreeze_flag = True

            gen.dataset.epoch_now = epoch
            gen_val.dataset.epoch_now = epoch

            set_optimizer_lr(optimizer, lr_scheduler_func, epoch)#计算该轮的学习率，并为每个参数设置对应的学习率

            fit_one_epoch(model_train, model, yolo_loss, loss_history, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, UnFreeze_Epoch, Cuda, save_period, save_dir)
