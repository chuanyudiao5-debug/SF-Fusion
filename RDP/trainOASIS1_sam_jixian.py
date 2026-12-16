# -*- coding: utf-8 -*-
"""
train_OASIS1_RDP_baseline.py
OASIS-1 纯图像配准基线 (Baseline) 训练脚本
完全不加载任何 SAM 大模型特征，跑在纯净的 RDP 架构下
"""

import os
import glob
import warnings
import sys
import argparse

# external imports
import torch
import numpy as np
import SimpleITK as sitk
from torch.optim import Adam
import torch.utils.data as Data
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

# internal imports
import losses_my
from generators import Dataset
from models_sam import RDP


def make_dirs(model_dir, log_dir):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)


def train(args):
    make_dirs(args.model_dir, args.Log_dir)
    writer = SummaryWriter(args.Log_dir)
    
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    log_name = 'OASIS1-RDP-Baseline'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")  
    
    img_size = (160, 192, 160)
    # 实例化 RDP 模型
    model = RDP(img_size, channels=16, use_checkpoint=False).to(device)
    model.train()
    
    # 🌟 若需要断点续训，可通过 --resume 传入路径，否则默认从头随机初始化开始训练
    if args.resume and os.path.exists(args.resume):
        print(f">>> Loading checkpoint from {args.resume}")
        model.load_state_dict(torch.load(args.resume, map_location=device))
        
    # 🌟 优化器：仅优化参与反向传播的网络参数（排除未启用的 sam_fusion 分支）
    active_params = [p for n, p in model.named_parameters() if 'sam_fusion' not in n]
    opt = Adam(active_params, lr=args.lr)

    # 读取 OASIS-1 训练集图像
    train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
    if len(train_files) == 0:
        train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii'))
        
    DS = Dataset(files=train_files) 
    print("Number of OASIS-1 training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
   
    last_loss_val = 0.0
    last_sim_val = 0.0
    last_grad_val = 0.0

    # 🌟 从第 1 轮正式开始训练
    for i in range(args.start_epoch, args.epoch + 1):
        for data in DL:
            gray, name = data
            
            input_moving = gray[0:1].to(device).float()
            input_fixed = gray[1:2].to(device).float()
            
            # 🌟 前向传播：完全不传 moving_feats 和 fixed_feats（自动走纯图像基线分支）
            flow_1, warped1 = model(input_moving, input_fixed)

            # 计算损失
            sim_loss1 = losses_my.ncc_loss(warped1, input_fixed)
            grad_loss1 = losses_my.gradient_loss(flow_1)
            
            loss = sim_loss1 + args.alpha * grad_loss1 
            
            last_loss_val = loss.item()
            last_sim_val = sim_loss1.item()
            last_grad_val = grad_loss1.item()

            print("Epoch: %d pair: %s loss: %f sim: %f grad: %f"
                  % (i, str(name), last_loss_val, last_sim_val, last_grad_val), flush=True)                                                                                                         
            print("%d, %s, %f, %f, %f"
                  % (i, str(name), last_loss_val, last_sim_val, last_grad_val), file=f)
           
            opt.zero_grad() 
            loss.backward() 
            opt.step()
            
            # 及时释放局部变量显存
            del input_moving, input_fixed, warped1, flow_1, data, gray
            del loss, sim_loss1, grad_loss1
            
        # 周期性保存权重与记录日志
        if (i % 10 == 0):
            writer.add_scalar("loss", last_loss_val, i)
            writer.add_scalar("sim_loss1", last_sim_val, i)
            writer.add_scalar("grad_loss1", last_grad_val, i)
            
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
            torch.cuda.empty_cache()
            
    f.close()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, dest="gpu", default='1', help="GPU ID")
    parser.add_argument("--lr", type=float, dest="lr", default=1e-4, help="Learning Rate")
    parser.add_argument("--start_epoch", type=int, default=1, help="Start Epoch")
    parser.add_argument("--epoch", type=int, dest="epoch", default=300, help="Total Epochs")
    parser.add_argument("--batch_size", type=int, dest="batch_size", default=2, help="Batch Size")
    parser.add_argument("--alpha", type=float, dest="alpha", default=1, help="Regularization Parameter Weight")
    
    # 路径配置（基线专属目录）
    parser.add_argument("--train_dir", type=str, dest="train_dir", 
                        default="/data_10T/dcy/data/OASIS11/", 
                        help="OASIS-1 base data folder")
    parser.add_argument("--model_dir", type=str, dest="model_dir", 
                        default="model/OASIS1_baseline_RDP/", 
                        help="Baseline model checkpoint saving dir")
    parser.add_argument("--Log_dir", type=str, dest="Log_dir", 
                        default="logs/OASIS1_baseline_RDP/", 
                        help="Baseline Tensorboard log saving dir")
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint path to resume")
    
    args = parser.parse_args()
    train(args)