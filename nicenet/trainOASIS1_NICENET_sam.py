# -*- coding: utf-8 -*-
"""
动态LSDF (PyTorch 级联 - 两两随机配准版 - OASIS1 适配版 - 终极安全全精度 Float32 版)
彻底移除混合精度外壳，跑在纯净的 Float32 空间，从数学上杜绝一切 NaN 溢出崩溃
"""

import os
import glob
import sys
import random
from argparse import ArgumentParser

# external imports
import torch
torch.set_num_threads(4)  # 避免多线程竞争卡死
import torch.nn.functional as F
import numpy as np
import SimpleITK as sitk
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
from torch.utils.tensorboard import SummaryWriter

# project imports
import Model.NICENET_loss as losses  # 使用自适应设备和精度的损失函数
from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer
import gc

# def load_sam_features(feature_dir, sub_name, level, device):
#     """
#     在数据加载阶段直接完成多尺度三维插值。
#     输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式。
#     """
#     if level == 128:
#         file_suffix = '_fused_128.pt'
#         target_size = [80, 96, 80]    # 对应 Scale 1/2
#         c_dim = 32
#     elif level == 64:
#         file_suffix = '_fused_64.pt'
#         target_size = [40, 48, 40]    # 对应 Scale 1/4
#         c_dim = 64
#     else:
#         file_suffix = '_src_32.pt'
#         target_size = [20, 24, 20]    # 对应 Scale 1/8
#         c_dim = 256
        
#     try:
#         with torch.no_grad():
#             feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
#             feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
#             # 🌟 改动：开启异步传输
#             feat_pt = feat_pt.to(device, non_blocking=True)
#             feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
#             feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).contiguous()
#     except Exception as e:
#         feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float)
        
#     return feat_pytorch

def make_dirs(model_dir, log_dir):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

def train(gpu_id, lr, n_iterations, model_save_iter, train_dir, feature_dir, model_dir, log_dir):
    make_dirs(model_dir, log_dir)
    writer = SummaryWriter(log_dir)
    device = torch.device('cuda:{}'.format(gpu_id) if torch.cuda.is_available() else 'cpu')

    # 日志文件
    log_name = 'OASIS1_NICENET_sam_PyTorch_Pairwise'
    print("log_name: ", log_name)
    f_log = open(os.path.join(log_dir, log_name + ".txt"), "a")

    # 劫持全局的 SpatialTransformer.forward，保持 float32 空间变换
    original_stn_forward = SpatialTransformer.forward
    def patched_stn_forward(self, src, flow):
        return original_stn_forward(self, src.float(), flow.float())
    SpatialTransformer.forward = patched_stn_forward

    # 1. 查找全部脑图像路径 (对齐 OASIS-1 规范，扫入 train 文件夹下的 nii.gz)
    train_vol_names = glob.glob(os.path.join(train_dir, 'train', '*.nii.gz'))
    print("Number of raw images in folder: ", len(train_vol_names))

    vols_list = list(train_vol_names)
    print("Number of active subject images for pairwise registration: ", len(vols_list))

    # 2. 实例化 PyTorch 版级联网络
    Registrationnet = RegistrationNet(dim=3, vol_size=(160, 192, 160)).to(device)
    
    # 动态开启大模型融合内部的检查点（Gradient Checkpointing），释放显存
    if hasattr(Registrationnet, 'sam_fusion'):
        Registrationnet.sam_fusion.use_checkpoint = True
        print(">>> Dynamic Patch: Gradient Checkpointing enabled inside SAM Feature Fusion.")

    Registrationnet.train()
    # Registrationnet.load_state_dict(torch.load(os.path.join(model_dir, '170_Regmodel.pth'), map_location=device))
    opt = torch.optim.Adam(Registrationnet.parameters(), lr=lr)

    # 🌟 用于跨 Epoch 安全记录的浮点数占位符（断开计算图）
    last_loss_val = 0.0
    last_sim_val = 0.0
    last_grad_val = 0.0
    last_NJ_val = 0.0

    for step in range(1, n_iterations + 1):
        # 每个 Epoch 彻底打乱全部图像
        random.shuffle(vols_list)
        
        # 3. 两两不重复配对循环：步长为 2
        for i in range(0, len(vols_list) - 1, 2):
            fixed_img_path = vols_list[i]
            moving_img_path = vols_list[i + 1]

            # 采用 SimpleITK 读取并处理 Fixed 图像
            
            fixed_img = sitk.GetArrayFromImage(sitk.ReadImage(fixed_img_path))
            input_fixed = torch.from_numpy(fixed_img).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True).float()


            # 采用 SimpleITK 读取并处理 Moving 图像
            moving_img = sitk.GetArrayFromImage(sitk.ReadImage(moving_img_path))
            input_moving = torch.from_numpy(moving_img).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True).float()
            
            # 4. 动态对 Fixed 和 Moving 图像在 GPU 上进行多尺度下采样
            fix_down_2 = F.interpolate(input_fixed, scale_factor=0.5, mode='trilinear', align_corners=True)
            fix_down_4 = F.interpolate(input_fixed, scale_factor=0.25, mode='trilinear', align_corners=True)
            fix_down_8 = F.interpolate(input_fixed, scale_factor=0.125, mode='trilinear', align_corners=True)

            mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
            mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
            mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)
            
            # 5. 动态加载 Fixed 样本的 SAM 多尺度特征
            # fixed_base_clean = os.path.basename(fixed_img_path).replace('.nii.gz', '').replace('.nii', '')
            # f_128 = load_sam_features(feature_dir, fixed_base_clean, 128, device)
            # print(f"👉 检查 SAM 特征是否生效: {fixed_base_clean} | f_128 特征绝对值之和 = {f_128.abs().sum().item():.4f}")
            # f_64  = load_sam_features(feature_dir, fixed_base_clean, 64, device)
            # f_32  = load_sam_features(feature_dir, fixed_base_clean, 32, device)
            # fixed_feats = (f_128, f_64, f_32)
            fixed_feats = None

            # 6. 动态加载 Moving 样本的 SAM 多尺度特征
            # moving_base_clean = os.path.basename(moving_img_path).replace('.nii.gz', '').replace('.nii', '')
            # m_128 = load_sam_features(feature_dir, moving_base_clean, 128, device)
            # m_64  = load_sam_features(feature_dir, moving_base_clean, 64, device)
            # m_32  = load_sam_features(feature_dir, moving_base_clean, 32, device)
            # moving_feats = (m_128, m_64, m_32)
            moving_feats = None

            # 7. 前向估计
            outputs = Registrationnet(
                input_moving, input_fixed, 
                moving_feats=moving_feats, fixed_feats=fixed_feats,
                mov_down_2=mov_down_2, mov_down_4=mov_down_4, mov_down_8=mov_down_8
            )
            
            outputs = [x.float() for x in outputs]
                
            (flow_1, warped_mov_1, 
             flow_2, warped_mov_2, 
             flow_3, warped_mov_3, 
             flow_4, warped_mov_4) = outputs
            
            # 计算多尺度基本损失分项
            sim_loss1 = losses.ncc_loss1(warped_mov_1, input_fixed)
            sim_loss2 = losses.ncc_loss1(warped_mov_2, fix_down_2)
            sim_loss3 = losses.ncc_loss1(warped_mov_3, fix_down_4)
            sim_loss4 = losses.ncc_loss1(warped_mov_4, fix_down_8)
            
            # 变形场平滑 (gradient loss)
            grad_loss1 = losses.gradient_loss(flow_1)
            grad_loss2 = losses.gradient_loss(flow_2)
            grad_loss3 = losses.gradient_loss(flow_3)
            grad_loss4 = losses.gradient_loss(flow_4)
            
            # 雅可比行列式拓扑保持 (Jacobian loss)
            NJ_loss1 = losses.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1))
            NJ_loss2 = losses.NJ_loss()(flow_2.permute(0, 2, 3, 4, 1))
            NJ_loss3 = losses.NJ_loss()(flow_3.permute(0, 2, 3, 4, 1))
            NJ_loss4 = losses.NJ_loss()(flow_4.permute(0, 2, 3, 4, 1))
            
            # 汇总总 Loss
            loss = (1.0 * grad_loss1 + 1e-5 * NJ_loss1 + 1.0 * sim_loss1) + \
                   (0.5 * grad_loss2 + 5e-6 * NJ_loss2 + 0.5 * sim_loss2) + \
                   (0.25 * grad_loss3 + 2.5e-6 * NJ_loss3 + 0.25 * sim_loss3) + \
                   (0.125 * grad_loss4 + 1.25e-6 * NJ_loss4 + 0.125 * sim_loss4)
            
            simloss_log = 1.0 * sim_loss1 + 0.5 * sim_loss2 + 0.25 * sim_loss3 + 0.125 * sim_loss4
            gradloss_log = 1.0 * grad_loss1 + 0.5 * grad_loss2 + 0.25 * grad_loss3 + 0.125 * grad_loss4
            NJloss_log = 1e-5 * NJ_loss1 + 5e-6 * NJ_loss2 + 2.5e-6 * NJ_loss3 + 1.25e-6 * NJ_loss4

            # 🌟🌟 核心安全修改：用 .item() 剥离计算图，转换为纯 Python 浮点数，彻底切断显存泄露
            last_loss_val = loss.item()
            last_sim_val = simloss_log.item()
            last_grad_val = gradloss_log.item()
            last_NJ_val = NJloss_log.item()

            print("step: %d pair: %d loss: %f sim: %f grad: %f NJ: %f"
                  % (step, i // 2, last_loss_val, last_sim_val, last_grad_val, last_NJ_val), flush=True)
            print("%d,%d,%f,%f,%f,%f"
                  % (step, i // 2, last_loss_val, last_sim_val, last_grad_val, last_NJ_val), file=f_log)
            
            # 8. 直接进行高保真反向传播与优化器更新
            opt.zero_grad() 
            loss.backward()
            
            # # 配合标准 L2 范数梯度裁剪（阈值设为 1.0）
            # torch.nn.utils.clip_grad_norm_(Registrationnet.parameters(), max_norm=1.0)
            opt.step()
            if (i // 2) % 20 == 0:
                gc.collect()
            
            
 
            
        if (step % model_save_iter == 0):
            # 🌟🌟 核心安全修改：写入 TensorBoard 时，使用的是前面用 .item() 剥离出来的浮点数，安全无痛
            writer.add_scalar("loss", last_loss_val, step)
            writer.add_scalar("sim_loss", last_sim_val, step)
            writer.add_scalar("grad_loss", last_grad_val, step)
            writer.add_scalar("NJ_loss", last_NJ_val, step)
            
            save_file_name = os.path.join(model_dir, '%d_Regmodel.pth' % step)
            torch.save(Registrationnet.state_dict(), save_file_name)
            
    f_log.close()
    writer.close()

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0,
                        dest="gpu_id", help="gpu id number")
    parser.add_argument("--lr", type=float, 
                        dest="lr", default=1e-4, help="learning rate") 
    parser.add_argument("--iters", type=int, 
                        dest="n_iterations", default=301,
                        help="number of iterations")
    parser.add_argument("--checkpoint_iter", type=int,
                        dest="model_save_iter", default=10, 
                        help="frequency of model saves")
    
    # 路径参数
    parser.add_argument("--train_dir", type=str, dest="train_dir", 
                        default="/data_10T/dcy/data/OASIS11/",
                        help="data folder with training vols")
    parser.add_argument("--feature_dir", type=str, dest="feature_dir", 
                        default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/",
                        help="folder with pre-extracted features")
    
    # 存储路径名调整为 OASIS1
    parser.add_argument("--model_dir", type=str, dest="model_dir", 
                        default="model_result/OASIS1_NICENET-1e-5s_jixian/",
                        help="folder to save model weights")
    parser.add_argument("--Log_dir", type=str, dest="log_dir", 
                        default="Log/OASIS1_NICENET-1e-5s_jixian/",
                        help="folder to save logs")

    args = parser.parse_args()
    train(**vars(args))