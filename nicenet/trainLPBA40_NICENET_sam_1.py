# -*- coding: utf-8 -*-
"""
动态LSDF (PyTorch 级联 - 两两随机配准版)
严格对齐 SimpleITK [Z, Y, X] 空间轴并完美兼容 PyTorch 大模型特征 (修复版)
"""

import os
import glob
import sys
import random
from argparse import ArgumentParser

# external imports
import torch
import torch.nn.functional as F
import numpy as np

import SimpleITK as sitk
from torch.utils.tensorboard import SummaryWriter

# project imports
import Model.NICENET_loss as losses  # 使用自适应设备和精度的损失函数
from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer

# =====================================================================
# 大模型多尺度特征的读取和 CPU 高性能插值缩放（对齐训练精度设计并防止报错）
# =====================================================================
def load_sam_features(feature_dir, sub_name, level, device):
    """
    在数据加载阶段直接完成多尺度三维插值。
    输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式。
    """
    if level == 128:
        file_suffix = '_fused_128.pt'
        target_size = [80, 96, 80]    # 对应 Scale 1/2
        c_dim = 32
    elif level == 64:
        file_suffix = '_fused_64.pt'
        target_size = [40, 48, 40]    # 对应 Scale 1/4
        c_dim = 64
    else:
        file_suffix = '_src_32.pt'
        target_size = [20, 24, 20]    # 对应 Scale 1/8
        c_dim = 256
        
    try:
        # 1. 载入原始 PyTorch 特征，并【显式转为 float()】彻底防止 CPU 插值时 Half 类型的底层报错
        feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
        
        # 2. 转换为 PyTorch 标准 3D 插值布局: [Batch=S, Channel=C, Depth=D_original, Height=H, Width=W]
        feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
        # 3. 使用 PyTorch 进行多尺度下采样
        feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
        # 4. 转置为 PyTorch 专用的 [D_target, S, C_target, H_target, W_target] 布局
        feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
        
        # 5. 严格对齐训练精度设计：增加 Batch 维度并在显卡端使用 Half 精度以节省显存
        if device.type == 'cuda':
            feat_pytorch = feat_pytorch.unsqueeze(0).to(device).half()
        else:
            feat_pytorch = feat_pytorch.unsqueeze(0).to(device).float()
    except Exception as e:
        # 特征加载失败时的全零填充
        if device.type == 'cuda':
            feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.half)
        else:
            feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float)
        
    return feat_pytorch

def make_dirs(model_dir, log_dir):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

def train(gpu_id, lr, n_iterations, model_save_iter, train_dir, feature_dir, model_dir, log_dir):
    make_dirs(model_dir, log_dir)
    writer = SummaryWriter(log_dir)
    device = torch.device('cuda:{}'.format(gpu_id) if torch.cuda.is_available() else 'cpu')

    # 日志文件
    log_name = 'LPBA40_NICENET_sam_PyTorch_Pairwise'
    print("log_name: ", log_name)
    f_log = open(os.path.join(log_dir, log_name + ".txt"), "a")

    # 劫持全局的 SpatialTransformer.forward，在 PyTorch 混合精度下进行 float32 空间变换
    original_stn_forward = SpatialTransformer.forward
    def patched_stn_forward(self, src, flow):
        with torch.cuda.amp.autocast(enabled=False):
            return original_stn_forward(self, src.float(), flow.float())
    SpatialTransformer.forward = patched_stn_forward

    # 1. 查找全部脑图像路径
    train_vol_names = glob.glob(os.path.join(train_dir, 'train', '*'))
    print("Number of raw images in folder: ", len(train_vol_names))

    # 2. 保留全部图像参与两两配对
    vols_list = list(train_vol_names)
    print("Number of active subject images for pairwise registration: ", len(vols_list))

    # 3. 实例化 PyTorch 版级联网络
    Registrationnet = RegistrationNet(dim=3, vol_size=(160, 192, 160)).to(device)
    
    # 动态开启大模型融合内部的检查点（Gradient Checkpointing），释放显存
    if hasattr(Registrationnet, 'sam_fusion'):
        Registrationnet.sam_fusion.use_checkpoint = True
        print(">>> Dynamic Patch: Gradient Checkpointing enabled inside SAM Feature Fusion.")

    # 载入已有权重 (若有)
    # checkpoint_path = '/home/data_10T/dcy/SAMRegNet/new_model_result/IMRISLSDF_GAI/LPBA40/IMRISLSDF_GAI_with_SAM_kongjian_gai1/210.pth'
    # if os.path.exists(checkpoint_path):
    #     Registrationnet.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=False)
    
    Registrationnet.train()
    opt = torch.optim.Adam(Registrationnet.parameters(), lr=lr)
    
    # 初始化 PyTorch 混合精度梯度缩放器 (GradScaler)
    scaler = torch.cuda.amp.GradScaler()

    for step in range(1, n_iterations + 1):
        # 每个 Epoch 彻底打乱全部图像
        random.shuffle(vols_list)
        
        # 4. 两两不重复配对循环：步长为 2
        for i in range(0, len(vols_list) - 1, 2):
            fixed_img_path = vols_list[i]
            moving_img_path = vols_list[i + 1]

            # 🌟 采用 SimpleITK 读取并处理 Fixed 图像，保证 [Z, Y, X] 空间对齐 🌟
            fixed_img = sitk.GetArrayFromImage(sitk.ReadImage(fixed_img_path))
            input_fixed = torch.from_numpy(fixed_img).unsqueeze(0).unsqueeze(0).to(device).float()

            # 🌟 采用 SimpleITK 读取并处理 Moving 图像，保证 [Z, Y, X] 空间对齐 🌟
            moving_img = sitk.GetArrayFromImage(sitk.ReadImage(moving_img_path))
            input_moving = torch.from_numpy(moving_img).unsqueeze(0).unsqueeze(0).to(device).float()
            
            # 5. 动态对 Fixed 和 Moving 图像在 GPU 上进行多尺度下采样
            fix_down_2 = F.interpolate(input_fixed, scale_factor=0.5, mode='trilinear', align_corners=True)
            fix_down_4 = F.interpolate(input_fixed, scale_factor=0.25, mode='trilinear', align_corners=True)
            fix_down_8 = F.interpolate(input_fixed, scale_factor=0.125, mode='trilinear', align_corners=True)

            mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
            mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
            mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)
            
            # 6. 动态加载 Fixed 样本的 SAM 多尺度特征
            fixed_base_clean = os.path.basename(fixed_img_path).replace('.nii.gz', '').replace('.nii', '')
            f_128 = load_sam_features(feature_dir, fixed_base_clean, 128, device)
            f_64  = load_sam_features(feature_dir, fixed_base_clean, 64, device)
            f_32  = load_sam_features(feature_dir, fixed_base_clean, 32, device)
            fixed_feats = (f_128, f_64, f_32)

            # 7. 动态加载 Moving 样本的 SAM 多尺度特征
            moving_base_clean = os.path.basename(moving_img_path).replace('.nii.gz', '').replace('.nii', '')
            m_128 = load_sam_features(feature_dir, moving_base_clean, 128, device)
            m_64  = load_sam_features(feature_dir, moving_base_clean, 64, device)
            m_32  = load_sam_features(feature_dir, moving_base_clean, 32, device)
            moving_feats = (m_128, m_64, m_32)

            # 执行配准前向计算
            with torch.cuda.amp.autocast():
                outputs = Registrationnet(
                    input_moving, input_fixed, 
                    moving_feats=moving_feats, fixed_feats=fixed_feats,
                    mov_down_2=mov_down_2, mov_down_4=mov_down_4, mov_down_8=mov_down_8
                )
            
            # 转回 float32 计算 Loss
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
            
            # NJ_loss 权重调整：基准权重对齐为 1e-5，并按层减半 (1e-5, 5e-6, 2.5e-6, 1.25e-6)
            loss = (1.0 * grad_loss1 + 1e-5 * NJ_loss1 + 1.0 * sim_loss1) + \
                   (0.5 * grad_loss2 + 5e-6 * NJ_loss2 + 0.5 * sim_loss2) + \
                   (0.25 * grad_loss3 + 2.5e-6 * NJ_loss3 + 0.25 * sim_loss3) + \
                   (0.125 * grad_loss4 + 1.25e-6 * NJ_loss4 + 0.125 * sim_loss4)
            
            simloss_log = 1.0 * sim_loss1 + 0.5 * sim_loss2 + 0.25 * sim_loss3 + 0.125 * sim_loss4
            gradloss_log = 1.0 * grad_loss1 + 0.5 * grad_loss2 + 0.25 * grad_loss3 + 0.125 * grad_loss4
            NJloss_log = 1e-5 * NJ_loss1 + 5e-6 * NJ_loss2 + 2.5e-6 * NJ_loss3 + 1.25e-6 * NJ_loss4

            print("step: %d pair: %d loss: %f sim: %f grad: %f NJ: %f"
                  % (step, i // 2, loss.item(), simloss_log.item(), gradloss_log.item(), NJloss_log.item()), flush=True)
            print("%d,%d,%f,%f,%f,%f"
                  % (step, i // 2, loss.item(), simloss_log.item(), gradloss_log.item(), NJloss_log.item()), file=f_log)
            
            # 执行优化更新
            opt.zero_grad() 
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            
        if (step % model_save_iter == 0):
            writer.add_scalar("loss", loss, step)
            writer.add_scalar("sim_loss", simloss_log, step)
            writer.add_scalar("grad_loss", gradloss_log, step)
            writer.add_scalar("NJ_loss", NJloss_log, step)
            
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
                        dest="n_iterations", default=801,
                        help="number of iterations")
    parser.add_argument("--checkpoint_iter", type=int,
                        dest="model_save_iter", default=10, 
                        help="frequency of model saves")
    
    # 路径参数
    parser.add_argument("--train_dir", type=str, dest="train_dir", 
                        default="/home/chaosuan/dcy/data/LPBA/",
                        help="data folder with training vols")
    parser.add_argument("--feature_dir", type=str, dest="feature_dir", 
                        default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/",
                        help="folder with pre-extracted features")
    # 存储路径名调整为 1e-5
    parser.add_argument("--model_dir", type=str, dest="model_dir", 
                        default="model_result/LPBA40_NICENET-1e-5s_qupinghua/",
                        help="folder to save model weights")
    parser.add_argument("--Log_dir", type=str, dest="log_dir", 
                        default="Log/LPBA40_NICENET-1e-5s_qupinghua/",
                        help="folder to save logs")

    args = parser.parse_args()
    train(**vars(args))