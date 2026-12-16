# -*- coding: utf-8 -*-
"""
动态LSDF (PyTorch 级联 - 固定 Atlas 模板 S01 配准训练版)
严格对齐 SimpleITK [Z, Y, X] 空间轴，确保图像与 SAM 特征 100% 物理空间对齐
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
# 🌟 彻底抛弃 nibabel，采用 SimpleITK 以对齐 [Z, Y, X] 空间轴 🌟
import SimpleITK as sitk
# 修改为 PyTorch 官方内置的接口：
from torch.utils.tensorboard import SummaryWriter

# project imports
import Model.NICENET_loss as losses
from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer
# def seed_everything(seed=42):
#     import random
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     # 锁定 cuDNN 的计算算法，确保多次训练结果完全一致
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False

# # 在脚本启动的第一时间锁定所有随机源
# seed_everything(seed=42)
# =====================================================================
# 大模型多尺度特征的读取和 CPU 高性能插值缩放
# =====================================================================
def load_sam_features(feature_dir, sub_name, level, device):
    """
    在数据加载阶段直接完成多尺度三维插值。
    输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式，直接解决通道匹配冲突。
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
        
        # 5. 增加 Batch 维度并送入 GPU (Half 精度以节省显存) -> [1, D_target, S, C_target, H_target, W_target]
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
    log_name = 'LPBA40_NICENET_sam_PyTorch_Atlas'
    print("log_name: ", log_name)
    f_log = open(os.path.join(log_dir, log_name + ".txt"), "a")

    # 劫持全局的 SpatialTransformer.forward，在 PyTorch 混合精度下进行绝对安全的 float32 空间变换
    original_stn_forward = SpatialTransformer.forward
    def patched_stn_forward(self, src, flow):
        with torch.cuda.amp.autocast(enabled=False):
            return original_stn_forward(self, src.float(), flow.float())
    SpatialTransformer.forward = patched_stn_forward

    # 1. 查找全部脑图像路径
    train_vol_names = glob.glob(os.path.join(train_dir, 'train', '*'))
    print("Number of raw images in folder: ", len(train_vol_names))

    # 2. 查找并锁定唯一的固定图像模板 S01 (在循环外载入，极大加快读取和计算速度)
    fixed_img_path = None
    for name in train_vol_names:
        if "S01.delineation.skullstripped" in os.path.basename(name):
            fixed_img_path = name
            break
            
    if fixed_img_path is None:
        fixed_img_path = os.path.join(train_dir, 'S01.delineation.skullstripped.nii.gz')
        if not os.path.exists(fixed_img_path):
            fixed_img_path = os.path.join(train_dir, 'S01.delineation.skullstripped.nii')
            
    # 🌟 3. 采用 SimpleITK 读取 Fixed 图像以对齐 [Z, Y, X] 轴 🌟
    print(f"Loading fixed atlas image (S01): {fixed_img_path}")
    fixed_img = sitk.GetArrayFromImage(sitk.ReadImage(fixed_img_path))
    # 转换为 PyTorch 标准 5D 脑布局: [B=1, C=1, 160, 192, 160]
    input_fixed = torch.from_numpy(fixed_img).unsqueeze(0).unsqueeze(0).to(device).float()

    # 对固定图像进行一次性多尺度下采样预计算 (避免在循环内重复缩放)
    print("Precomputing fixed atlas downsampled volumes...")
    fix_down_2 = F.interpolate(input_fixed, scale_factor=0.5, mode='trilinear', align_corners=True)
    fix_down_4 = F.interpolate(input_fixed, scale_factor=0.25, mode='trilinear', align_corners=True)
    fix_down_8 = F.interpolate(input_fixed, scale_factor=0.125, mode='trilinear', align_corners=True)

    # 4. 在循环外部一次性加载并缩放 S01 模板的 3D SAM 大模型特征
    print("Loading fixed atlas large-model features...")
    fixed_sub_name = "S01.delineation.skullstripped"
    f_128 = load_sam_features(feature_dir, fixed_sub_name, 128, device)
    f_64  = load_sam_features(feature_dir, fixed_sub_name, 64, device)
    f_32  = load_sam_features(feature_dir, fixed_sub_name, 32, device)
    fixed_feats = (f_128, f_64, f_32)

    # 5. 将 S01 从待训练移动列表中排除，防止自我配准退化
    vols_list = [name for name in train_vol_names if "S01.delineation.skullstripped" not in os.path.basename(name)]
    print("Number of active moving subject images: ", len(vols_list))

    # 6. 实例化 PyTorch 版级联网络
    Registrationnet = RegistrationNet(dim=3, vol_size=(160, 192, 160)).to(device)
    
    # 动态开启大模型融合内部的检查点（Gradient Checkpointing），极大释放显存
    if hasattr(Registrationnet, 'sam_fusion'):
        Registrationnet.sam_fusion.use_checkpoint = True
        print(">>> Dynamic Patch: Gradient Checkpointing enabled inside SAM Feature Fusion.")

    Registrationnet.train()
    opt = torch.optim.Adam(Registrationnet.parameters(), lr=lr)
    
    # 初始化 PyTorch 混合精度梯度缩放器 (GradScaler)
    scaler = torch.cuda.amp.GradScaler()

    for step in range(1, n_iterations + 1):
        random.shuffle(vols_list)
        
        # 7. 重构循环：每次遍历 1 个移动图像（步长为 1），实现固定模板配准
        for i in range(len(vols_list)):
            moving_img_path = vols_list[i]
            # 🌟 8. 采用 SimpleITK 读取 Moving 图像以对齐 [Z, Y, X] 轴 🌟
            moving_img = sitk.GetArrayFromImage(sitk.ReadImage(moving_img_path))

            # 变换形状为 PyTorch 标准 5D 脑布局: [B=1, C=1, D, H, W]
            input_moving = torch.from_numpy(moving_img).unsqueeze(0).unsqueeze(0).to(device).float()
            
            # 8. 仅对当前步骤的移动图像在 GPU 上进行极速下采样缩放
            mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
            mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
            mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)
            
            # 9. 仅加载当前 Moving 样本的大模型多尺度特征
            base_name_clean = os.path.basename(moving_img_path).replace('.nii.gz', '').replace('.nii', '')
            m_128 = load_sam_features(feature_dir, base_name_clean, 128, device)
            m_64  = load_sam_features(feature_dir, base_name_clean, 64, device)
            m_32  = load_sam_features(feature_dir, base_name_clean, 32, device)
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
            
            # 计算多尺度基本损失分项 (完全契合 NICE_Net_L4 输出)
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
            
            # 10. 严格、100% 对齐原版中的 RegWeights（不加入任何 1.5 平滑约束乘数）
            loss = (1.0 * grad_loss1 + 0.0000005 * NJ_loss1 + 1.0 * sim_loss1) + \
                   (0.5 * grad_loss2 + 0.00000025 * NJ_loss2 + 0.5 * sim_loss2) + \
                   (0.25 * grad_loss3 + 0.000000125 * NJ_loss3 + 0.25 * sim_loss3) + \
                   (0.125 * grad_loss4 + 0.0000000625 * NJ_loss4 + 0.125 * sim_loss4)
            
            simloss_log = 1.0 * sim_loss1 + 0.5 * sim_loss2 + 0.25 * sim_loss3 + 0.125 * sim_loss4
            gradloss_log = 1.0 * grad_loss1 + 0.5 * grad_loss2 + 0.25 * grad_loss3 + 0.125 * grad_loss4
            NJloss_log = 0.0000005 * NJ_loss1 + 0.00000025 * NJ_loss2 + 0.000000125 * NJ_loss3 + 0.0000000625 * NJ_loss4

            print("step: %d pair: %d loss: %f sim: %f grad: %f NJ: %f"
                  % (step, i, loss.item(), simloss_log.item(), gradloss_log.item(), NJloss_log.item()), flush=True)
            print("%d,%d,%f,%f,%f,%f"
                  % (step, i, loss.item(), simloss_log.item(), gradloss_log.item(), NJloss_log.item()), file=f_log)
            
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
    parser.add_argument("--model_dir", type=str, dest="model_dir", 
                        default="model_result/LPBA40_NICENET-5e-777_qupinghua/",
                        help="folder to save model weights")
    parser.add_argument("--Log_dir", type=str, dest="log_dir", 
                        default="Log/LPBA40_NICENET-5e-777_qupinghua/",
                        help="folder to save logs")

    args = parser.parse_args()
    train(**vars(args))