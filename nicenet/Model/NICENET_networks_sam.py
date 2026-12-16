# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from Model.sam_fusion_module import SAMFeatureFusionModule

# # 3D 卷积基本块
# class ConvBlock3D(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1):
#         super().__init__()
#         self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
#         self.relu = nn.LeakyReLU(0.2, inplace=True)
        
#     def forward(self, x):
#         return self.relu(self.conv(x))

# # 双流金字塔共享特征编码器
# class DualPathEncoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.enc1 = ConvBlock3D(1, 16, stride=1)
#         self.enc2 = ConvBlock3D(16, 32, stride=2)
#         self.enc3 = ConvBlock3D(32, 32, stride=2)
#         self.enc4 = ConvBlock3D(32, 64, stride=2)
#         self.enc5 = ConvBlock3D(64, 64, stride=2)
        
#     def forward(self, fixed, moving):
#         f1 = self.enc1(fixed)
#         f2 = self.enc2(f1)
#         f3 = self.enc3(f2)
#         f4 = self.enc4(f3)
#         f5 = self.enc5(f4)
        
#         m1 = self.enc1(moving)
#         m2 = self.enc2(m1)
#         m3 = self.enc3(m2)
#         m4 = self.enc4(m3)
#         m5 = self.enc5(m4)
        
#         return [f1, f2, f3, f4, f5], [m1, m2, m3, m4, m5]

# # PyTorch 版级联配准主网络 (RegistrationNet)
# class RegistrationNet(nn.Module):
#     def __init__(self, dim, vol_size, enc_nf=[16, 32, 32, 32], dec_nf=None):
#         super().__init__()
#         self.dim = dim
#         self.vol_size = vol_size
        
#         # 1. 实例化双流金字塔编码器
#         self.encoder = DualPathEncoder()
        
#         # 2. 🌟 实例化您发给我的 PyTorch 融合外挂模块 (enc_nf 分别精确匹配 Scale 1/2, 1/4, 1/8 拼接通道)
#         self.sam_fusion = SAMFeatureFusionModule(
#             enc_nf=[64, 64, 128], 
#             use_checkpoint=True
#         )
        
#         self.STN = SpatialTransformer()
#         self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        
#         # Scale 1/16 (底部分支)
#         self.dec5 = ConvBlock3D(128, 64)
        
#         # Scale 1/8 (Registration Step 1)
#         self.dec4 = ConvBlock3D(192, 64)
#         self.flow4_conv = nn.Sequential(
#             ConvBlock3D(64, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )
        
#         # Scale 1/4 (Registration Step 2)
#         self.dec3_mov = ConvBlock3D(4, 32)
#         self.dec3 = ConvBlock3D(160, 32)
#         self.flow3_conv = nn.Sequential(
#             ConvBlock3D(32, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )
        
#         # Scale 1/2 (Registration Step 3)
#         self.dec2_mov = ConvBlock3D(4, 32)
#         self.dec2 = ConvBlock3D(128, 32)
#         self.flow2_conv = nn.Sequential(
#             ConvBlock3D(32, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )
        
#         # Scale 1/1 (Registration Step 4)
#         self.dec1_mov = ConvBlock3D(4, 16)
#         self.dec1 = ConvBlock3D(80, 16)
#         self.flow1_conv = nn.Sequential(
#             ConvBlock3D(16, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )

#     def trf_resize(self, trf, vel_resize):
#         if vel_resize > 1:
#             trf = F.interpolate(trf, scale_factor=1/vel_resize, mode='trilinear', align_corners=True)
#             return (1 / vel_resize) * trf
#         else:
#             trf = (1 / vel_resize) * trf
#             return F.interpolate(trf, scale_factor=1/vel_resize, mode='trilinear', align_corners=True)

#     def forward(self, moving, fixed, moving_feats=None, fixed_feats=None, mov_down_2=None, mov_down_4=None, mov_down_8=None):
#         # 1. 运行共享编码器提取特征
#         f_list, m_list = self.encoder(fixed, moving)
#         f1, f2, f3, f4, f5 = f_list
#         m1, m2, m3, m4, m5 = m_list
        
#         Renc = [
#             None,
#             torch.cat([f2, m2], dim=1), # Scale 1/2
#             torch.cat([f3, m3], dim=1), # Scale 1/4
#             torch.cat([f4, m4], dim=1)  # Scale 1/8
#         ]
        
#         # 2. 🌟 调用您原封不动、纯净版的大模型融合模块 🌟
#         if moving_feats is not None and fixed_feats is not None:
#             Renc_fused = self.sam_fusion(Renc, moving_feats, fixed_feats)
#         else:
#             Renc_fused = Renc
            
#         # 3. 级联解码与配准计算
#         # Scale 1/16 (底部)
#         x = torch.cat([f5, m5], dim=1)
#         x_5 = self.dec5(x)
        
#         # --- Registration Step 1 (Scale 1/8) ---
#         x_up = self.upsample(x_5)
#         # 输入通道: Renc_fused[3] (128) + x_up (64) = 192
#         x = torch.cat([Renc_fused[3], x_up], dim=1)
#         x_4 = self.dec4(x)
#         flow_4 = self.flow4_conv(x_4)
        
#         # 梯度切断，极大释放显存并保持多阶段训练稳定性
#         flow_4_detached = flow_4.detach()
        
#         # --- Registration Step 2 (Scale 1/4) ---
#         flow_4_up = self.trf_resize(flow_4, 1/2)
#         warped_mov_4 = self.STN(mov_down_4, flow_4_up)
#         x_mov = self.dec3_mov(torch.cat([warped_mov_4, flow_4_up], dim=1))
        
#         x_up = self.upsample(x_4)
#         # 输入通道: Renc_fused[2] (64) + x_up (64) + x_mov (32) = 160
#         x = torch.cat([Renc_fused[2], x_up, x_mov], dim=1)
#         x_3 = self.dec3(x)
#         flow_3_res = self.flow3_conv(x_3)
#         flow_3 = flow_3_res + flow_4_up
        
#         # --- Registration Step 3 (Scale 1/2) ---
#         flow_3_up = self.trf_resize(flow_3, 1/2)
#         warped_mov_2 = self.STN(mov_down_2, flow_3_up)
#         x_mov = self.dec2_mov(torch.cat([warped_mov_2, flow_3_up], dim=1))
        
#         x_up = self.upsample(x_3)
#         # 输入通道: Renc_fused[1] (64) + x_up (32) + x_mov (32) = 128
#         x = torch.cat([Renc_fused[1], x_up, x_mov], dim=1)
#         x_2 = self.dec2(x)
#         flow_2_res = self.flow2_conv(x_2)
#         flow_2 = flow_2_res + flow_3_up
        
#         # --- Registration Step 4 (Scale 1/1) ---
#         flow_2_up = self.trf_resize(flow_2, 1/2)
#         warped_mov_1 = self.STN(moving, flow_2_up)
#         x_mov = self.dec1_mov(torch.cat([warped_mov_1, flow_2_up], dim=1))
        
#         x_up = self.upsample(x_2)
#         raw_joint_1 = torch.cat([f1, m1], dim=1)
#         # 输入通道: raw_joint_1 (32) + x_up (32) + x_mov (16) = 80
#         x = torch.cat([raw_joint_1, x_up, x_mov], dim=1)
#         x_1 = self.dec1(x)
#         flow_1_res = self.flow1_conv(x_1)
#         flow_1 = flow_1_res + flow_2_up
        
#         # 4. 预测各尺度对准脑图像
#         warped_moving_1 = self.STN(moving, flow_1)
#         warped_moving_2 = self.STN(mov_down_2, flow_2)
#         warped_moving_3 = self.STN(mov_down_4, flow_3)
#         warped_moving_4 = self.STN(mov_down_8, flow_4)
        
#         return (flow_1, warped_moving_1, 
#                 flow_2, warped_moving_2, 
#                 flow_3, warped_moving_3, 
#                 flow_4, warped_moving_4)

# # =====================================================================
# # 终极优化版：动态自适应空间变换网络 (STN) —— 彻底消除多尺度维度冲突
# # =====================================================================
# class SpatialTransformer(nn.Module):
#     def __init__(self, mode='bilinear'):
#         super(SpatialTransformer, self).__init__()
#         self.mode = mode

#     def forward(self, src, flow):
#         # 🌟 动态自适应核心：获取当前尺度输入形变场的空间大小（如 [40, 48, 40] 或 [80, 96, 80]）
#         shape = flow.shape[2:]
#         device = flow.device
        
#         # 动态在当前显卡上构建匹配分辨率的归一化网格
#         vectors = [torch.arange(0, s, device=device) for s in shape]
#         # 采用 indexing='ij' 避免新版本 PyTorch 的 Meshgrid 报警
#         grids = torch.meshgrid(vectors, indexing='ij')
#         grid = torch.stack(grids)
#         grid = torch.unsqueeze(grid, 0)
#         grid = grid.type(torch.FloatTensor).to(device)

#         # 完美对齐：由于网格大小自适应匹配，两张张量可以无错相加
#         new_locs = grid + flow

#         # 归一化采样坐标至 [-1, 1] 供 F.grid_sample 使用
#         for i in range(len(shape)):
#             new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
            
#         if len(shape) == 2:
#             new_locs = new_locs.permute(0, 2, 3, 1)
#             new_locs = new_locs[..., [1, 0]]
#         elif len(shape) == 3:
#             new_locs = new_locs.permute(0, 2, 3, 4, 1)
#             new_locs = new_locs[..., [2, 1, 0]]
            
#         return F.grid_sample(src, new_locs, mode=self.mode)















# -*- coding: utf-8 -*-
"""
Model/NICENET_networks_sam.py (通道完美对齐版)
严格对齐 Keras 经典通道配置，彻底解决自适应加权层中的矩阵乘法形状冲突。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# 从外部模块导入，保持纯净解耦
from Model.sam_fusion_module import SAMFeatureFusionModule

# 3D 卷积基本块
class ConvBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # 使用 bias=True 以完全对齐 Keras 默认卷积表现
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        
    def forward(self, x):
        return self.relu(self.conv(x))

class DualPathEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock3D(1, 16, stride=1)
        self.enc2 = ConvBlock3D(16, 32, stride=2)
        self.enc3 = ConvBlock3D(32, 32, stride=2)
        self.enc4 = ConvBlock3D(32, 64, stride=2)
        self.enc5 = ConvBlock3D(64, 64, stride=2)
        
    def forward(self, fixed, moving):
        f1 = self.enc1(fixed)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.enc4(f3)
        f5 = self.enc5(f4)
        
        m1 = self.enc1(moving)
        m2 = self.enc2(m1)
        m3 = self.enc3(m2)
        m4 = self.enc4(m3)
        m5 = self.enc5(m4)
        
        return [f1, f2, f3, f4, f5], [m1, m2, m3, m4, m5]

class RegistrationNet(nn.Module):
    def __init__(self, dim, vol_size, enc_nf=[16, 32, 32, 32], dec_nf=None):
        super().__init__()
        self.dim = dim
        self.vol_size = vol_size
        
        self.encoder = DualPathEncoder()
        
        # 🌟 核心修正：将 enc_nf 调整为 [32, 32, 128] 以严格对齐实际级联级输入 R_i 的通道数！
        self.sam_fusion = SAMFeatureFusionModule(
            enc_nf=[32, 32, 128], 
            use_checkpoint=True
        )
        
        self.STN = SpatialTransformer()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        
        # Scale 1/16 底部级联
        self.dec5 = ConvBlock3D(128, 64)
        
        # Scale 1/8 (Stage 1) - 输入通道: 128 (fused_Renc_3) + 64 (x_up) = 192
        self.dec4 = ConvBlock3D(192, 64)
        self.flow4_conv = nn.Sequential(
            ConvBlock3D(64, 16),
            nn.Conv3d(16, 3, kernel_size=3, padding=1)
        )
        
        # Scale 1/4 (Stage 2) - 输入通道: 32 (fused_Renc_2) + 64 (x_up) + 32 (x_mov) = 128
        self.dec3_mov = ConvBlock3D(4, 32)
        self.dec3 = ConvBlock3D(128, 32) 
        self.flow3_conv = nn.Sequential(
            ConvBlock3D(32, 16),
            nn.Conv3d(16, 3, kernel_size=3, padding=1)
        )
        
        # Scale 1/2 (Stage 3) - 输入通道: 32 (fused_Renc_1) + 32 (x_up) + 32 (x_mov) = 96
        self.dec2_mov = ConvBlock3D(4, 32)
        self.dec2 = ConvBlock3D(96, 32)
        self.flow2_conv = nn.Sequential(
            ConvBlock3D(32, 16),
            nn.Conv3d(16, 3, kernel_size=3, padding=1)
        )
        
        # Scale 1/1 (Stage 4) - 输入通道: 16 (f1) + 32 (x_up) + 16 (x_mov) = 64 (剔除了未变形的 m1 泄露)
        self.dec1_mov = ConvBlock3D(4, 16)
        self.dec1 = ConvBlock3D(64, 16)
        self.flow1_conv = nn.Sequential(
            ConvBlock3D(16, 16),
            nn.Conv3d(16, 3, kernel_size=3, padding=1)
        )

    def trf_resize(self, trf, vel_resize):
        if vel_resize > 1:
            trf = F.interpolate(trf, scale_factor=1/vel_resize, mode='trilinear', align_corners=True)
            return (1 / vel_resize) * trf
        else:
            trf = (1 / vel_resize) * trf
            return F.interpolate(trf, scale_factor=1/vel_resize, mode='trilinear', align_corners=True)

    def forward(self, moving, fixed, moving_feats=None, fixed_feats=None, mov_down_2=None, mov_down_4=None, mov_down_8=None):
        f_list, m_list = self.encoder(fixed, moving)
        f1, f2, f3, f4, f5 = f_list
        m1, m2, m3, m4, m5 = m_list
        
        # =====================================================================
        # --- Stage 1 (Scale 1/16 & 1/8) --- (此阶段无变形)
        # =====================================================================
        Renc_3 = torch.cat([f4, m4], dim=1) # [1, 128, D_8, H_8, W_8]
        
        if moving_feats is not None and fixed_feats is not None:
            m_feat_128, m_feat_64, m_feat_32 = moving_feats
            f_feat_128, f_feat_64, f_feat_32 = fixed_feats
            
            # 先通过适配器将大模型 6D 特征降维并压缩为 5D 物理特征
            m_32 = self.sam_fusion.adapter_32(m_feat_32) # [B, 768, D_8, H_8, W_8]
            f_32 = self.sam_fusion.adapter_32(f_feat_32) # [B, 768, D_8, H_8, W_8]
            
            fused_Renc_3 = self.sam_fusion.fuse_forward(
                Renc_3, m_32, f_32,
                self.sam_fusion.se_sam_3, self.sam_fusion.proj_3, 
                self.sam_fusion.norm_sam_3, self.sam_fusion.spatial_gate_3, 
                self.sam_fusion.global_weight_3, self.sam_fusion.fusion_3
            )
        else:
            fused_Renc_3 = Renc_3
            
        x_bottom = torch.cat([f5, m5], dim=1)
        x_5 = self.dec5(x_bottom)
        
        x_up = self.upsample(x_5)
        x = torch.cat([fused_Renc_3, x_up], dim=1) # 顺序: [Fixed_Mov_fused, Upsampled]
        x_4 = self.dec4(x)
        flow_4 = self.flow4_conv(x_4)
        
        # =====================================================================
        # --- Stage 2 (Scale 1/4) ---
        # =====================================================================
        flow_4_up = self.trf_resize(flow_4, 1/2)
        warped_mov_4 = self.STN(mov_down_4, flow_4_up)
        x_mov = self.dec3_mov(torch.cat([warped_mov_4, flow_4_up], dim=1))
        
        if moving_feats is not None and fixed_feats is not None:
            # 2.1 将 6D 原始大模型特征降维至 5D
            m_64 = self.sam_fusion.adapter_64(m_feat_64) # [B, 192, D_4, H_4, W_4]
            f_64 = self.sam_fusion.adapter_64(f_feat_64) # [B, 192, D_4, H_4, W_4]
            
            # 2.2 直接在 3D 物理空间中对大模型 5D 特征进行空间配准对齐变形
            warped_m_64 = self.STN(m_64, flow_4_up)
            
            fused_Renc_2 = self.sam_fusion.fuse_forward(
                f3, warped_m_64, f_64,
                self.sam_fusion.se_sam_2, self.sam_fusion.proj_2, 
                self.sam_fusion.norm_sam_2, self.sam_fusion.spatial_gate_2, 
                self.sam_fusion.global_weight_2, self.sam_fusion.fusion_2
            )
        else:
            fused_Renc_2 = f3
            
        x_up = self.upsample(x_4)
        x = torch.cat([fused_Renc_2, x_up, x_mov], dim=1) # 顺序: [Fixed_fused, Upsampled, Warped_Moving]
        x_3 = self.dec3(x)
        flow_3_res = self.flow3_conv(x_3)
        flow_3 = flow_3_res + flow_4_up
        
        # =====================================================================
        # --- Stage 3 (Scale 1/2) ---
        # =====================================================================
        flow_3_up = self.trf_resize(flow_3, 1/2)
        warped_mov_2 = self.STN(mov_down_2, flow_3_up)
        x_mov = self.dec2_mov(torch.cat([warped_mov_2, flow_3_up], dim=1))
        
        if moving_feats is not None and fixed_feats is not None:
            # 3.1 降维至 5D
            m_128 = self.sam_fusion.adapter_128(m_feat_128) # [B, 96, D_2, H_2, W_2]
            f_128 = self.sam_fusion.adapter_128(f_feat_128) # [B, 96, D_2, H_2, W_2]
            
            # 3.2 对大模型 5D 特征直接在 3D 物理空间上执行空间变换对齐
            warped_m_128 = self.STN(m_128, flow_3_up)
            
            fused_Renc_1 = self.sam_fusion.fuse_forward(
                f2, warped_m_128, f_128,
                self.sam_fusion.se_sam_1, self.sam_fusion.proj_1, 
                self.sam_fusion.norm_sam_1, self.sam_fusion.spatial_gate_1, 
                self.sam_fusion.global_weight_1, self.sam_fusion.fusion_1
            )
        else:
            fused_Renc_1 = f2
            
        x_up = self.upsample(x_3)
        x = torch.cat([fused_Renc_1, x_up, x_mov], dim=1) # 顺序: [Fixed_fused, Upsampled, Warped_Moving]
        x_2 = self.dec2(x)
        flow_2_res = self.flow2_conv(x_2)
        flow_2 = flow_2_res + flow_3_up
        
        # =====================================================================
        # --- Stage 4 (Scale 1/1) ---
        # =====================================================================
        flow_2_up = self.trf_resize(flow_2, 1/2)
        warped_mov_1 = self.STN(moving, flow_2_up)
        x_mov = self.dec1_mov(torch.cat([warped_mov_1, flow_2_up], dim=1))
        
        x_up = self.upsample(x_2)
        # 严格对齐 Keras 基线，此处绝不包含未变形的 m1 特征
        x = torch.cat([f1, x_up, x_mov], dim=1) # 顺序: [Fixed, Upsampled, Warped_Moving]
        x_1 = self.dec1(x)
        flow_1_res = self.flow1_conv(x_1)
        flow_1 = flow_1_res + flow_2_up
        
        # 预测各级变形后的图像
        warped_moving_1 = self.STN(moving, flow_1)
        warped_moving_2 = self.STN(mov_down_2, flow_2)
        warped_moving_3 = self.STN(mov_down_4, flow_3)
        warped_moving_4 = self.STN(mov_down_8, flow_4)
        
        return (flow_1, warped_moving_1, 
                flow_2, warped_moving_2, 
                flow_3, warped_moving_3, 
                flow_4, warped_moving_4)


class SpatialTransformer(nn.Module):
    def __init__(self, mode='bilinear'):
        super(SpatialTransformer, self).__init__()
        self.mode = mode

    def forward(self, src, flow):
        # 动态自适应获取网格空间尺寸
        shape = flow.shape[2:]
        device = flow.device
        
        vectors = [torch.arange(0, s, device=device, dtype=torch.float32) for s in shape]
        grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids).unsqueeze(0)

        new_locs = grid + flow

        # 将坐标范围映射归一化至 [-1, 1] 供 F.grid_sample 采样
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
            
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]
            
        # 显式使用 align_corners=True 保证物理坐标系对齐精度
        return F.grid_sample(src, new_locs, mode=self.mode, align_corners=True)


# # -*- coding: utf-8 -*-
# """
# Model/NICENET_networks_sam.py
# 纯净版 NiceNet 基线网络 (完全剥离 SAM 大模型，纯 3D 卷积双流配准)
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# # 3D 卷积基本块
# class ConvBlock3D(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1):
#         super().__init__()
#         self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
#         self.relu = nn.LeakyReLU(0.2, inplace=True)
        
#     def forward(self, x):
#         return self.relu(self.conv(x))

# class DualPathEncoder(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.enc1 = ConvBlock3D(1, 16, stride=1)
#         self.enc2 = ConvBlock3D(16, 32, stride=2)
#         self.enc3 = ConvBlock3D(32, 32, stride=2)
#         self.enc4 = ConvBlock3D(32, 64, stride=2)
#         self.enc5 = ConvBlock3D(64, 64, stride=2)
        
#     def forward(self, fixed, moving):
#         f1 = self.enc1(fixed)
#         f2 = self.enc2(f1)
#         f3 = self.enc3(f2)
#         f4 = self.enc4(f3)
#         f5 = self.enc5(f4)
        
#         m1 = self.enc1(moving)
#         m2 = self.enc2(m1)
#         m3 = self.enc3(m2)
#         m4 = self.enc4(m3)
#         m5 = self.enc5(m4)
        
#         return [f1, f2, f3, f4, f5], [m1, m2, m3, m4, m5]

# class RegistrationNet(nn.Module):
#     def __init__(self, dim=3, vol_size=(160, 192, 160), enc_nf=None, dec_nf=None):
#         super().__init__()
#         self.dim = dim
#         self.vol_size = vol_size
        
#         # 1. 双流金字塔编码器
#         self.encoder = DualPathEncoder()
        
#         self.STN = SpatialTransformer()
#         self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        
#         # Scale 1/16 底部级联
#         self.dec5 = ConvBlock3D(128, 64)
        
#         # Scale 1/8 (Stage 1) - 输入通道: 128 (f4+m4) + 64 (x_up) = 192
#         self.dec4 = ConvBlock3D(192, 64)
#         self.flow4_conv = nn.Sequential(
#             ConvBlock3D(64, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )
        
#         # Scale 1/4 (Stage 2) - 输入通道: 64 (f3+m3) + 64 (x_up) + 32 (x_mov) = 160
#         self.dec3_mov = ConvBlock3D(4, 32)
#         self.dec3 = ConvBlock3D(160, 32) 
#         self.flow3_conv = nn.Sequential(
#             ConvBlock3D(32, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )
        
#         # Scale 1/2 (Stage 3) - 输入通道: 64 (f2+m2) + 32 (x_up) + 32 (x_mov) = 128
#         self.dec2_mov = ConvBlock3D(4, 32)
#         self.dec2 = ConvBlock3D(128, 32)
#         self.flow2_conv = nn.Sequential(
#             ConvBlock3D(32, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )
        
#         # Scale 1/1 (Stage 4) - 输入通道: 32 (f1+m1) + 32 (x_up) + 16 (x_mov) = 80
#         self.dec1_mov = ConvBlock3D(4, 16)
#         self.dec1 = ConvBlock3D(80, 16)
#         self.flow1_conv = nn.Sequential(
#             ConvBlock3D(16, 16),
#             nn.Conv3d(16, 3, kernel_size=3, padding=1)
#         )

#     def trf_resize(self, trf, vel_resize):
#         if vel_resize > 1:
#             trf = F.interpolate(trf, scale_factor=1/vel_resize, mode='trilinear', align_corners=True)
#             return (1 / vel_resize) * trf
#         else:
#             trf = (1 / vel_resize) * trf
#             return F.interpolate(trf, scale_factor=1/vel_resize, mode='trilinear', align_corners=True)

#     # 保持参数接口兼容，即使传了 feats 也不做任何处理
#     def forward(self, moving, fixed, moving_feats=None, fixed_feats=None, mov_down_2=None, mov_down_4=None, mov_down_8=None):
#         # 1. 提取多尺度原生特征
#         f_list, m_list = self.encoder(fixed, moving)
#         f1, f2, f3, f4, f5 = f_list
#         m1, m2, m3, m4, m5 = m_list
        
#         # 纯基线跳跃连接：直接使用原生 [f, m] 双流拼接
#         Renc_3 = torch.cat([f4, m4], dim=1) # 64 + 64 = 128
#         Renc_2 = torch.cat([f3, m3], dim=1) # 32 + 32 = 64
#         Renc_1 = torch.cat([f2, m2], dim=1) # 32 + 32 = 64
#         raw_joint_1 = torch.cat([f1, m1], dim=1) # 16 + 16 = 32
        
#         # 2. 纯基线级联解码
#         x_bottom = torch.cat([f5, m5], dim=1) # 128
#         x_5 = self.dec5(x_bottom)
        
#         # --- Stage 1 (Scale 1/8) ---
#         x_up = self.upsample(x_5)
#         x = torch.cat([Renc_3, x_up], dim=1) # 128 + 64 = 192
#         x_4 = self.dec4(x)
#         flow_4 = self.flow4_conv(x_4)
        
#         # --- Stage 2 (Scale 1/4) ---
#         flow_4_up = self.trf_resize(flow_4, 1/2)
#         warped_mov_4 = self.STN(mov_down_4, flow_4_up)
#         x_mov = self.dec3_mov(torch.cat([warped_mov_4, flow_4_up], dim=1))
        
#         x_up = self.upsample(x_4)
#         x = torch.cat([Renc_2, x_up, x_mov], dim=1) # 64 + 64 + 32 = 160
#         x_3 = self.dec3(x)
#         flow_3_res = self.flow3_conv(x_3)
#         flow_3 = flow_3_res + flow_4_up
        
#         # --- Stage 3 (Scale 1/2) ---
#         flow_3_up = self.trf_resize(flow_3, 1/2)
#         warped_mov_2 = self.STN(mov_down_2, flow_3_up)
#         x_mov = self.dec2_mov(torch.cat([warped_mov_2, flow_3_up], dim=1))
        
#         x_up = self.upsample(x_3)
#         x = torch.cat([Renc_1, x_up, x_mov], dim=1) # 64 + 32 + 32 = 128
#         x_2 = self.dec2(x)
#         flow_2_res = self.flow2_conv(x_2)
#         flow_2 = flow_2_res + flow_3_up
        
#         # --- Stage 4 (Scale 1/1) ---
#         flow_2_up = self.trf_resize(flow_2, 1/2)
#         warped_mov_1 = self.STN(moving, flow_2_up)
#         x_mov = self.dec1_mov(torch.cat([warped_mov_1, flow_2_up], dim=1))
        
#         x_up = self.upsample(x_2)
#         x = torch.cat([raw_joint_1, x_up, x_mov], dim=1) # 32 + 32 + 16 = 80
#         x_1 = self.dec1(x)
#         flow_1_res = self.flow1_conv(x_1)
#         flow_1 = flow_1_res + flow_2_up
        
#         # 预测各级变形图像
#         warped_moving_1 = self.STN(moving, flow_1)
#         warped_moving_2 = self.STN(mov_down_2, flow_2)
#         warped_moving_3 = self.STN(mov_down_4, flow_3)
#         warped_moving_4 = self.STN(mov_down_8, flow_4)
        
#         return (flow_1, warped_moving_1, 
#                 flow_2, warped_moving_2, 
#                 flow_3, warped_moving_3, 
#                 flow_4, warped_moving_4)

# class SpatialTransformer(nn.Module):
#     def __init__(self, mode='bilinear'):
#         super(SpatialTransformer, self).__init__()
#         self.mode = mode

#     def forward(self, src, flow):
#         shape = flow.shape[2:]
#         device = flow.device
        
#         vectors = [torch.arange(0, s, device=device, dtype=torch.float32) for s in shape]
#         grids = torch.meshgrid(vectors, indexing='ij')
#         grid = torch.stack(grids).unsqueeze(0)

#         new_locs = grid + flow

#         for i in range(len(shape)):
#             new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)
            
#         if len(shape) == 2:
#             new_locs = new_locs.permute(0, 2, 3, 1)
#             new_locs = new_locs[..., [1, 0]]
#         elif len(shape) == 3:
#             new_locs = new_locs.permute(0, 2, 3, 4, 1)
#             new_locs = new_locs[..., [2, 1, 0]]
            
#         return F.grid_sample(src, new_locs, mode=self.mode, align_corners=True)