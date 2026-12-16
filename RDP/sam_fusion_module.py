# # -*- coding: utf-8 -*-
# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# class SEBlock3D(nn.Module):
#     def __init__(self, channels, reduction=16):
#         super().__init__()
#         hidden = max(channels // reduction, 4)
#         self.avg_pool = nn.AdaptiveAvgPool3d(1)
#         self.fc = nn.Sequential(
#             nn.Conv3d(channels, hidden, kernel_size=1, bias=False),
#             nn.ReLU(inplace=False),
#             nn.Conv3d(hidden, channels, kernel_size=1, bias=False),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         w = self.avg_pool(x)
#         w = self.fc(w)
#         return x * w


# class FeatureAdapter3D(nn.Module):
#     def __init__(self, in_channels_C, out_channels):
#         super().__init__()
#         concat_channels = 3 * in_channels_C 
#         self.fusion_conv = nn.Conv3d(
#             in_channels=concat_channels, 
#             out_channels=out_channels, 
#             kernel_size=1
#         )

#     def forward(self, x):
#         B, D, S, C, H, W = x.shape
#         x = x.permute(0, 2, 3, 1, 4, 5) 
#         x = x.reshape(B, S * C, D, H, W)
#         x = self.fusion_conv(x)
#         return x 


# class FusionBlock3D(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3):
#         super().__init__()
#         self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding='same')
#         self.acti = nn.LeakyReLU(0.2, inplace=False)
#         self.norm = nn.InstanceNorm3d(out_channels)

#     def forward(self, x):
#         x = self.conv(x)
#         x = self.acti(x)
#         x = self.norm(x)
#         return x


# class SAMFeatureFusionModule(nn.Module):
#     def __init__(self, enc_nf=[32, 64, 128], use_checkpoint=False):
#         super().__init__()
#         self.use_checkpoint = use_checkpoint
#         self.acti_fn = nn.LeakyReLU(0.2, inplace=False)
        
#         # 1. 3D 维度通道对齐器
#         self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
#         self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
#         self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
#         # 2. Level 1 融合组件（完全对齐 750.pth 权重真实结构）
#         self.se_sam_1 = SEBlock3D(channels=96*2, reduction=16)
#         self.proj_1 = nn.Conv3d(96*2, enc_nf[0], kernel_size=1)
#         self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
#         self.spatial_gate_1 = nn.Sequential(
#             nn.Conv3d(enc_nf[0], 1, kernel_size=3, padding=1, bias=False),
#             nn.Sigmoid()
#         )
#         self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

#         # 3. Level 2 融合组件
#         self.se_sam_2 = SEBlock3D(channels=192*2, reduction=16)
#         self.proj_2 = nn.Conv3d(192*2, enc_nf[1], kernel_size=1)
#         self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
#         self.spatial_gate_2 = nn.Sequential(
#             nn.Conv3d(enc_nf[1], 1, kernel_size=3, padding=1, bias=False),
#             nn.Sigmoid()
#         )
#         self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

#         # 4. Level 3 融合组件
#         self.se_sam_3 = SEBlock3D(channels=768*2, reduction=16)
#         self.proj_3 = nn.Conv3d(768*2, enc_nf[2], kernel_size=1)
#         self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
#         self.spatial_gate_3 = nn.Sequential(
#             nn.Conv3d(enc_nf[2], 1, kernel_size=3, padding=1, bias=False),
#             nn.Sigmoid()
#         )
#         self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

#     def fuse_forward(self, R_i, m_feat, f_feat, se_sam, proj_layer, norm_sam, spatial_gate_layer, fusion_layer):
#         target_size = R_i.shape[2:]
        
#         m_resized = F.interpolate(m_feat, size=target_size, mode='trilinear', align_corners=True)
#         f_resized = F.interpolate(f_feat, size=target_size, mode='trilinear', align_corners=True)
        
#         sam_concat = torch.cat([m_resized, f_resized], dim=1) 
#         sam_weighted = se_sam(sam_concat)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         spatial_mask = spatial_gate_layer(S_joint)
#         S_joint = S_joint * spatial_mask

#         # 还原训练时的纯净前向：直接无损拼接
#         x = torch.cat([R_i, S_joint], dim=1)
#         out = fusion_layer(x)
#         return out


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

# =====================================================================
# 1. 基础核心组件 (SEBlock3D / 自适应权重 / 3D 特征适配层)
# =====================================================================
class SEBlock3D(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=False),  # 🌟 改为 False，防止 Checkpoint 梯度报错
            nn.Conv3d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.avg_pool(x)
        w = self.fc(w)
        return x * w


class AdaptiveParameterLearning(nn.Module):
    def __init__(self, num_features, num_channels):
        super().__init__()
        self.num_features = num_features
        self.num_channels = num_channels
        self.fc = nn.Sequential(
            nn.Linear(num_channels * num_features * 2, num_channels * num_features),  
            nn.ReLU(inplace=False),  # 🌟 改为 False
            nn.Linear(num_channels * num_features, num_channels),
            nn.ReLU(inplace=False),  # 🌟 改为 False
            nn.Linear(num_channels, num_channels * num_features) 
        )

    def forward(self, features):
        batch_size = features[0].size(0)
        global_stats = []
        for f in features:
            avg_pool = F.adaptive_avg_pool3d(f, 1)
            max_pool = F.adaptive_max_pool3d(f, 1)
            pooled_features = torch.cat((avg_pool, max_pool), dim=1).view(batch_size, -1)
            global_stats.append(pooled_features)
        
        global_stats = torch.cat(global_stats, dim=1) 
        weights = self.fc(global_stats)               
        weights = weights.view(batch_size, self.num_features, self.num_channels, 1, 1, 1)
        weights = torch.softmax(weights, dim=1)
        return weights


class FeatureAdapter3D(nn.Module):
    def __init__(self, in_channels_C, out_channels):
        super().__init__()
        concat_channels = 3 * in_channels_C 
        self.fusion_conv = nn.Conv3d(
            in_channels=concat_channels, 
            out_channels=out_channels, 
            kernel_size=1
        )

    def forward(self, x):
        B, D, S, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1, 4, 5) 
        x = x.reshape(B, S * C, D, H, W)
        x = self.fusion_conv(x)
        return x 


class FusionBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding='same')
        self.acti = nn.LeakyReLU(0.2, inplace=False)  # 🌟 改为 False，防止 Checkpoint 梯度报错
        self.norm = nn.InstanceNorm3d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.acti(x)
        x = self.norm(x)
        return x


# =====================================================================
#  通用多尺度特征自适应融合外挂模块 (安全梯度版)
# =====================================================================
class SAMFeatureFusionModule(nn.Module):
    def __init__(self, enc_nf=[16, 32, 32], use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.acti_fn = nn.LeakyReLU(0.2, inplace=False)  # 🌟 改为 False
        
        # 1. 3D 维度通道对齐器
        self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
        self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
        self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
        # 2. Level 1 融合组件
        self.se_sam_1 = SEBlock3D(channels=96*2, reduction=16)
        self.proj_1 = nn.Conv3d(96*2, enc_nf[0], kernel_size=1)
        self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
        self.spatial_gate_1 = nn.Sequential(
            nn.Conv3d(enc_nf[0], 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.global_weight_1 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[0])
        self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

        # 3. Level 2 融合组件
        self.se_sam_2 = SEBlock3D(channels=192*2, reduction=16)
        self.proj_2 = nn.Conv3d(192*2, enc_nf[1], kernel_size=1)
        self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
        self.spatial_gate_2 = nn.Sequential(
            nn.Conv3d(enc_nf[1], 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.global_weight_2 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[1])
        self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

        # 4. Level 3 融合组件
        self.se_sam_3 = SEBlock3D(channels=768*2, reduction=16)
        self.proj_3 = nn.Conv3d(768*2, enc_nf[2], kernel_size=1)
        self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
        self.spatial_gate_3 = nn.Sequential(
            nn.Conv3d(enc_nf[2], 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.global_weight_3 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[2])
        self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

    def fuse_forward(self, R_i, m_feat, f_feat, se_sam, proj_layer, norm_sam, spatial_gate_layer, global_weight_layer, fusion_layer):
        target_size = R_i.shape[2:]
        
        # 1. 尺度对齐（Interpolate）
        m_resized = F.interpolate(m_feat, size=target_size, mode='trilinear', align_corners=True)
        f_resized = F.interpolate(f_feat, size=target_size, mode='trilinear', align_corners=True)
        
        # m_resized = F.instance_norm(m_resized)
        # f_resized = F.instance_norm(f_resized)
        
        # 2. 通道级融合与压缩
        sam_concat = torch.cat([m_resized, f_resized], dim=1) 
        sam_weighted = se_sam(sam_concat)
        S_joint = proj_layer(sam_weighted)
        S_joint = self.acti_fn(S_joint)
        S_joint = norm_sam(S_joint)
        
        # 3. 空间自适应门控
        spatial_mask = spatial_gate_layer(S_joint)
        S_joint = S_joint * spatial_mask

        # # 4. 自适应双通道加权
        # features = [R_i, S_joint]
        # global_weights = global_weight_layer(features)
        # w_R = global_weights[:, 0]
        # w_S = global_weights[:, 1]
        
        # R_i_weighted = R_i * w_R
        # S_joint_weighted = S_joint * w_S
        R_i_weighted = R_i
        S_joint_weighted = S_joint


        # 5. 拼接与 3D 卷积融合
        x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
        out = fusion_layer(x)
        return out

    def forward(self, Renc, moving_feats, fixed_feats):
        m_feat_128, m_feat_64, m_feat_32 = moving_feats
        f_feat_128, f_feat_64, f_feat_32 = fixed_feats
        
        m_128 = self.adapter_128(m_feat_128)
        m_64  = self.adapter_64(m_feat_64)
        m_32  = self.adapter_32(m_feat_32)   
        
        f_128 = self.adapter_128(f_feat_128) 
        f_64  = self.adapter_64(f_feat_64)   
        f_32  = self.adapter_32(f_feat_32)   
        
        fused_Renc = list(Renc)
        
        # --- Level 1 融合 ---
        if self.use_checkpoint and fused_Renc[1].requires_grad:
            fused_Renc[1] = checkpoint.checkpoint(
                self.fuse_forward, fused_Renc[1], m_128, f_128, 
                self.se_sam_1, self.proj_1, self.norm_sam_1, self.spatial_gate_1, self.global_weight_1, self.fusion_1,
                use_reentrant=False  # 🌟 显式增加非重入参数，防止 Checkpoint 锁死
            )
        else:
            fused_Renc[1] = self.fuse_forward(
                fused_Renc[1], m_128, f_128, 
                self.se_sam_1, self.proj_1, self.norm_sam_1, self.spatial_gate_1, self.global_weight_1, self.fusion_1
            )
        
        # --- Level 2 融合 ---
        if self.use_checkpoint and fused_Renc[2].requires_grad:
            fused_Renc[2] = checkpoint.checkpoint(
                self.fuse_forward, fused_Renc[2], m_64, f_64, 
                self.se_sam_2, self.proj_2, self.norm_sam_2, self.spatial_gate_2, self.global_weight_2, self.fusion_2,
                use_reentrant=False
            )
        else:
            fused_Renc[2] = self.fuse_forward(
                fused_Renc[2], m_64, f_64, 
                self.se_sam_2, self.proj_2, self.norm_sam_2, self.spatial_gate_2, self.global_weight_2, self.fusion_2
            )
        
        # --- Level 3 融合 ---
        if self.use_checkpoint and fused_Renc[3].requires_grad:
            fused_Renc[3] = checkpoint.checkpoint(
                self.fuse_forward, fused_Renc[3], m_32, f_32, 
                self.se_sam_3, self.proj_3, self.norm_sam_3, self.spatial_gate_3, self.global_weight_3, self.fusion_3,
                use_reentrant=False
            )
        else:
            fused_Renc[3] = self.fuse_forward(
                fused_Renc[3], m_32, f_32, 
                self.se_sam_3, self.proj_3, self.norm_sam_3, self.spatial_gate_3, self.global_weight_3, self.fusion_3
            )
        
        return fused_Renc