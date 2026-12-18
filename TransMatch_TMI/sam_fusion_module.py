# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.checkpoint as checkpoint

# # =====================================================================
# # 1. 基础核心组件 (SEBlock3D / 自适应权重 / 3D 特征适配层)
# # =====================================================================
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


# class AdaptiveParameterLearning(nn.Module):
#     def __init__(self, num_features, num_channels):
#         super().__init__()
#         self.num_features = num_features
#         self.num_channels = num_channels
#         self.fc = nn.Sequential(
#             nn.Linear(num_channels * num_features * 2, num_channels * num_features),  
#             nn.ReLU(),
#             nn.Linear(num_channels * num_features, num_channels),
#             nn.ReLU(),
#             nn.Linear(num_channels, num_channels * num_features) 
#         )

#     def forward(self, features):
#         batch_size = features[0].size(0)
#         global_stats = []
#         for f in features:
#             avg_pool = F.adaptive_avg_pool3d(f, 1)
#             max_pool = F.adaptive_max_pool3d(f, 1)
#             pooled_features = torch.cat((avg_pool, max_pool), dim=1).view(batch_size, -1)
#             global_stats.append(pooled_features)
        
#         global_stats = torch.cat(global_stats, dim=1) 
#         weights = self.fc(global_stats)               
#         weights = weights.view(batch_size, self.num_features, self.num_channels, 1, 1, 1)
#         weights = torch.softmax(weights, dim=1)
#         return weights


# class FeatureAdapter3D(nn.Module):
#     def __init__(self, in_channels_C, out_channels):
#         super().__init__()
#         concat_channels = 3 * in_channels_C 
#         self.fusion_conv = nn.Conv3d(
#             in_channels=concat_channels, 
#             out_channels=out_channels, 
#             kernel_size=1
#         )
#         self.spatial_smooth = nn.Sequential(
#             nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, bias=False),
#             nn.InstanceNorm3d(out_channels),
#             nn.LeakyReLU(0.2, inplace=False)
#         )

#     def forward(self, x):
#         B, D, S, C, H, W = x.shape
#         x = x.permute(0, 2, 3, 1, 4, 5) 
#         x = x.reshape(B, S * C, D, H, W)
#         x = self.fusion_conv(x)
#         x = self.spatial_smooth(x)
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


# # =====================================================================
# # 🌟 重构后：极简、高能、单分支大模型特征自适应融合外挂模块
# # =====================================================================
# class SAMFeatureFusionModule(nn.Module):
#     def __init__(self, enc_nf=[16, 32, 32], use_checkpoint=False):
#         super().__init__()
#         self.use_checkpoint = use_checkpoint
#         self.acti_fn = nn.LeakyReLU(0.2, inplace=False)
        
#         # 1. 3D 特征维度映射适配
#         self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
#         self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
#         self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
#         # 2. LEVEL 1 (128 尺度融合) - 🌟 通道数由 96*2 完美缩减为 96
#         self.se_sam_1 = SEBlock3D(channels=96, reduction=16)
#         self.proj_1 = nn.Conv3d(96, enc_nf[0], kernel_size=1)
#         self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
#         self.global_weight_1 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[0])
#         self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

#         # 3. LEVEL 2 (64 尺度融合) - 🌟 通道数由 192*2 完美缩减为 192
#         self.se_sam_2 = SEBlock3D(channels=192, reduction=16)
#         self.proj_2 = nn.Conv3d(192, enc_nf[1], kernel_size=1)
#         self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
#         self.global_weight_2 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[1])
#         self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

#         # 4. LEVEL 3 (32 尺度融合) - 🌟 通道数由 768*2 完美缩减为 768
#         self.se_sam_3 = SEBlock3D(channels=768, reduction=16)
#         self.proj_3 = nn.Conv3d(768, enc_nf[2], kernel_size=1)
#         self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
#         self.global_weight_3 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[2])
#         self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

#     def fuse_forward(self, R_i, feat, se_sam, proj_layer, norm_sam, global_weight_layer, fusion_layer):
#         # 动态获取主干特征图的当前空间分辨率
#         target_size = R_i.shape[2:]
        
#         # 100% 任意尺度重采样对齐
#         resized = F.interpolate(feat, size=target_size, mode='trilinear', align_corners=True)
        
#         # 🌟 极简单通道自注意力加权、投影和归一化（干掉了拼接）
#         sam_weighted = se_sam(resized)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         # 动态参数化权重通道加权融合
#         features = [R_i, S_joint]
#         global_weights = global_weight_layer(features)
#         w_R = global_weights[:, 0]
#         w_S = global_weights[:, 1]
        
#         R_i_weighted = R_i * w_R
#         S_joint_weighted = S_joint * w_S

#         # 解码拼接与融合
#         x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
#         out = fusion_layer(x)
#         return out

#     # 🌟 极简接口：只接收主干特征列表 Renc 和对应单侧的大特征 feats 元组
#     def forward(self, Renc, feats):
#         feat_128, feat_64, feat_32 = feats
        
#         # 对大特征执行通道和空间平滑适配
#         adapted_128 = self.adapter_128(feat_128)
#         adapted_64  = self.adapter_64(feat_64)
#         adapted_32  = self.adapter_32(feat_32)   
        
#         fused_Renc = list(Renc)
        
#         # --- Level 1 融合 ---
#         if self.use_checkpoint and fused_Renc[1].requires_grad:
#             fused_Renc[1] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[1], adapted_128, 
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.global_weight_1, self.fusion_1
#             )
#         else:
#             fused_Renc[1] = self.fuse_forward(
#                 fused_Renc[1], adapted_128, 
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.global_weight_1, self.fusion_1
#             )
        
#         # --- Level 2 融合 ---
#         if self.use_checkpoint and fused_Renc[2].requires_grad:
#             fused_Renc[2] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[2], adapted_64, 
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.global_weight_2, self.fusion_2
#             )
#         else:
#             fused_Renc[2] = self.fuse_forward(
#                 fused_Renc[2], adapted_64, 
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.global_weight_2, self.fusion_2
#             )
        
#         # --- Level 3 融合 ---
#         if self.use_checkpoint and fused_Renc[3].requires_grad:
#             fused_Renc[3] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[3], adapted_32, 
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.global_weight_3, self.fusion_3
#             )
#         else:
#             fused_Renc[3] = self.fuse_forward(
#                 fused_Renc[3], adapted_32, 
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.global_weight_3, self.fusion_3
#             )
        
#         return fused_Renc


# #比较好的版本
# # sam_fusion_module.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.checkpoint as checkpoint

# # =====================================================================
# # 1. 基础核心组件 (SEBlock3D / 自适应权重 / 3D 特征适配层)
# # =====================================================================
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


# class AdaptiveParameterLearning(nn.Module):
#     def __init__(self, num_features, num_channels):
#         super().__init__()
#         self.num_features = num_features
#         self.num_channels = num_channels
#         self.fc = nn.Sequential(
#             nn.Linear(num_channels * num_features * 2, num_channels * num_features),  
#             nn.ReLU(),
#             nn.Linear(num_channels * num_features, num_channels),
#             nn.ReLU(),
#             nn.Linear(num_channels, num_channels * num_features) 
#         )

#     def forward(self, features):
#         batch_size = features[0].size(0)
#         global_stats = []
#         for f in features:
#             avg_pool = F.adaptive_avg_pool3d(f, 1)
#             max_pool = F.adaptive_max_pool3d(f, 1)
#             pooled_features = torch.cat((avg_pool, max_pool), dim=1).view(batch_size, -1)
#             global_stats.append(pooled_features)
        
#         global_stats = torch.cat(global_stats, dim=1) 
#         weights = self.fc(global_stats)               
#         weights = weights.view(batch_size, self.num_features, self.num_channels, 1, 1, 1)
#         weights = torch.softmax(weights, dim=1)
#         return weights


# class FeatureAdapter3D(nn.Module):
#     def __init__(self, in_channels_C, out_channels):
#         super().__init__()
#         concat_channels = 3 * in_channels_C 
#         self.fusion_conv = nn.Conv3d(
#             in_channels=concat_channels, 
#             out_channels=out_channels, 
#             kernel_size=1
#         )
#         self.spatial_smooth = nn.Sequential(
#             nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, bias=False),
#             nn.InstanceNorm3d(out_channels),
#             nn.LeakyReLU(0.2, inplace=False)
#         )

#     def forward(self, x):
#         B, D, S, C, H, W = x.shape
#         x = x.permute(0, 2, 3, 1, 4, 5) 
#         x = x.reshape(B, S * C, D, H, W)
#         x = self.fusion_conv(x)
#         x = self.spatial_smooth(x)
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


# # =====================================================================
# # 🌟 混合输入大模型特征融合外挂模块 (物理尺度对齐拼接版，保留您的组件)
# # =====================================================================
# class SAMFeatureFusionModule(nn.Module):
#     def __init__(self, enc_nf=[48, 96, 192], use_checkpoint=False):
#         super().__init__()
#         self.use_checkpoint = use_checkpoint
#         self.acti_fn = nn.LeakyReLU(0.2, inplace=False)
        
#         # 1. 3D 特征维度映射适配
#         self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
#         self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
#         self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
#         # 🌟 LEVEL 1 (1/2 尺度融合) - 针对拼接特征 f4 专门设计为双通道拼接输入
#         # 移动端 96 通道 + 固定端 96 通道 = 192 通道
#         self.se_sam_1 = SEBlock3D(channels=96*2, reduction=16)
#         self.proj_1 = nn.Conv3d(96*2, enc_nf[0], kernel_size=1) # 192 -> 48 (对应 f4)
#         self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
#         self.global_weight_1 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[0])
#         self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

#         # LEVEL 2 (1/4 尺度融合) - 单通道对齐流 (192通道 -> 96通道)
#         self.se_sam_2 = SEBlock3D(channels=192, reduction=16)
#         self.proj_2 = nn.Conv3d(192, enc_nf[1], kernel_size=1)
#         self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
#         self.global_weight_2 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[1])
#         self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

#         # LEVEL 3 (1/8 尺度融合) - 单通道对齐流 (768通道 -> 192通道)
#         self.se_sam_3 = SEBlock3D(channels=768, reduction=16)
#         self.proj_3 = nn.Conv3d(768, enc_nf[2], kernel_size=1)
#         self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
#         self.global_weight_3 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[2])
#         self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

#     # 🌟 LEVEL 1 专用：大模型拼接特征融合前向传播
#     def fuse_forward_concat(self, R_i, m_feat, f_feat, se_sam, proj_layer, norm_sam, global_weight_layer, fusion_layer):
#         target_size = R_i.shape[2:]
#         m_resized = F.interpolate(m_feat, size=target_size, mode='trilinear', align_corners=True)
#         f_resized = F.interpolate(f_feat, size=target_size, mode='trilinear', align_corners=True)
        
#         # 🌟 核心：对应 f4 的拼接特性，在融合模块内首先对双侧大模型先验进行通道拼接
#         sam_concat = torch.cat([m_resized, f_resized], dim=1) 
        
#         sam_weighted = se_sam(sam_concat)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         features = [R_i, S_joint]
#         global_weights = global_weight_layer(features)
#         w_R = global_weights[:, 0]
#         w_S = global_weights[:, 1]
        
#         R_i_weighted = R_i * w_R
#         S_joint_weighted = S_joint * w_S

#         x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
#         # out = fusion_layer(x) + R_i
#         out = fusion_layer(x)
#         return out

#     # 🌟 LEVEL 2 & 3 专用：单通道对齐特征前向传播
#     def fuse_forward_single(self, R_i, feat, se_sam, proj_layer, norm_sam, global_weight_layer, fusion_layer):
#         target_size = R_i.shape[2:]
#         resized = F.interpolate(feat, size=target_size, mode='trilinear', align_corners=True)
        
#         sam_weighted = se_sam(resized)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         features = [R_i, S_joint]
#         global_weights = global_weight_layer(features)
#         w_R = global_weights[:, 0]
#         w_S = global_weights[:, 1]
        
#         R_i_weighted = R_i * w_R
#         S_joint_weighted = S_joint * w_S

#         x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
#         # out = fusion_layer(x) + R_i
#         out = fusion_layer(x)
#         return out

#     # 🌟 LEVEL 3 融合调用接口 (1/8 物理尺度，单侧对齐流)
#     def fuse_level3(self, R_i, feat):
#         adapted = self.adapter_32(feat)
#         if self.use_checkpoint and R_i.requires_grad:
#             return checkpoint.checkpoint(
#                 self.fuse_forward_single, R_i, adapted,
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.global_weight_3, self.fusion_3
#             )
#         return self.fuse_forward_single(
#             R_i, adapted,
#             self.se_sam_3, self.proj_3, self.norm_sam_3, self.global_weight_3, self.fusion_3
#         )

#     # 🌟 LEVEL 2 融合调用接口 (1/4 物理尺度，单侧对齐流)
#     def fuse_level2(self, R_i, feat):
#         adapted = self.adapter_64(feat)
#         if self.use_checkpoint and R_i.requires_grad:
#             return checkpoint.checkpoint(
#                 self.fuse_forward_single, R_i, adapted,
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.global_weight_2, self.fusion_2
#             )
#         return self.fuse_forward_single(
#             R_i, adapted,
#             self.se_sam_2, self.proj_2, self.norm_sam_2, self.global_weight_2, self.fusion_2
#         )

#     # 🌟 LEVEL 1 融合调用接口 (1/2 物理尺度，大模型拼接流融合 f4)
#     def fuse_level1(self, f4, m_feat_128, f_feat_128):
#         adapted_m = self.adapter_128(m_feat_128)
#         adapted_f = self.adapter_128(f_feat_128)
#         if self.use_checkpoint and f4.requires_grad:
#             return checkpoint.checkpoint(
#                 self.fuse_forward_concat, f4, adapted_m, adapted_f,
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.global_weight_1, self.fusion_1
#             )
#         return self.fuse_forward_concat(
#             f4, adapted_m, adapted_f,
#             self.se_sam_1, self.proj_1, self.norm_sam_1, self.global_weight_1, self.fusion_1
#         )








# # sam_fusion_module.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.checkpoint as checkpoint

# # =====================================================================
# # 1. 基础核心组件 (SEBlock3D / 双路自适应独立门控 / 3D 特征适配层)
# # =====================================================================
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


# class SAMFeatureSelectionAttention(nn.Module):
#     """
#     双路独立门控模块 (Symmetrical Independent Gating)
#     同时对主干特征 R_i 和大模型特征 S_joint 进行自适应独立筛选。
#     """
#     def __init__(self, num_channels):
#         super().__init__()
#         self.num_channels = num_channels
#         self.fc = nn.Sequential(
#             nn.Linear(num_channels * 4, num_channels * 2),
#             nn.ReLU(inplace=False),
#             nn.Linear(num_channels * 2, num_channels * 2),
#             nn.Sigmoid() 
#         )

#     def forward(self, R_i, S_joint):
#         batch_size = R_i.size(0)
        
#         # 1. 提取主干特征 R_i 的全局空间统计量
#         avg_R = F.adaptive_avg_pool3d(R_i, 1).view(batch_size, -1)
#         max_R = F.adaptive_max_pool3d(R_i, 1).view(batch_size, -1)
        
#         # 2. 提取大模型特征 S_joint 的全局空间统计量
#         avg_S = F.adaptive_avg_pool3d(S_joint, 1).view(batch_size, -1)
#         max_S = F.adaptive_max_pool3d(S_joint, 1).view(batch_size, -1)
        
#         # 3. 拼接全局特征
#         global_stats = torch.cat([avg_R, max_R, avg_S, max_S], dim=1) 
        
#         # 4. 计算独立权重
#         weights = self.fc(global_stats) 
#         weights = weights.view(batch_size, 2, self.num_channels, 1, 1, 1)
#         w_R = weights[:, 0] 
#         w_S = weights[:, 1] 
        
#         return w_R, w_S


# class FeatureAdapter3D(nn.Module):
#     def __init__(self, in_channels_C, out_channels):
#         super().__init__()
#         concat_channels = 3 * in_channels_C 
#         self.fusion_conv = nn.Conv3d(
#             in_channels=concat_channels, 
#             out_channels=out_channels, 
#             kernel_size=1
#         )
#         self.spatial_smooth = nn.Sequential(
#             nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, bias=False),
#             # 🌟 替换为 GroupNorm：对大模型输入特征进行平滑归一化
#             nn.GroupNorm(num_groups=8, num_channels=out_channels),
#             nn.LeakyReLU(0.2, inplace=False)
#         )

#     def forward(self, x):
#         B, D, S, C, H, W = x.shape
#         x = x.permute(0, 2, 3, 1, 4, 5) 
#         x = x.reshape(B, S * C, D, H, W)
#         x = self.fusion_conv(x)
#         x = self.spatial_smooth(x)
#         return x 


# class FusionBlock3D(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3):
#         super().__init__()
#         self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding='same')
#         self.acti = nn.LeakyReLU(0.2, inplace=False)
#         # 🌟 核心替换：使用 GroupNorm 代替 InstanceNorm3d，保护 Transformer 计算时空间相对尺度的完整性
#         self.norm = nn.GroupNorm(num_groups=8, num_channels=out_channels)

#     def forward(self, x):
#         x = self.conv(x)
#         x = self.acti(x)
#         x = self.norm(x)
#         return x


# # =====================================================================
# # 🌟 重构后：完美适配 Transformer 注意力机制的特征融合外挂模块
# # =====================================================================
# class SAMFeatureFusionModule(nn.Module):
#     def __init__(self, enc_nf=[16, 32, 32], use_checkpoint=False):
#         super().__init__()
#         self.use_checkpoint = use_checkpoint
#         self.acti_fn = nn.LeakyReLU(0.2, inplace=False)
        
#         # 1. 3D 特征维度映射适配
#         self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
#         self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
#         self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
#         # 2. LEVEL 1 (128 尺度融合) - 自动适配主干模型的通道数 enc_nf[0]
#         self.se_sam_1 = SEBlock3D(channels=96, reduction=16)
#         self.proj_1 = nn.Conv3d(96, enc_nf[0], kernel_size=1)
#         # 🌟 替换为 GroupNorm
#         self.norm_sam_1 = nn.GroupNorm(num_groups=8, num_channels=enc_nf[0])
#         self.selection_gate_1 = SAMFeatureSelectionAttention(num_channels=enc_nf[0])
#         self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

#         # 3. LEVEL 2 (64 尺度融合) - 自动适配主干模型的通道数 enc_nf[1]
#         self.se_sam_2 = SEBlock3D(channels=192, reduction=16)
#         self.proj_2 = nn.Conv3d(192, enc_nf[1], kernel_size=1)
#         # 🌟 替换为 GroupNorm
#         self.norm_sam_2 = nn.GroupNorm(num_groups=8, num_channels=enc_nf[1])
#         self.selection_gate_2 = SAMFeatureSelectionAttention(num_channels=enc_nf[1])
#         self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

#         # 4. LEVEL 3 (32 尺度融合) - 自动适配主干模型的通道数 enc_nf[2]
#         self.se_sam_3 = SEBlock3D(channels=768, reduction=16)
#         self.proj_3 = nn.Conv3d(768, enc_nf[2], kernel_size=1)
#         # 🌟 替换为 GroupNorm
#         self.norm_sam_3 = nn.GroupNorm(num_groups=8, num_channels=enc_nf[2])
#         self.selection_gate_3 = SAMFeatureSelectionAttention(num_channels=enc_nf[2])
#         self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

#     def fuse_forward(self, R_i, feat, se_sam, proj_layer, norm_sam, selection_gate, fusion_layer):
#         # 动态获取主干特征图的当前空间分辨率
#         target_size = R_i.shape[2:]
        
#         # 100% 任意尺度重采样对齐
#         resized = F.interpolate(feat, size=target_size, mode='trilinear', align_corners=True)
        
#         sam_weighted = se_sam(resized)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         # 1. 计算主干特征 w_R 和 大模型特征 w_S 的自适应独立筛选权重
#         w_R, w_S = selection_gate(R_i, S_joint)
        
#         # 2. 双路自适应独立加权筛选
#         R_i_weighted = R_i * w_R
#         S_joint_weighted = S_joint * w_S

#         # 3. 拼接并直接进行卷积融合输出
#         x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
#         out = fusion_layer(x)
#         return out

#     # 极简单侧特征调用接口
#     def forward(self, Renc, feats):
#         feat_128, feat_64, feat_32 = feats
        
#         # 对大特征执行通道和空间平滑适配
#         adapted_128 = self.adapter_128(feat_128)
#         adapted_64  = self.adapter_64(feat_64)
#         adapted_32  = self.adapter_32(feat_32)   
        
#         fused_Renc = list(Renc)
        
#         # --- Level 1 ---
#         if self.use_checkpoint and fused_Renc[1].requires_grad:
#             fused_Renc[1] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[1], adapted_128, 
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.selection_gate_1, self.fusion_1
#             )
#         else:
#             fused_Renc[1] = self.fuse_forward(
#                 fused_Renc[1], adapted_128, 
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.selection_gate_1, self.fusion_1
#             )
        
#         # --- Level 2 ---
#         if self.use_checkpoint and fused_Renc[2].requires_grad:
#             fused_Renc[2] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[2], adapted_64, 
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.selection_gate_2, self.fusion_2
#             )
#         else:
#             fused_Renc[2] = self.fuse_forward(
#                 fused_Renc[2], adapted_64, 
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.selection_gate_2, self.fusion_2
#             )
        
#         # --- Level 3 ---
#         if self.use_checkpoint and fused_Renc[3].requires_grad:
#             fused_Renc[3] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[3], adapted_32, 
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.selection_gate_3, self.fusion_3
#             )
#         else:
#             fused_Renc[3] = self.fuse_forward(
#                 fused_Renc[3], adapted_32, 
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.selection_gate_3, self.fusion_3
#             )
        
#         return fused_Renc




# # sam_fusion_module.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.checkpoint as checkpoint

# # =====================================================================
# # 1. 基础核心组件 (SEBlock3D / 双路 Sigmoid 独立门控 / 3D 特征适配层)
# # =====================================================================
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


# class SAMFeatureSelectionAttention(nn.Module):
#     """
#     🌟 升级：双路自适应独立门控模块 (Symmetrical Independent Gating)
#     同时对主干特征 R_i 和大模型特征 S_joint 进行自适应独立筛选。
#     不限制权重相加为 1，使用 Sigmoid 独立控制两路特征流的引入比例。
#     """
#     def __init__(self, num_channels):
#         super().__init__()
#         self.num_channels = num_channels
#         self.fc = nn.Sequential(
#             nn.Linear(num_channels * 4, num_channels * 2),
#             nn.ReLU(inplace=False),
#             nn.Linear(num_channels * 2, num_channels * 2),
#             nn.Sigmoid()  # 使用 Sigmoid 独立门控，输出 0~1 的权重
#         )

#     def forward(self, R_i, S_joint):
#         batch_size = R_i.size(0)
        
#         # 1. 提取主干特征 R_i 的全局空间统计量
#         avg_R = F.adaptive_avg_pool3d(R_i, 1).view(batch_size, -1)
#         max_R = F.adaptive_max_pool3d(R_i, 1).view(batch_size, -1)
        
#         # 2. 提取大模型特征 S_joint 的全局空间统计量
#         avg_S = F.adaptive_avg_pool3d(S_joint, 1).view(batch_size, -1)
#         max_S = F.adaptive_max_pool3d(S_joint, 1).view(batch_size, -1)
        
#         # 3. 无损拼接所有全局特征
#         global_stats = torch.cat([avg_R, max_R, avg_S, max_S], dim=1) 
        
#         # 4. 计算双向独立权重并变形为 3D 广播格式
#         weights = self.fc(global_stats) 
#         weights = weights.view(batch_size, 2, self.num_channels, 1, 1, 1)
#         w_R = weights[:, 0] 
#         w_S = weights[:, 1] 
        
#         return w_R, w_S


# class FeatureAdapter3D(nn.Module):
#     def __init__(self, in_channels_C, out_channels):
#         super().__init__()
#         concat_channels = 3 * in_channels_C 
#         self.fusion_conv = nn.Conv3d(
#             in_channels=concat_channels, 
#             out_channels=out_channels, 
#             kernel_size=1
#         )
#         self.spatial_smooth = nn.Sequential(
#             nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, bias=False),
#             nn.InstanceNorm3d(out_channels),
#             nn.LeakyReLU(0.2, inplace=False)
#         )

#     def forward(self, x):
#         B, D, S, C, H, W = x.shape
#         x = x.permute(0, 2, 3, 1, 4, 5) 
#         x = x.reshape(B, S * C, D, H, W)
#         x = self.fusion_conv(x)
#         x = self.spatial_smooth(x)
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


# # =====================================================================
# # 🌟 混合输入大模型特征融合外挂模块 (物理尺度完美对齐拼接 + 恒等残差加和)
# # =====================================================================
# class SAMFeatureFusionModule(nn.Module):
#     def __init__(self, enc_nf=[48, 96, 192], use_checkpoint=False):
#         super().__init__()
#         self.use_checkpoint = use_checkpoint
#         self.acti_fn = nn.LeakyReLU(0.2, inplace=False)
        
#         # 1. 3D 特征维度映射适配
#         self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
#         self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
#         self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
#         # 🌟 LEVEL 1 (1/2 尺度融合) - 针对拼接特征 f4 专门设计为双通道拼接输入
#         # 移动端 96 通道 + 固定端 96 通道 = 192 通道
#         self.se_sam_1 = SEBlock3D(channels=96*2, reduction=16)
#         self.proj_1 = nn.Conv3d(96*2, enc_nf[0], kernel_size=1) # 192 -> 48 (对应 f4)
#         self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
#         self.selection_gate_1 = SAMFeatureSelectionAttention(num_channels=enc_nf[0])
#         self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

#         # LEVEL 2 (1/4 尺度融合) - 单通道对齐流 (192通道 -> 96通道)
#         self.se_sam_2 = SEBlock3D(channels=192, reduction=16)
#         self.proj_2 = nn.Conv3d(192, enc_nf[1], kernel_size=1)
#         self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
#         self.selection_gate_2 = SAMFeatureSelectionAttention(num_channels=enc_nf[1])
#         self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

#         # LEVEL 3 (1/8 尺度融合) - 单通道对齐流 (768通道 -> 192通道)
#         self.se_sam_3 = SEBlock3D(channels=768, reduction=16)
#         self.proj_3 = nn.Conv3d(768, enc_nf[2], kernel_size=1)
#         self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
#         self.selection_gate_3 = SAMFeatureSelectionAttention(num_channels=enc_nf[2])
#         self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

#     # 🌟 LEVEL 1 前向传播 (双通道拼接 + 您极力推荐的恒等残差直连)
#     def fuse_forward_concat(self, R_i, m_feat, f_feat, se_sam, proj_layer, norm_sam, selection_gate, fusion_layer):
#         target_size = R_i.shape[2:]
#         m_resized = F.interpolate(m_feat, size=target_size, mode='trilinear', align_corners=True)
#         f_resized = F.interpolate(f_feat, size=target_size, mode='trilinear', align_corners=True)
        
#         # 对应 f4 的拼接特征：在通道维度上进行双侧先验拼接
#         sam_concat = torch.cat([m_resized, f_resized], dim=1) 
        
#         sam_weighted = se_sam(sam_concat)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         w_R, w_S = selection_gate(R_i, S_joint)
#         R_i_weighted = R_i * w_R
#         S_joint_weighted = S_joint * w_S

#         x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
#         # 🌟 引入残差加法，完美保护自注意力特征
#         out = fusion_layer(x) + R_i
#         # out = fusion_layer(x)
#         return out

#     # 🌟 LEVEL 2 & 3 前向传播 (单侧对齐流 + 您极力推荐的恒等残差直连)
#     def fuse_forward_single(self, R_i, feat, se_sam, proj_layer, norm_sam, selection_gate, fusion_layer):
#         target_size = R_i.shape[2:]
#         resized = F.interpolate(feat, size=target_size, mode='trilinear', align_corners=True)
        
#         sam_weighted = se_sam(resized)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         w_R, w_S = selection_gate(R_i, S_joint)
#         R_i_weighted = R_i * w_R
#         S_joint_weighted = S_joint * w_S

#         x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
#         # 🌟 引入残差加法
#         out = fusion_layer(x) + R_i
#         return out

#     # 🌟 LEVEL 3 融合调用接口 (1/8 物理尺度，单侧对齐流)
#     def fuse_level3(self, R_i, feat):
#         adapted = self.adapter_32(feat)
#         if self.use_checkpoint and R_i.requires_grad:
#             return checkpoint.checkpoint(
#                 self.fuse_forward_single, R_i, adapted,
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.selection_gate_3, self.fusion_3
#             )
#         return self.fuse_forward_single(
#             R_i, adapted,
#             self.se_sam_3, self.proj_3, self.norm_sam_3, self.selection_gate_3, self.fusion_3
#         )

#     # 🌟 LEVEL 2 融合调用接口 (1/4 物理尺度，单侧对齐流)
#     def fuse_level2(self, R_i, feat):
#         adapted = self.adapter_64(feat)
#         if self.use_checkpoint and R_i.requires_grad:
#             return checkpoint.checkpoint(
#                 self.fuse_forward_single, R_i, adapted,
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.selection_gate_2, self.fusion_2
#             )
#         return self.fuse_forward_single(
#             R_i, adapted,
#             self.se_sam_2, self.proj_2, self.norm_sam_2, self.selection_gate_2, self.fusion_2
#         )

#     # 🌟 LEVEL 1 融合调用接口 (1/2 物理尺度，大模型拼接流融合 f4)
#     def fuse_level1(self, f4, m_feat_128, f_feat_128):
#         adapted_m = self.adapter_128(m_feat_128)
#         adapted_f = self.adapter_128(f_feat_128)
#         if self.use_checkpoint and f4.requires_grad:
#             return checkpoint.checkpoint(
#                 self.fuse_forward_concat, f4, adapted_m, adapted_f,
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.selection_gate_1, self.fusion_1
#             )
#         return self.fuse_forward_concat(
#             f4, adapted_m, adapted_f,
#             self.se_sam_1, self.proj_1, self.norm_sam_1, self.selection_gate_1, self.fusion_1
#         )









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
            nn.ReLU(inplace=False),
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
            nn.ReLU(),
            nn.Linear(num_channels * num_features, num_channels),
            nn.ReLU(),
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
    """
    3D 特征适配器：
    仅专注于将 SAM 6维原始特征变换并聚合成标准的 5维特征，不再保留冗余的内部空间注意力。
    """
    def __init__(self, in_channels_C, out_channels):
        super().__init__()
        concat_channels = 3 * in_channels_C 
        self.fusion_conv = nn.Conv3d(
            in_channels=concat_channels, 
            out_channels=out_channels, 
            kernel_size=1
        )
        # self.spatial_smooth = nn.Sequential(
        #     nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, bias=False),
        #     nn.InstanceNorm3d(out_channels),
        #     nn.LeakyReLU(0.2, inplace=False)
        # )

    def forward(self, x):
        B, D, S, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1, 4, 5) 
        x = x.reshape(B, S * C, D, H, W)
        x = self.fusion_conv(x)
        # x = self.spatial_smooth(x)
        return x 


class FusionBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding='same')
        self.acti = nn.LeakyReLU(0.2, inplace=False)
        self.norm = nn.InstanceNorm3d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = self.acti(x)
        x = self.norm(x)
        return x


# =====================================================================
#  通用多尺度特征自适应融合外挂模块 (空间门控后置、尺寸对齐优化版)
# =====================================================================
class SAMFeatureFusionModule(nn.Module):
    def __init__(self, enc_nf=[16, 32, 32], use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.acti_fn = nn.LeakyReLU(0.2, inplace=False)
        
        # 1. 3D 维度通道对齐器
        self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
        self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
        self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
        # 2. Level 1 融合组件（对应主网络 1/2 尺度，通道数 48）
        self.se_sam_1 = SEBlock3D(channels=96*2, reduction=16)
        self.proj_1 = nn.Conv3d(96*2, enc_nf[0], kernel_size=1)
        self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
        #  针对 Level 1 的独立空间自适应门控 (输入通道为 enc_nf[0])
        self.spatial_gate_1 = nn.Sequential(
            nn.Conv3d(enc_nf[0], 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.global_weight_1 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[0])
        self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

        # 3. Level 2 融合组件（对应主网络 1/4 尺度，通道数 96）
        self.se_sam_2 = SEBlock3D(channels=192*2, reduction=16)
        self.proj_2 = nn.Conv3d(192*2, enc_nf[1], kernel_size=1)
        self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
        #  针对 Level 2 的独立空间自适应门控 (输入通道为 enc_nf[1])
        self.spatial_gate_2 = nn.Sequential(
            nn.Conv3d(enc_nf[1], 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.global_weight_2 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[1])
        self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

        # 4. Level 3 融合组件（对应主网络 1/8 尺度，通道数 192）
        self.se_sam_3 = SEBlock3D(channels=768*2, reduction=16)
        self.proj_3 = nn.Conv3d(768*2, enc_nf[2], kernel_size=1)
        self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
        #  针对 Level 3 的独立空间自适应门控 (输入通道为 enc_nf[2])
        self.spatial_gate_3 = nn.Sequential(
            nn.Conv3d(enc_nf[2], 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )
        self.global_weight_3 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[2])
        self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

    def fuse_forward(self, R_i, m_feat, f_feat, se_sam, proj_layer, norm_sam, spatial_gate_layer, global_weight_layer, fusion_layer):
        # 获取主干特征图当前空间物理分辨率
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
        
        #  3. 后置空间自适应门控：在大模型特征插值到目标分辨率后，对其进行局部边界特征提取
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
        # 5. 拼接并通过 3D 卷积输出最终跳跃连接特征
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
                self.se_sam_1, self.proj_1, self.norm_sam_1, self.spatial_gate_1, self.global_weight_1, self.fusion_1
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
                self.se_sam_2, self.proj_2, self.norm_sam_2, self.spatial_gate_2, self.global_weight_2, self.fusion_2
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
                self.se_sam_3, self.proj_3, self.norm_sam_3, self.spatial_gate_3, self.global_weight_3, self.fusion_3
            )
        else:
            fused_Renc[3] = self.fuse_forward(
                fused_Renc[3], m_32, f_32, 
                self.se_sam_3, self.proj_3, self.norm_sam_3, self.spatial_gate_3, self.global_weight_3, self.fusion_3
            )
        
        return fused_Renc






# #gaojibanben 高i及
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.checkpoint as checkpoint

# # =====================================================================
# # 1. 基础核心组件 (SEBlock3D / 自适应权重 / 3D 特征适配层)
# # =====================================================================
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


# class AdaptiveParameterLearning(nn.Module):
#     def __init__(self, num_features, num_channels):
#         super().__init__()
#         self.num_features = num_features
#         self.num_channels = num_channels
#         self.fc = nn.Sequential(
#             nn.Linear(num_channels * num_features * 2, num_channels * num_features),  
#             nn.ReLU(),
#             nn.Linear(num_channels * num_features, num_channels),
#             nn.ReLU(),
#             nn.Linear(num_channels, num_channels * num_features) 
#         )

#     def forward(self, features):
#         batch_size = features[0].size(0)
#         global_stats = []
#         for f in features:
#             avg_pool = F.adaptive_avg_pool3d(f, 1)
#             max_pool = F.adaptive_max_pool3d(f, 1)
#             pooled_features = torch.cat((avg_pool, max_pool), dim=1).view(batch_size, -1)
#             global_stats.append(pooled_features)
        
#         global_stats = torch.cat(global_stats, dim=1) 
#         weights = self.fc(global_stats)               
#         weights = weights.view(batch_size, self.num_features, self.num_channels, 1, 1, 1)
#         weights = torch.softmax(weights, dim=1)
#         return weights


# class FeatureAdapter3D(nn.Module):
#     """
#     3D 特征适配器（极轻量化版本）：
#     不再内部计算空间注意力，仅专注于将 SAM 特征转换为标准 3D 5维特征并进行空间平滑。
#     """
#     def __init__(self, in_channels_C, out_channels):
#         super().__init__()
#         concat_channels = 3 * in_channels_C 
#         self.fusion_conv = nn.Conv3d(
#             in_channels=concat_channels, 
#             out_channels=out_channels, 
#             kernel_size=1
#         )
#         self.spatial_smooth = nn.Sequential(
#             nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels, bias=False),
#             nn.InstanceNorm3d(out_channels),
#             nn.LeakyReLU(0.2, inplace=False)
#         )

#     def forward(self, x):
#         B, D, S, C, H, W = x.shape
#         x = x.permute(0, 2, 3, 1, 4, 5) 
#         x = x.reshape(B, S * C, D, H, W)
#         x = self.fusion_conv(x)
#         x = self.spatial_smooth(x)
#         return x 


# # =====================================================================
# # 2. 多尺度空洞空间注意力（独立作为组件）
# # =====================================================================
# class SpatialAttention(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv_3 = nn.Conv3d(2, 1, kernel_size=3, padding=1, dilation=1, bias=False)
#         self.conv_5 = nn.Conv3d(2, 1, kernel_size=3, padding=2, dilation=2, bias=False) 
#         self.conv_7 = nn.Conv3d(2, 1, kernel_size=3, padding=3, dilation=3, bias=False) 
#         self.conv_out = nn.Conv3d(3, 1, kernel_size=1)
#         self.sigmoid = nn.Sigmoid()
        
#     def forward(self, x):
#         x_avg = torch.mean(x, dim=1, keepdim=True)
#         x_max, _ = torch.max(x, dim=1, keepdim=True)
#         out = torch.cat([x_avg, x_max], dim=1)
        
#         out_3 = self.conv_3(out)
#         out_5 = self.conv_5(out)
#         out_7 = self.conv_7(out)
        
#         out = torch.cat([out_3, out_5, out_7], dim=1)
#         out = self.conv_out(out)
#         out = self.sigmoid(out)
        
#         return x * out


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


# # =====================================================================
# # 3. 多尺度特征自适应融合外挂模块（后置空间注意力版）
# # =====================================================================
# class SAMFeatureFusionModule(nn.Module):
#     def __init__(self, enc_nf=[16, 32, 32], use_checkpoint=False):
#         super().__init__()
#         self.use_checkpoint = use_checkpoint
#         self.acti_fn = nn.LeakyReLU(0.2, inplace=False)
        
#         self.adapter_128 = FeatureAdapter3D(in_channels_C=32,  out_channels=96)
#         self.adapter_64  = FeatureAdapter3D(in_channels_C=64,  out_channels=192)
#         self.adapter_32  = FeatureAdapter3D(in_channels_C=256, out_channels=768)
        
#         # Level 1 (通道 48) - 空间注意力后置
#         self.se_sam_1 = SEBlock3D(channels=96*2, reduction=16)
#         self.proj_1 = nn.Conv3d(96*2, enc_nf[0], kernel_size=1)
#         self.norm_sam_1 = nn.InstanceNorm3d(enc_nf[0])
#         self.spatial_att_1 = SpatialAttention() # 🌟 在 1/2 重采样目标尺寸下工作
#         self.global_weight_1 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[0])
#         self.fusion_1 = FusionBlock3D(in_channels=enc_nf[0] * 2, out_channels=enc_nf[0], kernel_size=3)

#         # Level 2 (通道 96) - 空间注意力后置
#         self.se_sam_2 = SEBlock3D(channels=192*2, reduction=16)
#         self.proj_2 = nn.Conv3d(192*2, enc_nf[1], kernel_size=1)
#         self.norm_sam_2 = nn.InstanceNorm3d(enc_nf[1])
#         self.spatial_att_2 = SpatialAttention() # 🌟 在 1/4 重采样目标尺寸下工作
#         self.global_weight_2 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[1])
#         self.fusion_2 = FusionBlock3D(in_channels=enc_nf[1] * 2, out_channels=enc_nf[1], kernel_size=3)

#         # Level 3 (通道 192) - 空间注意力后置
#         self.se_sam_3 = SEBlock3D(channels=768*2, reduction=16)
#         self.proj_3 = nn.Conv3d(768*2, enc_nf[2], kernel_size=1)
#         self.norm_sam_3 = nn.InstanceNorm3d(enc_nf[2])
#         self.spatial_att_3 = SpatialAttention() # 🌟 在 1/8 重采样目标尺寸下工作
#         self.global_weight_3 = AdaptiveParameterLearning(num_features=2, num_channels=enc_nf[2])
#         self.fusion_3 = FusionBlock3D(in_channels=enc_nf[2] * 2, out_channels=enc_nf[2], kernel_size=3)

#     def fuse_forward(self, R_i, m_feat, f_feat, se_sam, proj_layer, norm_sam, spatial_att, global_weight_layer, fusion_layer):
#         target_size = R_i.shape[2:]
        
#         # 1. 先进行尺寸重采样
#         m_resized = F.interpolate(m_feat, size=target_size, mode='trilinear', align_corners=True)
#         f_resized = F.interpolate(f_feat, size=target_size, mode='trilinear', align_corners=True)
        
#         # 2. 特征融合与特征映射
#         sam_concat = torch.cat([m_resized, f_resized], dim=1) 
#         sam_weighted = se_sam(sam_concat)
#         S_joint = proj_layer(sam_weighted)
#         S_joint = self.acti_fn(S_joint)
#         S_joint = norm_sam(S_joint)
        
#         # 🌟 3. 在目标对齐尺寸上运行多尺度空间注意力！
#         S_joint = spatial_att(S_joint)
        
#         # 4. 融合与自适应权重加权
#         features = [R_i, S_joint]
#         global_weights = global_weight_layer(features)
#         w_R = global_weights[:, 0]
#         w_S = global_weights[:, 1]
        
#         R_i_weighted = R_i * w_R
#         S_joint_weighted = S_joint * w_S

#         x = torch.cat([R_i_weighted, S_joint_weighted], dim=1)
#         out = fusion_layer(x)
#         return out

#     def forward(self, Renc, moving_feats, fixed_feats):
#         m_feat_128, m_feat_64, m_feat_32 = moving_feats
#         f_feat_128, f_feat_64, f_feat_32 = fixed_feats
        
#         m_128 = self.adapter_128(m_feat_128)
#         m_64  = self.adapter_64(m_feat_64)
#         m_32  = self.adapter_32(m_feat_32)   
        
#         f_128 = self.adapter_128(f_feat_128) 
#         f_64  = self.adapter_64(f_feat_64)   
#         f_32  = self.adapter_32(f_feat_32)   
        
#         fused_Renc = list(Renc)
        
#         # --- Level 1 融合 ---
#         if self.use_checkpoint and fused_Renc[1].requires_grad:
#             fused_Renc[1] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[1], m_128, f_128, 
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.spatial_att_1, self.global_weight_1, self.fusion_1
#             )
#         else:
#             fused_Renc[1] = self.fuse_forward(
#                 fused_Renc[1], m_128, f_128, 
#                 self.se_sam_1, self.proj_1, self.norm_sam_1, self.spatial_att_1, self.global_weight_1, self.fusion_1
#             )
        
#         # --- Level 2 融合 ---
#         if self.use_checkpoint and fused_Renc[2].requires_grad:
#             fused_Renc[2] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[2], m_64, f_64, 
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.spatial_att_2, self.global_weight_2, self.fusion_2
#             )
#         else:
#             fused_Renc[2] = self.fuse_forward(
#                 fused_Renc[2], m_64, f_64, 
#                 self.se_sam_2, self.proj_2, self.norm_sam_2, self.spatial_att_2, self.global_weight_2, self.fusion_2
#             )
        
#         # --- Level 3 融合 ---
#         if self.use_checkpoint and fused_Renc[3].requires_grad:
#             fused_Renc[3] = checkpoint.checkpoint(
#                 self.fuse_forward, fused_Renc[3], m_32, f_32, 
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.spatial_att_3, self.global_weight_3, self.fusion_3
#             )
#         else:
#             fused_Renc[3] = self.fuse_forward(
#                 fused_Renc[3], m_32, f_32, 
#                 self.se_sam_3, self.proj_3, self.norm_sam_3, self.spatial_att_3, self.global_weight_3, self.fusion_3
#             )
        
#         return fused_Renc