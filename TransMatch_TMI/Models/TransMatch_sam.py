# #比较好的
# import torch.nn as nn
# import torch
# import Models.Conv3dReLU as Conv3dReLU
# import Models.LWSA as LWSA
# import Models.LWCA as LWCA
# import Models.Decoder as Decoder
# import utils.configs_TransMatch as configs

# # 🌟 动态路径容错加载最新拼接级联版的 SAMFeatureFusionModule
# try:
#     from sam_fusion_module import SAMFeatureFusionModule
# except ImportError:
#     try:
#         from Model.sam_fusion_module import SAMFeatureFusionModule
#     except ImportError:
#         from Models.sam_fusion_module import SAMFeatureFusionModule


# class TransMatch(nn.Module):
#     def __init__(self, args):
#         super(TransMatch, self).__init__()

#         self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1)
#         self.c1 = Conv3dReLU.Conv3dReLU(2, 48, 3, 1, use_batchnorm=False)
#         self.c2 = Conv3dReLU.Conv3dReLU(2, 16, 3, 1, use_batchnorm=False)

#         config2 = configs.get_TransMatch_LPBA40_config()
#         self.moving_lwsa = LWSA.LWSA(config2)
#         self.fixed_lwsa = LWSA.LWSA(config2)

#         self.lwca1 = LWCA.LWCA(config2, dim_diy=96)
#         self.lwca2 = LWCA.LWCA(config2, dim_diy=192)
#         self.lwca3 = LWCA.LWCA(config2, dim_diy=384)
#         self.lwca4 = LWCA.LWCA(config2, dim_diy=768)

#         # 🌟 动态实例化特征融合模块，传入物理层级严格对齐的通道配置：
#         # - enc_nf[0] = 48  (Level 1 对应 1/2 尺度，通道数 48，对应物理对齐 f4)
#         # - enc_nf[1] = 96  (Level 2 对应 1/4 尺度，通道数 96，对应物理对齐 fea_4_cross)
#         # - enc_nf[2] = 192 (Level 3 对应 1/8 尺度，通道数 192，对应物理对齐 fea_8_cross)
#         self.sam_fusion = SAMFeatureFusionModule(enc_nf=[48, 96, 192], use_checkpoint=True)

#         self.up0 = Decoder.DecoderBlock(768, 384, skip_channels=384, use_batchnorm=False)
#         self.up1 = Decoder.DecoderBlock(384, 192, skip_channels=192, use_batchnorm=False)
#         self.up2 = Decoder.DecoderBlock(192, 96, skip_channels=96, use_batchnorm=False)
#         self.up3 = Decoder.DecoderBlock(96, 48, skip_channels=48, use_batchnorm=False)
#         self.up4 = Decoder.DecoderBlock(48, 16, skip_channels=16, use_batchnorm=False)
#         self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)

#         self.reg_head = Decoder.RegistrationHead(
#             in_channels=48,
#             out_channels=3,
#             kernel_size=3,
#         )

#     def forward(self, moving_Input, fixed_Input, moving_feats=None, fixed_feats=None):

#         input_fusion = torch.cat((moving_Input, fixed_Input), dim=1)

#         x_s1 = self.avg_pool(input_fusion)  # 用于concat AB后下采样1/2后的卷积的input

#         f4 = self.c1(x_s1)  # 下采样后的卷积
#         f5 = self.c2(input_fusion)  # 原始图像的卷积

#         B, _, _, _, _ = moving_Input.shape  # Batch, channel, height, width, depth

#         # 1. 提取 Moving 与 Fixed 各自的自注意力特征（完整的纯净双塔）
#         moving_fea_4, moving_fea_8, moving_fea_16, moving_fea_32 = self.moving_lwsa(moving_Input)
#         fixed_fea_4, fixed_fea_8, fixed_fea_16, fixed_fea_32 = self.fixed_lwsa(fixed_Input)

#         # 2. 交叉注意力计算：图像对齐（在未受任何外源特征干扰的原生自注意力特征空间中计算）
#         moving_fea_4_cross = self.lwca1(moving_fea_4, fixed_fea_4)
#         moving_fea_8_cross = self.lwca2(moving_fea_8, fixed_fea_8)
#         moving_fea_16_cross = self.lwca3(moving_fea_16, fixed_fea_16)
#         moving_fea_32_cross = self.lwca4(moving_fea_32, fixed_fea_32)

#         fixed_fea_4_cross = self.lwca1(fixed_fea_4, moving_fea_4)
#         fixed_fea_8_cross = self.lwca2(fixed_fea_8, moving_fea_8)
#         fixed_fea_16_cross = self.lwca3(fixed_fea_16, moving_fea_16)
#         fixed_fea_32_cross = self.lwca4(fixed_fea_32, moving_fea_32)

#         # 3. 🌟【解码重构：对应物理尺度严格对齐的自适应对齐融合】🌟
#         if moving_feats is not None and fixed_feats is not None:
#             # ─── ① 1/8 物理对应尺度单侧融合 (对齐融入 feat_32) ───
#             moving_fea_8_cross_fused = self.sam_fusion.fuse_level3(moving_fea_8_cross, moving_feats[2])
#             fixed_fea_8_cross_fused = self.sam_fusion.fuse_level3(fixed_fea_8_cross, fixed_feats[2])

#             # ─── ② 1/4 物理对应尺度单侧融合 (对齐融入 feat_64) ───
#             moving_fea_4_cross_fused = self.sam_fusion.fuse_level2(moving_fea_4_cross, moving_feats[1])
#             fixed_fea_4_cross_fused = self.sam_fusion.fuse_level2(fixed_fea_4_cross, fixed_feats[1])

#             # ─── ③ 1/2 物理对应尺度拼接融合 (对应 f4 特性，双侧大特征通道拼接后与 f4 融合) ───
#             f4_fused = self.sam_fusion.fuse_level1(f4, moving_feats[0], fixed_feats[0])
#         else:
#             moving_fea_8_cross_fused = moving_fea_8_cross
#             fixed_fea_8_cross_fused = fixed_fea_8_cross
#             moving_fea_4_cross_fused = moving_fea_4_cross
#             fixed_fea_4_cross_fused = fixed_fea_4_cross
#             f4_fused = f4

#         # 4. 对应尺度逐步解码重构形变场
#         x = self.up0(moving_fea_32_cross, moving_fea_16_cross, fixed_fea_16_cross)
#         x = self.up1(x, moving_fea_8_cross_fused, fixed_fea_8_cross_fused)  # 🌟 1/8 物理对应融合输入
#         x = self.up2(x, moving_fea_4_cross_fused, fixed_fea_4_cross_fused)  # 🌟 1/4 物理对应融合输入
#         x = self.up3(x, f4_fused)                                          # 🌟 1/2 物理对应拼接融合特征输入
#         x = self.up(x)
#         outputs = self.reg_head(x)
        
#         return outputs


# ##haimeipao还没跑
# import torch.nn as nn
# import torch
# import Models.Conv3dReLU as Conv3dReLU
# import Models.LWSA as LWSA
# import Models.LWCA as LWCA
# import Models.Decoder as Decoder
# import utils.configs_TransMatch as configs

# # 🌟 动态路径容错加载最新拼接级联版的 SAMFeatureFusionModule
# try:
#     from sam_fusion_module import SAMFeatureFusionModule
# except ImportError:
#     try:
#         from Model.sam_fusion_module import SAMFeatureFusionModule
#     except ImportError:
#         from Models.sam_fusion_module import SAMFeatureFusionModule


# class TransMatch(nn.Module):
#     def __init__(self, args):
#         super(TransMatch, self).__init__()

#         self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1)
#         self.c1 = Conv3dReLU.Conv3dReLU(2, 48, 3, 1, use_batchnorm=False)
#         self.c2 = Conv3dReLU.Conv3dReLU(2, 16, 3, 1, use_batchnorm=False)

#         config2 = configs.get_TransMatch_LPBA40_config()
#         self.moving_lwsa = LWSA.LWSA(config2)
#         self.fixed_lwsa = LWSA.LWSA(config2)

#         self.lwca1 = LWCA.LWCA(config2, dim_diy=96)
#         self.lwca2 = LWCA.LWCA(config2, dim_diy=192)
#         self.lwca3 = LWCA.LWCA(config2, dim_diy=384)
#         self.lwca4 = LWCA.LWCA(config2, dim_diy=768)

#         # 🌟 动态实例化特征融合模块，传入物理层级严格对齐的通道配置：
#         # - enc_nf[0] = 48  (Level 1 对应 1/2 尺度，通道数 48，对应物理对齐 f4)
#         # - enc_nf[1] = 96  (Level 2 对应 1/4 尺度，通道数 96，对应物理对齐 fea_4_cross)
#         # - enc_nf[2] = 192 (Level 3 对应 1/8 尺度，通道数 192，对应物理对齐 fea_8_cross)
#         self.sam_fusion = SAMFeatureFusionModule(enc_nf=[48, 96, 192], use_checkpoint=True)

#         self.up0 = Decoder.DecoderBlock(768, 384, skip_channels=384, use_batchnorm=False)
#         self.up1 = Decoder.DecoderBlock(384, 192, skip_channels=192, use_batchnorm=False)
#         self.up2 = Decoder.DecoderBlock(192, 96, skip_channels=96, use_batchnorm=False)
#         self.up3 = Decoder.DecoderBlock(96, 48, skip_channels=48, use_batchnorm=False)
#         self.up4 = Decoder.DecoderBlock(48, 16, skip_channels=16, use_batchnorm=False)
#         self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)

#         self.reg_head = Decoder.RegistrationHead(
#             in_channels=48,
#             out_channels=3,
#             kernel_size=3,
#         )
#         # 🌟 新增：多尺度形变场预测头（分别用于预测 1/16、1/8、1/4 尺度的粗糙形变场）
#         # 用于指导下一级大模型特征的 Warp 对齐
#         self.reg_head_level3 = Decoder.RegistrationHead(in_channels=384, out_channels=3, kernel_size=3) # 用于 up0 输出的 x
#         self.reg_head_level2 = Decoder.RegistrationHead(in_channels=192, out_channels=3, kernel_size=3) # 用于 up1 输出的 x
#         self.reg_head_level1 = Decoder.RegistrationHead(in_channels=96,  out_channels=3, kernel_size=3) # 用于 up2 输出的 x
# # TransMatch 文件的 forward 部分修改：
#     def forward(self, moving_Input, fixed_Input, moving_feats=None, fixed_feats=None):

#         input_fusion = torch.cat((moving_Input, fixed_Input), dim=1)

#         x_s1 = self.avg_pool(input_fusion)  # 用于concat AB后下采样1/2后的卷积的input

#         f4 = self.c1(x_s1)  # 下采样后的卷积
#         f5 = self.c2(input_fusion)  # 原始图像的卷积

#         B, _, _, _, _ = moving_Input.shape  # Batch, channel, height, width, depth

#         # 1. 提取 Moving 与 Fixed 各自的自注意力特征（完整的纯净双塔）
#         moving_fea_4, moving_fea_8, moving_fea_16, moving_fea_32 = self.moving_lwsa(moving_Input)
#         fixed_fea_4, fixed_fea_8, fixed_fea_16, fixed_fea_32 = self.fixed_lwsa(fixed_Input)

#         # 2. 交叉注意力计算：图像对齐（在未受任何外源特征干扰的原生自注意力特征空间中计算）
#         moving_fea_4_cross = self.lwca1(moving_fea_4, fixed_fea_4)
#         moving_fea_8_cross = self.lwca2(moving_fea_8, fixed_fea_8)
#         moving_fea_16_cross = self.lwca3(moving_fea_16, fixed_fea_16)
#         moving_fea_32_cross = self.lwca4(moving_fea_32, fixed_fea_32)

#         fixed_fea_4_cross = self.lwca1(fixed_fea_4, moving_fea_4)
#         fixed_fea_8_cross = self.lwca2(fixed_fea_8, moving_fea_8)
#         fixed_fea_16_cross = self.lwca3(fixed_fea_16, moving_fea_16)
#         fixed_fea_32_cross = self.lwca4(fixed_fea_32, moving_fea_32)

#         # 3. 对应尺度逐步解码重构形变场
#         # (Level 0 / 1/16 尺度：为最粗糙层，不需要进行解剖微调)
#         x = self.up0(moving_fea_32_cross, moving_fea_16_cross, fixed_fea_16_cross)
        
#         # 🌟 LEVEL 3 (1/8 尺度融合) 🌟
#         if moving_feats is not None and fixed_feats is not None:
#             # 1. 预测当前尺度（1/16）的流场
#             flow_level3 = self.reg_head_level3(x)
#             # 2. 上采样至 1/8 尺度，位移尺度乘以 2.0 保持一致
#             flow_level3_upsampled = nn.functional.interpolate(
#                 flow_level3, scale_factor=2, mode='trilinear', align_corners=False
#             ) * 2.0
            
#             # 🌟【核心修改】：直接调用已经集成好了 3D 动态空间变换器的级联层，完美避开 5D/6D 冲突
#             moving_fea_8_cross_fused = self.sam_fusion.fuse_level3(moving_fea_8_cross, moving_feats[2], fixed_feats[2], current_flow=flow_level3_upsampled)
#             fixed_fea_8_cross_fused = self.sam_fusion.fuse_level3(fixed_fea_8_cross, moving_feats[2], fixed_feats[2], current_flow=flow_level3_upsampled)
#         else:
#             moving_fea_8_cross_fused = moving_fea_8_cross
#             fixed_fea_8_cross_fused = fixed_fea_8_cross

#         # 🌟 LEVEL 2 (1/4 尺度融合) 🌟
#         if moving_feats is not None and fixed_feats is not None:
#             # 1. 预测当前尺度（1/8）的流场
#             flow_level2 = self.reg_head_level2(x)
#             # 2. 上采样至 1/4 尺度，位移尺度乘以 2.0
#             flow_level2_upsampled = nn.functional.interpolate(
#                 flow_level2, scale_factor=2, mode='trilinear', align_corners=False
#             ) * 2.0
            
#             moving_fea_4_cross_fused = self.sam_fusion.fuse_level2(moving_fea_4_cross, moving_feats[1], fixed_feats[1], current_flow=flow_level2_upsampled)
#             fixed_fea_4_cross_fused = self.sam_fusion.fuse_level2(fixed_fea_4_cross, moving_feats[1], fixed_feats[1], current_flow=flow_level2_upsampled)
#         else:
#             moving_fea_4_cross_fused = moving_fea_4_cross
#             fixed_fea_4_cross_fused = fixed_fea_4_cross

#         # 🌟 LEVEL 1 (1/2 尺度融合) 🌟
#         if moving_feats is not None and fixed_feats is not None:
#             # 1. 预测当前尺度（1/4）的流场
#             flow_level1 = self.reg_head_level1(x)
#             # 2. 上采样至 1/2 尺度，位移尺度乘以 2.0
#             flow_level1_upsampled = nn.functional.interpolate(
#                 flow_level1, scale_factor=2, mode='trilinear', align_corners=False
#             ) * 2.0
            
#             f4_fused = self.sam_fusion.fuse_level1(f4, moving_feats[0], fixed_feats[0], current_flow=flow_level1_upsampled)
#         else:
#             f4_fused = f4

#         # 4. 对应尺度逐步解码重构形变场
#         x = self.up1(x, moving_fea_8_cross_fused, fixed_fea_8_cross_fused)
#         x = self.up2(x, moving_fea_4_cross_fused, fixed_fea_4_cross_fused)
#         x = self.up3(x, f4_fused)
#         x = self.up(x)
#         outputs = self.reg_head(x)
        
#         return outputs








import torch.nn as nn
import torch
import Models.Conv3dReLU as Conv3dReLU
import Models.LWSA as LWSA
import Models.LWCA as LWCA
import Models.Decoder as Decoder
import utils.configs_TransMatch as configs

#  导入您的大特征融合外挂模块
try:
    from sam_fusion_module import SAMFeatureFusionModule
except ImportError:
    try:
        from Model.sam_fusion_module import SAMFeatureFusionModule
    except ImportError:
        from Models.sam_fusion_module import SAMFeatureFusionModule


class TransMatch(nn.Module):
    def __init__(self, args):
        super(TransMatch, self).__init__()

        self.avg_pool = nn.AvgPool3d(3, stride=2, padding=1)
        self.c1 = Conv3dReLU.Conv3dReLU(2, 48, 3, 1, use_batchnorm=False)
        self.c2 = Conv3dReLU.Conv3dReLU(2, 16, 3, 1, use_batchnorm=False)

        config2 = configs.get_TransMatch_LPBA40_config()
        self.moving_lwsa = LWSA.LWSA(config2)
        self.fixed_lwsa = LWSA.LWSA(config2)

        self.lwca1 = LWCA.LWCA(config2, dim_diy=96)
        self.lwca2 = LWCA.LWCA(config2, dim_diy=192)
        self.lwca3 = LWCA.LWCA(config2, dim_diy=384)
        self.lwca4 = LWCA.LWCA(config2, dim_diy=768)

        #  实例化自适应特征融合外挂模块
        # - enc_nf[0] = 48  (Level 1 对应 1/2 尺度 f4)
        # - enc_nf[1] = 96  (Level 2 对应 1/4 尺度 fea_4_cross)
        # - enc_nf[2] = 192 (Level 3 对应 1/8 尺度 fea_8_cross)
        self.sam_fusion = SAMFeatureFusionModule(enc_nf=[48, 96, 192], use_checkpoint=True)

        self.up0 = Decoder.DecoderBlock(768, 384, skip_channels=384, use_batchnorm=False)
        self.up1 = Decoder.DecoderBlock(384, 192, skip_channels=192, use_batchnorm=False)
        self.up2 = Decoder.DecoderBlock(192, 96, skip_channels=96, use_batchnorm=False)
        self.up3 = Decoder.DecoderBlock(96, 48, skip_channels=48, use_batchnorm=False)
        self.up4 = Decoder.DecoderBlock(48, 16, skip_channels=16, use_batchnorm=False)
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)

        self.reg_head = Decoder.RegistrationHead(
            in_channels=48,
            out_channels=3,
            kernel_size=3,
        )

    def forward(self, moving_Input, fixed_Input, moving_feats=None, fixed_feats=None):

        input_fusion = torch.cat((moving_Input, fixed_Input), dim=1)

        x_s1 = self.avg_pool(input_fusion)  # 用于concat AB后下采样1/2后的卷积的input

        f4 = self.c1(x_s1)  # 下采样后的卷积
        f5 = self.c2(input_fusion)  # 原始图像的卷积

        B, _, _, _, _ = moving_Input.shape  # Batch, channel, height, width, depth

        # 1. 提取自注意力特征
        moving_fea_4, moving_fea_8, moving_fea_16, moving_fea_32 = self.moving_lwsa(moving_Input)
        fixed_fea_4, fixed_fea_8, fixed_fea_16, fixed_fea_32 = self.fixed_lwsa(fixed_Input)

        # 2. 计算交叉注意力
        moving_fea_4_cross = self.lwca1(moving_fea_4, fixed_fea_4)
        moving_fea_8_cross = self.lwca2(moving_fea_8, fixed_fea_8)
        moving_fea_16_cross = self.lwca3(moving_fea_16, fixed_fea_16)
        moving_fea_32_cross = self.lwca4(moving_fea_32, fixed_fea_32)

        fixed_fea_4_cross = self.lwca1(fixed_fea_4, moving_fea_4)
        fixed_fea_8_cross = self.lwca2(fixed_fea_8, moving_fea_8)
        fixed_fea_16_cross = self.lwca3(fixed_fea_16, moving_fea_16)
        fixed_fea_32_cross = self.lwca4(fixed_fea_32, moving_fea_32)

        #  3. 核心特征融合机制（如果外部提供了预提取大特征，则进行融合）
        if moving_feats is not None and fixed_feats is not None:
            # 构建待融合的原生特征列表（注意 Renc[1], [2], [3] 的通道和尺度与外挂模块严格对应）
            Renc_moving = [None, f4, moving_fea_4_cross, moving_fea_8_cross]
            Renc_fixed = [None, f4, fixed_fea_4_cross, fixed_fea_8_cross]
            
            # 使用 unmodified SAMFeatureFusionModule 分别对两支进行语义融合
            fused_moving = self.sam_fusion(Renc_moving, moving_feats, fixed_feats)
            fused_fixed = self.sam_fusion(Renc_fixed, moving_feats, fixed_feats)
            
            # 提取融合后的特征并重新赋值
            f4_fused =  fused_fixed[1]  
            moving_fea_4_cross_fused = fused_moving[2]
            moving_fea_8_cross_fused = fused_moving[3]
            fixed_fea_4_cross_fused = fused_fixed[2]
            fixed_fea_8_cross_fused = fused_fixed[3]
        else:
            # 如果不传入大模型特征（如做 baseline 对比实验），自动回退到原有逻辑
            f4_fused = f4
            moving_fea_4_cross_fused = moving_fea_4_cross
            moving_fea_8_cross_fused = moving_fea_8_cross
            fixed_fea_4_cross_fused = fixed_fea_4_cross
            fixed_fea_8_cross_fused = fixed_fea_8_cross

        # 4. 解码重构形变场
        x = self.up0(moving_fea_32_cross, moving_fea_16_cross, fixed_fea_16_cross)
        x = self.up1(x, moving_fea_8_cross_fused, fixed_fea_8_cross_fused)
        x = self.up2(x, moving_fea_4_cross_fused, fixed_fea_4_cross_fused)
        x = self.up3(x, f4_fused)
        x = self.up(x)
        outputs = self.reg_head(x)

        return outputs