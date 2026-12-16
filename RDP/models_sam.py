#移动测融合
# -*- coding: utf-8 -*-
"""
models_sam.py (仅对 Moving 侧特征进行变形后融合版)
逻辑：
1. Fixed 侧：F4, F3, F2 保持原生 CNN 特征；
2. Moving 侧：M4 经过 flow 变形 -> warped；m_32 经过 flow 变形 -> warped_m32；
   在变形后融入大模型特征得到 warped_fused；
3. 在 dconv4 / cconv3 / cconv2 处拼接：[F_i, warped_fused, D_i]
"""

import torch
import torch.nn as nn
import torch.nn.functional as nnf
import numpy as np
from torch.distributions.normal import Normal

# 引入你的原装外挂融合模块
from sam_fusion_module import SAMFeatureFusionModule


class SpatialTransformer(nn.Module):
    def __init__(self, size, mode='bilinear'):
        super().__init__()
        self.mode = mode
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)
        self.register_buffer('grid', grid)

    def forward(self, src, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


class VecInt(nn.Module):
    def __init__(self, inshape, nsteps=7):
        super().__init__()
        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(inshape)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec


class ConvInsBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, alpha=0.1):
        super().__init__()
        self.main = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm = nn.InstanceNorm3d(out_channels)
        self.activation = nn.LeakyReLU(alpha)

    def forward(self, x):
        out = self.main(x)
        out = self.norm(out)
        out = self.activation(out)
        return out


class UpConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, alpha=0.1):
        super(UpConvBlock, self).__init__()
        self.upconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=1)
        self.actout = nn.Sequential(
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(alpha)
        )

    def forward(self, x):
        x = self.upconv(x)
        return self.actout(x)


class ResBlock(nn.Module):
    def __init__(self, channel, alpha=0.1):
        super(ResBlock, self).__init__()
        self.block = nn.Sequential(
            nn.InstanceNorm3d(channel),
            nn.LeakyReLU(alpha),
            nn.Conv3d(channel, channel, kernel_size=3, padding=1)
        )
        self.actout = nn.Sequential(
            nn.InstanceNorm3d(channel),
            nn.LeakyReLU(alpha),
        )

    def forward(self, x):
        out = self.block(x) + x
        return self.actout(out)


class Encoder(nn.Module):
    def __init__(self, in_channel=1, first_out_channel=16):
        super(Encoder, self).__init__()
        c = first_out_channel
        self.conv0 = ConvInsBlock(in_channel, c, 3, 1)

        self.conv1 = nn.Sequential(
            nn.Conv3d(c, 2*c, kernel_size=3, stride=2, padding=1),  # 80x96x80 (32ch)
            ResBlock(2*c)
        )

        self.conv2 = nn.Sequential(
            nn.Conv3d(2*c, 4*c, kernel_size=3, stride=2, padding=1), # 40x48x40 (64ch)
            ResBlock(4*c)
        )

        self.conv3 = nn.Sequential(
            nn.Conv3d(4*c, 8*c, kernel_size=3, stride=2, padding=1), # 20x24x20 (128ch)
            ResBlock(8*c)
        )

    def forward(self, x):
        out0 = self.conv0(x)     # 160x192x160 (16ch)
        out1 = self.conv1(out0)  # 80x96x80   (32ch)
        out2 = self.conv2(out1)  # 40x48x40   (64ch)
        out3 = self.conv3(out2)  # 20x24x20   (128ch)
        return [out0, out1, out2, out3]


class CConv(nn.Module):
    def __init__(self, channel):
        super(CConv, self).__init__()
        c = channel
        self.conv = nn.Sequential(
            ConvInsBlock(c, c, 3, 1),
            ConvInsBlock(c, c, 3, 1)
        )

    def forward(self, float_fm, fixed_fm, d_fm):
        concat_fm = torch.cat([float_fm, fixed_fm, d_fm], dim=1)
        x = self.conv(concat_fm)
        return x


class RDP(nn.Module):
    def __init__(self, inshape=(160, 192, 160), flow_multiplier=1., in_channel=1, channels=16, use_checkpoint=False):
        super(RDP, self).__init__()
        self.flow_multiplier = flow_multiplier
        self.channels = channels
        self.step = 7
        self.inshape = inshape

        c = self.channels
        self.encoder_moving = Encoder(in_channel=in_channel, first_out_channel=c)
        self.encoder_fixed = Encoder(in_channel=in_channel, first_out_channel=c)

        # 实例化你的外挂融合模块
        self.sam_fusion = SAMFeatureFusionModule(enc_nf=[2*c, 4*c, 8*c], use_checkpoint=use_checkpoint)

        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.upsample_trilin = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        self.warp = nn.ModuleList()
        self.diff = nn.ModuleList()
        for i in range(4):
            self.warp.append(SpatialTransformer([s // 2**i for s in inshape]))
            self.diff.append(VecInt([s // 2**i for s in inshape]))

        self.cconv_4 = nn.Sequential(
            ConvInsBlock(16 * c, 8 * c, 3, 1),
            ConvInsBlock(8 * c, 8 * c, 3, 1)
        )
        self.defconv4 = nn.Conv3d(8*c, 3, 3, 1, 1)
        self.defconv4.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv4.weight.shape))
        self.defconv4.bias = nn.Parameter(torch.zeros(self.defconv4.bias.shape))
        self.dconv4 = nn.Sequential(
            ConvInsBlock(3*8*c, 8*c),
            ConvInsBlock(8*c, 8*c)
        )

        self.upconv3 = UpConvBlock(8*c, 4*c, 4, 2)
        self.cconv_3 = CConv(3*4*c)

        self.defconv3 = nn.Conv3d(3*4*c, 3, 3, 1, 1)
        self.defconv3.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv3.weight.shape))
        self.defconv3.bias = nn.Parameter(torch.zeros(self.defconv3.bias.shape))
        self.dconv3 = ConvInsBlock(3 * 4 * c, 4 * c)

        self.upconv2 = UpConvBlock(3*4*c, 2*c, 4, 2)
        self.cconv_2 = CConv(3*2*c)

        self.defconv2 = nn.Conv3d(3*2*c, 3, 3, 1, 1)
        self.defconv2.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv2.weight.shape))
        self.defconv2.bias = nn.Parameter(torch.zeros(self.defconv2.bias.shape))
        self.dconv2 = ConvInsBlock(3 * 2 * c, 2 * c)

        self.upconv1 = UpConvBlock(3*2*c, c, 4, 2)
        self.cconv_1 = CConv(3*c)

        self.defconv1 = nn.Conv3d(3*c, 3, 3, 1, 1)
        self.defconv1.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv1.weight.shape))
        self.defconv1.bias = nn.Parameter(torch.zeros(self.defconv1.bias.shape))

    def forward(self, moving, fixed, moving_feats=None, fixed_feats=None):
        # 1. 基础 Encoder 提特征
        M1, M2, M3, M4 = self.encoder_moving(moving)
        F1, F2, F3, F4 = self.encoder_fixed(fixed)

        m_128, m_64, m_32 = moving_feats if moving_feats is not None else (None, None, None)
        f_128, f_64, f_32 = fixed_feats if fixed_feats is not None else (None, None, None)

        # =====================================================================
        # Scale 3 (1/8 尺度, 20x24x20)
        # =====================================================================
        C4 = torch.cat([F4, M4], dim=1)
        C4 = self.cconv_4(C4)
        flow = self.defconv4(C4)
        flow = self.diff[3](flow) # 得到初始流场 flow
        
        # 1. M4 被 flow 变形得到 warped
        warped = self.warp[3](M4, flow)
        
        # 🌟 2. 仅对 Moving 侧进行大模型融合：
        if m_32 is not None and f_32 is not None:
            f_32_adapted = self.sam_fusion.adapter_32(f_32)
            m_32_adapted = self.sam_fusion.adapter_32(m_32)
            warped_m32   = self.warp[3](m_32_adapted, flow) # 用 flow 变形 Moving SAM 特征
            
            # 将大模型特征仅融进移动侧的 warped 特征图！
            warped_fused = self.sam_fusion.fuse_forward(
                warped, warped_m32, f_32_adapted,
                self.sam_fusion.se_sam_3, self.sam_fusion.proj_3,
                self.sam_fusion.norm_sam_3, self.sam_fusion.spatial_gate_3,
                self.sam_fusion.global_weight_3, self.sam_fusion.fusion_3
            )
        else:
            warped_fused = warped

        # 🌟 F4 保持原生特征，拼接并在 dconv4 处精准计算残差！
        C4 = self.dconv4(torch.cat([F4, warped_fused, C4], dim=1))
        v = self.defconv4(C4)
        w = self.diff[3](v)

        # =====================================================================
        # Scale 2 (1/4 尺度, 40x48x40)
        # =====================================================================
        D3 = self.upconv3(C4)
        flow = self.upsample_trilin(2*(self.warp[3](flow, w)+w))
        warped = self.warp[2](M3, flow)
        C3 = self.cconv_3(F3, warped, D3)
        v = self.defconv3(C3)
        w = self.diff[2](v)
        flow = self.warp[2](flow, w)+w

        # M3 被更新后的 flow 再次变形
        warped = self.warp[2](M3, flow)
        
        # 🌟 仅对 Moving 侧进行融合！
        if m_64 is not None and f_64 is not None:
            f_64_adapted = self.sam_fusion.adapter_64(f_64)
            m_64_adapted = self.sam_fusion.adapter_64(m_64)
            warped_m64   = self.warp[2](m_64_adapted, flow)
            
            warped_fused = self.sam_fusion.fuse_forward(
                warped, warped_m64, f_64_adapted,
                self.sam_fusion.se_sam_2, self.sam_fusion.proj_2,
                self.sam_fusion.norm_sam_2, self.sam_fusion.spatial_gate_2,
                self.sam_fusion.global_weight_2, self.sam_fusion.fusion_2
            )
        else:
            warped_fused = warped

        D3 = self.dconv3(C3)
        C3 = self.cconv_3(F3, warped_fused, D3)
        v = self.defconv3(C3)
        w = self.diff[2](v)

        # =====================================================================
        # Scale 1 (1/2 尺度, 80x96x80)
        # =====================================================================
        D2 = self.upconv2(C3)
        flow = self.upsample_trilin(2*(self.warp[2](flow, w)+w))

        warped = self.warp[1](M2, flow)
        C2 = self.cconv_2(F2, warped, D2)
        v = self.defconv2(C2)
        w = self.diff[1](v)
        flow = self.warp[1](flow, w)+w

        warped = self.warp[1](M2, flow)
        D2 = self.dconv2(C2)
        C2 = self.cconv_2(F2, warped, D2)
        v = self.defconv2(C2)
        w = self.diff[1](v)

        flow = self.warp[1](flow, w)+w

        # M2 被更新后的 flow 再次变形
        warped = self.warp[1](M2, flow)
        
        # 🌟 仅对 Moving 侧进行融合！
        if m_128 is not None and f_128 is not None:
            f_128_adapted = self.sam_fusion.adapter_128(f_128)
            m_128_adapted = self.sam_fusion.adapter_128(m_128)
            warped_m128   = self.warp[1](m_128_adapted, flow)
            
            warped_fused = self.sam_fusion.fuse_forward(
                warped, warped_m128, f_128_adapted,
                self.sam_fusion.se_sam_1, self.sam_fusion.proj_1,
                self.sam_fusion.norm_sam_1, self.sam_fusion.spatial_gate_1,
                self.sam_fusion.global_weight_1, self.sam_fusion.fusion_1
            )
        else:
            warped_fused = warped

        D2 = self.dconv2(C2)
        C2 = self.cconv_2(F2, warped_fused, D2)
        v = self.defconv2(C2)
        w = self.diff[1](v)

        # =====================================================================
        # Scale 0 (1/1 尺度, 160x192x160)
        # =====================================================================
        D1 = self.upconv1(C2)
        flow = self.upsample_trilin(2*(self.warp[1](flow, w)+w))

        warped = self.warp[0](M1, flow)
        C1 = self.cconv_1(F1, warped, D1)
        v = self.defconv1(C1)
        w = self.diff[0](v)
        flow = self.warp[0](flow, w)+w

        y_moved = self.warp[0](moving, flow)

        return flow, y_moved





# # -*- coding: utf-8 -*-
# """
# models_sam.py
# 将 SAMFeatureFusionModule 无损融入 RDP 网络的主架构文件
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as nnf
# import numpy as np
# from torch.distributions.normal import Normal

# # 🌟 引入你原封不动的融合模块文件
# from sam_fusion_module import SAMFeatureFusionModule


# class SpatialTransformer(nn.Module):
#     """
#     N-D Spatial Transformer
#     """
#     def __init__(self, size, mode='bilinear'):
#         super().__init__()
#         self.mode = mode
#         vectors = [torch.arange(0, s) for s in size]
#         grids = torch.meshgrid(vectors, indexing='ij')
#         grid = torch.stack(grids)
#         grid = torch.unsqueeze(grid, 0)
#         grid = grid.type(torch.FloatTensor)
#         self.register_buffer('grid', grid)

#     def forward(self, src, flow):
#         new_locs = self.grid + flow
#         shape = flow.shape[2:]

#         for i in range(len(shape)):
#             new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

#         if len(shape) == 2:
#             new_locs = new_locs.permute(0, 2, 3, 1)
#             new_locs = new_locs[..., [1, 0]]
#         elif len(shape) == 3:
#             new_locs = new_locs.permute(0, 2, 3, 4, 1)
#             new_locs = new_locs[..., [2, 1, 0]]

#         return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


# class VecInt(nn.Module):
#     """
#     Integrates a vector field via scaling and squaring.
#     """
#     def __init__(self, inshape, nsteps=7):
#         super().__init__()
#         assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
#         self.nsteps = nsteps
#         self.scale = 1.0 / (2 ** self.nsteps)
#         self.transformer = SpatialTransformer(inshape)

#     def forward(self, vec):
#         vec = vec * self.scale
#         for _ in range(self.nsteps):
#             vec = vec + self.transformer(vec, vec)
#         return vec


# class ConvInsBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, alpha=0.1):
#         super().__init__()
#         self.main = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
#         self.norm = nn.InstanceNorm3d(out_channels)
#         self.activation = nn.LeakyReLU(alpha)

#     def forward(self, x):
#         out = self.main(x)
#         out = self.norm(out)
#         out = self.activation(out)
#         return out


# class UpConvBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, alpha=0.1):
#         super(UpConvBlock, self).__init__()
#         self.upconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=1)
#         self.actout = nn.Sequential(
#             nn.InstanceNorm3d(out_channels),
#             nn.LeakyReLU(alpha)
#         )

#     def forward(self, x):
#         x = self.upconv(x)
#         return self.actout(x)


# class ResBlock(nn.Module):
#     def __init__(self, channel, alpha=0.1):
#         super(ResBlock, self).__init__()
#         self.block = nn.Sequential(
#             nn.InstanceNorm3d(channel),
#             nn.LeakyReLU(alpha),
#             nn.Conv3d(channel, channel, kernel_size=3, padding=1)
#         )
#         self.actout = nn.Sequential(
#             nn.InstanceNorm3d(channel),
#             nn.LeakyReLU(alpha),
#         )

#     def forward(self, x):
#         out = self.block(x) + x
#         return self.actout(out)


# class Encoder(nn.Module):
#     def __init__(self, in_channel=1, first_out_channel=16):
#         super(Encoder, self).__init__()
#         c = first_out_channel
#         self.conv0 = ConvInsBlock(in_channel, c, 3, 1)

#         self.conv1 = nn.Sequential(
#             nn.Conv3d(c, 2*c, kernel_size=3, stride=2, padding=1),  # 80x96x80 (32ch)
#             ResBlock(2*c)
#         )

#         self.conv2 = nn.Sequential(
#             nn.Conv3d(2*c, 4*c, kernel_size=3, stride=2, padding=1), # 40x48x40 (64ch)
#             ResBlock(4*c)
#         )

#         self.conv3 = nn.Sequential(
#             nn.Conv3d(4*c, 8*c, kernel_size=3, stride=2, padding=1), # 20x24x20 (128ch)
#             ResBlock(8*c)
#         )

#     def forward(self, x):
#         out0 = self.conv0(x)     # 160x192x160 (16ch)
#         out1 = self.conv1(out0)  # 80x96x80   (32ch)
#         out2 = self.conv2(out1)  # 40x48x40   (64ch)
#         out3 = self.conv3(out2)  # 20x24x20   (128ch)
#         return [out0, out1, out2, out3]


# class CConv(nn.Module):
#     def __init__(self, channel):
#         super(CConv, self).__init__()
#         c = channel
#         self.conv = nn.Sequential(
#             ConvInsBlock(c, c, 3, 1),
#             ConvInsBlock(c, c, 3, 1)
#         )

#     def forward(self, float_fm, fixed_fm, d_fm):
#         concat_fm = torch.cat([float_fm, fixed_fm, d_fm], dim=1)
#         x = self.conv(concat_fm)
#         return x


# class RDP(nn.Module):
#     def __init__(self, inshape=(160, 192, 160), flow_multiplier=1., in_channel=1, channels=16, use_checkpoint=False):
#         super(RDP, self).__init__()
#         self.flow_multiplier = flow_multiplier
#         self.channels = channels
#         self.step = 7
#         self.inshape = inshape

#         c = self.channels
#         self.encoder_moving = Encoder(in_channel=in_channel, first_out_channel=c)
#         self.encoder_fixed = Encoder(in_channel=in_channel, first_out_channel=c)

#         # 🌟 实例化你的外挂融合模块，enc_nf 对齐 [2*c, 4*c, 8*c] 即 [32, 64, 128]
#         self.sam_fusion = SAMFeatureFusionModule(enc_nf=[2*c, 4*c, 8*c], use_checkpoint=use_checkpoint)

#         self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
#         self.upsample_trilin = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

#         self.warp = nn.ModuleList()
#         self.diff = nn.ModuleList()
#         for i in range(4):
#             self.warp.append(SpatialTransformer([s // 2**i for s in inshape]))
#             self.diff.append(VecInt([s // 2**i for s in inshape]))

#         # bottleNeck
#         self.cconv_4 = nn.Sequential(
#             ConvInsBlock(16 * c, 8 * c, 3, 1),
#             ConvInsBlock(8 * c, 8 * c, 3, 1)
#         )
#         self.defconv4 = nn.Conv3d(8*c, 3, 3, 1, 1)
#         self.defconv4.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv4.weight.shape))
#         self.defconv4.bias = nn.Parameter(torch.zeros(self.defconv4.bias.shape))
#         self.dconv4 = nn.Sequential(
#             ConvInsBlock(3*8*c, 8*c),
#             ConvInsBlock(8*c, 8*c)
#         )

#         self.upconv3 = UpConvBlock(8*c, 4*c, 4, 2)
#         self.cconv_3 = CConv(3*4*c)

#         self.defconv3 = nn.Conv3d(3*4*c, 3, 3, 1, 1)
#         self.defconv3.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv3.weight.shape))
#         self.defconv3.bias = nn.Parameter(torch.zeros(self.defconv3.bias.shape))
#         self.dconv3 = ConvInsBlock(3 * 4 * c, 4 * c)

#         self.upconv2 = UpConvBlock(3*4*c, 2*c, 4, 2)
#         self.cconv_2 = CConv(3*2*c)

#         self.defconv2 = nn.Conv3d(3*2*c, 3, 3, 1, 1)
#         self.defconv2.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv2.weight.shape))
#         self.defconv2.bias = nn.Parameter(torch.zeros(self.defconv2.bias.shape))
#         self.dconv2 = ConvInsBlock(3 * 2 * c, 2 * c)

#         self.upconv1 = UpConvBlock(3*2*c, c, 4, 2)
#         self.cconv_1 = CConv(3*c)

#         self.defconv1 = nn.Conv3d(3*c, 3, 3, 1, 1)
#         self.defconv1.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv1.weight.shape))
#         self.defconv1.bias = nn.Parameter(torch.zeros(self.defconv1.bias.shape))

#     def forward(self, moving, fixed, moving_feats=None, fixed_feats=None):
#         # 1. 编码器提特征
#         M1, M2, M3, M4 = self.encoder_moving(moving)
#         F1, F2, F3, F4 = self.encoder_fixed(fixed)

#         # 2. 特征融合接入点：调用你的 sam_fusion 模块，将大模型特征融合进 F2, F3, F4
#         if moving_feats is not None and fixed_feats is not None:
#             Renc = [None, F2, F3, F4]
#             fused_Renc = self.sam_fusion(Renc, moving_feats, fixed_feats)
#             F2 = fused_Renc[1]
#             F3 = fused_Renc[2]
#             F4 = fused_Renc[3]

#         # 3. 后续原生 RDP 配准解码流程（完全保持不变）
#         # first dec layer
#         C4 = torch.cat([F4, M4], dim=1)
#         C4 = self.cconv_4(C4)
#         flow = self.defconv4(C4)
#         flow = self.diff[3](flow)
#         warped = self.warp[3](M4, flow)
#         C4 = self.dconv4(torch.cat([F4, warped, C4], dim=1))
#         v = self.defconv4(C4)
#         w = self.diff[3](v)

#         D3 = self.upconv3(C4)
#         flow = self.upsample_trilin(2*(self.warp[3](flow, w)+w))
#         warped = self.warp[2](M3, flow)
#         C3 = self.cconv_3(F3, warped, D3)
#         v = self.defconv3(C3)
#         w = self.diff[2](v)
#         flow = self.warp[2](flow, w)+w
#         warped = self.warp[2](M3, flow)
#         D3 = self.dconv3(C3)
#         C3 = self.cconv_3(F3, warped, D3)
#         v = self.defconv3(C3)
#         w = self.diff[2](v)

#         D2 = self.upconv2(C3)
#         flow = self.upsample_trilin(2*(self.warp[2](flow, w)+w))
#         warped = self.warp[1](M2, flow)
#         C2 = self.cconv_2(F2, warped, D2)
#         v = self.defconv2(C2)
#         w = self.diff[1](v)
#         flow = self.warp[1](flow, w)+w
#         warped = self.warp[1](M2, flow)
#         D2 = self.dconv2(C2)
#         C2 = self.cconv_2(F2, warped, D2)
#         v = self.defconv2(C2)
#         w = self.diff[1](v)
#         flow = self.warp[1](flow, w)+w
#         warped = self.warp[1](M2, flow)
#         D2 = self.dconv2(C2)
#         C2 = self.cconv_2(F2, warped, D2)
#         v = self.defconv2(C2)
#         w = self.diff[1](v)

#         D1 = self.upconv1(C2)
#         flow = self.upsample_trilin(2*(self.warp[1](flow, w)+w))
#         warped = self.warp[0](M1, flow)
#         C1 = self.cconv_1(F1, warped, D1)
#         v = self.defconv1(C1)
#         w = self.diff[0](v)
#         flow = self.warp[0](flow, w)+w

#         y_moved = self.warp[0](moving, flow)

#         return flow, y_moved




# # -*- coding: utf-8 -*-
# """
# models_sam.py (Decoder 内部 Flow 变形对齐融合版)
# 1. 用网络预测的 flow 先把 Moving SAM 特征 Warp 变形；
# 2. 在 Decoder 的 C4 = self.dconv4(torch.cat([F4_fused, warped, C4], dim=1)) 位置精准完成融合。
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as nnf
# import numpy as np
# from torch.distributions.normal import Normal

# # 引入你的原装外挂融合模块
# from sam_fusion_module import SAMFeatureFusionModule


# class SpatialTransformer(nn.Module):
#     def __init__(self, size, mode='bilinear'):
#         super().__init__()
#         self.mode = mode
#         vectors = [torch.arange(0, s) for s in size]
#         grids = torch.meshgrid(vectors, indexing='ij')
#         grid = torch.stack(grids)
#         grid = torch.unsqueeze(grid, 0)
#         grid = grid.type(torch.FloatTensor)
#         self.register_buffer('grid', grid)

#     def forward(self, src, flow):
#         new_locs = self.grid + flow
#         shape = flow.shape[2:]

#         for i in range(len(shape)):
#             new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

#         if len(shape) == 2:
#             new_locs = new_locs.permute(0, 2, 3, 1)
#             new_locs = new_locs[..., [1, 0]]
#         elif len(shape) == 3:
#             new_locs = new_locs.permute(0, 2, 3, 4, 1)
#             new_locs = new_locs[..., [2, 1, 0]]

#         return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)


# class VecInt(nn.Module):
#     def __init__(self, inshape, nsteps=7):
#         super().__init__()
#         assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
#         self.nsteps = nsteps
#         self.scale = 1.0 / (2 ** self.nsteps)
#         self.transformer = SpatialTransformer(inshape)

#     def forward(self, vec):
#         vec = vec * self.scale
#         for _ in range(self.nsteps):
#             vec = vec + self.transformer(vec, vec)
#         return vec


# class ConvInsBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, alpha=0.1):
#         super().__init__()
#         self.main = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
#         self.norm = nn.InstanceNorm3d(out_channels)
#         self.activation = nn.LeakyReLU(alpha)

#     def forward(self, x):
#         out = self.main(x)
#         out = self.norm(out)
#         out = self.activation(out)
#         return out


# class UpConvBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=4, stride=2, alpha=0.1):
#         super(UpConvBlock, self).__init__()
#         self.upconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=1)
#         self.actout = nn.Sequential(
#             nn.InstanceNorm3d(out_channels),
#             nn.LeakyReLU(alpha)
#         )

#     def forward(self, x):
#         x = self.upconv(x)
#         return self.actout(x)


# class ResBlock(nn.Module):
#     def __init__(self, channel, alpha=0.1):
#         super(ResBlock, self).__init__()
#         self.block = nn.Sequential(
#             nn.InstanceNorm3d(channel),
#             nn.LeakyReLU(alpha),
#             nn.Conv3d(channel, channel, kernel_size=3, padding=1)
#         )
#         self.actout = nn.Sequential(
#             nn.InstanceNorm3d(channel),
#             nn.LeakyReLU(alpha),
#         )

#     def forward(self, x):
#         out = self.block(x) + x
#         return self.actout(out)


# class Encoder(nn.Module):
#     def __init__(self, in_channel=1, first_out_channel=16):
#         super(Encoder, self).__init__()
#         c = first_out_channel
#         self.conv0 = ConvInsBlock(in_channel, c, 3, 1)

#         self.conv1 = nn.Sequential(
#             nn.Conv3d(c, 2*c, kernel_size=3, stride=2, padding=1),  # 80x96x80 (32ch)
#             ResBlock(2*c)
#         )

#         self.conv2 = nn.Sequential(
#             nn.Conv3d(2*c, 4*c, kernel_size=3, stride=2, padding=1), # 40x48x40 (64ch)
#             ResBlock(4*c)
#         )

#         self.conv3 = nn.Sequential(
#             nn.Conv3d(4*c, 8*c, kernel_size=3, stride=2, padding=1), # 20x24x20 (128ch)
#             ResBlock(8*c)
#         )

#     def forward(self, x):
#         out0 = self.conv0(x)     # 160x192x160 (16ch)
#         out1 = self.conv1(out0)  # 80x96x80   (32ch)
#         out2 = self.conv2(out1)  # 40x48x40   (64ch)
#         out3 = self.conv3(out2)  # 20x24x20   (128ch)
#         return [out0, out1, out2, out3]


# class CConv(nn.Module):
#     def __init__(self, channel):
#         super(CConv, self).__init__()
#         c = channel
#         self.conv = nn.Sequential(
#             ConvInsBlock(c, c, 3, 1),
#             ConvInsBlock(c, c, 3, 1)
#         )

#     def forward(self, float_fm, fixed_fm, d_fm):
#         concat_fm = torch.cat([float_fm, fixed_fm, d_fm], dim=1)
#         x = self.conv(concat_fm)
#         return x


# class RDP(nn.Module):
#     def __init__(self, inshape=(160, 192, 160), flow_multiplier=1., in_channel=1, channels=16, use_checkpoint=False):
#         super(RDP, self).__init__()
#         self.flow_multiplier = flow_multiplier
#         self.channels = channels
#         self.step = 7
#         self.inshape = inshape

#         c = self.channels
#         self.encoder_moving = Encoder(in_channel=in_channel, first_out_channel=c)
#         self.encoder_fixed = Encoder(in_channel=in_channel, first_out_channel=c)

#         # 实例化你的外挂融合模块
#         self.sam_fusion = SAMFeatureFusionModule(enc_nf=[2*c, 4*c, 8*c], use_checkpoint=use_checkpoint)

#         self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
#         self.upsample_trilin = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

#         self.warp = nn.ModuleList()
#         self.diff = nn.ModuleList()
#         for i in range(4):
#             self.warp.append(SpatialTransformer([s // 2**i for s in inshape]))
#             self.diff.append(VecInt([s // 2**i for s in inshape]))

#         self.cconv_4 = nn.Sequential(
#             ConvInsBlock(16 * c, 8 * c, 3, 1),
#             ConvInsBlock(8 * c, 8 * c, 3, 1)
#         )
#         self.defconv4 = nn.Conv3d(8*c, 3, 3, 1, 1)
#         self.defconv4.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv4.weight.shape))
#         self.defconv4.bias = nn.Parameter(torch.zeros(self.defconv4.bias.shape))
#         self.dconv4 = nn.Sequential(
#             ConvInsBlock(3*8*c, 8*c),
#             ConvInsBlock(8*c, 8*c)
#         )

#         self.upconv3 = UpConvBlock(8*c, 4*c, 4, 2)
#         self.cconv_3 = CConv(3*4*c)

#         self.defconv3 = nn.Conv3d(3*4*c, 3, 3, 1, 1)
#         self.defconv3.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv3.weight.shape))
#         self.defconv3.bias = nn.Parameter(torch.zeros(self.defconv3.bias.shape))
#         self.dconv3 = ConvInsBlock(3 * 4 * c, 4 * c)

#         self.upconv2 = UpConvBlock(3*4*c, 2*c, 4, 2)
#         self.cconv_2 = CConv(3*2*c)

#         self.defconv2 = nn.Conv3d(3*2*c, 3, 3, 1, 1)
#         self.defconv2.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv2.weight.shape))
#         self.defconv2.bias = nn.Parameter(torch.zeros(self.defconv2.bias.shape))
#         self.dconv2 = ConvInsBlock(3 * 2 * c, 2 * c)

#         self.upconv1 = UpConvBlock(3*2*c, c, 4, 2)
#         self.cconv_1 = CConv(3*c)

#         self.defconv1 = nn.Conv3d(3*c, 3, 3, 1, 1)
#         self.defconv1.weight = nn.Parameter(Normal(0, 1e-5).sample(self.defconv1.weight.shape))
#         self.defconv1.bias = nn.Parameter(torch.zeros(self.defconv1.bias.shape))

#     # 🌟【核心辅助函数】：用当前预测出的 flow 对 Moving SAM 特征进行 Warp 变形对齐，并调用你的 fuse_forward 进行融合
#     def fuse_decoder_sam(self, R_i, raw_m_feat, raw_f_feat, level, flow):
#         fusion_mod = self.sam_fusion
        
#         if level == 3:   # Scale 1/8 (20x24x20)
#             adapter = fusion_mod.adapter_32
#             warp_layer = self.warp[3]
#             se_sam = fusion_mod.se_sam_3
#             proj = fusion_mod.proj_3
#             norm_sam = fusion_mod.norm_sam_3
#             sgate = fusion_mod.spatial_gate_3
#             gweight = fusion_mod.global_weight_3
#             fblock = fusion_mod.fusion_3
#         elif level == 2: # Scale 1/4 (40x48x40)
#             adapter = fusion_mod.adapter_64
#             warp_layer = self.warp[2]
#             se_sam = fusion_mod.se_sam_2
#             proj = fusion_mod.proj_2
#             norm_sam = fusion_mod.norm_sam_2
#             sgate = fusion_mod.spatial_gate_2
#             gweight = fusion_mod.global_weight_2
#             fblock = fusion_mod.fusion_2
#         elif level == 1: # Scale 1/2 (80x96x80)
#             adapter = fusion_mod.adapter_128
#             warp_layer = self.warp[1]
#             se_sam = fusion_mod.se_sam_1
#             proj = fusion_mod.proj_1
#             norm_sam = fusion_mod.norm_sam_1
#             sgate = fusion_mod.spatial_gate_1
#             gweight = fusion_mod.global_weight_1
#             fblock = fusion_mod.fusion_1

#         # 1. Adapter 通道变换降维
#         m_adapted = adapter(raw_m_feat)
#         f_adapted = adapter(raw_f_feat)
        
#         # 2. 🌟 关键点：用网络预测的 flow 把 Moving 的 SAM 特征重采样 Warp 变形，对齐到与 Fixed 相同的物理空间！
#         warped_m_sam = warp_layer(m_adapted, flow)
        
#         # 3. 完美调用你的原装 fuse_forward 进行特征融合
#         fused_R = fusion_mod.fuse_forward(
#             R_i, warped_m_sam, f_adapted,
#             se_sam, proj, norm_sam, sgate, gweight, fblock
#         )
#         return fused_R

#     def forward(self, moving, fixed, moving_feats=None, fixed_feats=None):
#         # 1. 基础 Encoder 提特征
#         M1, M2, M3, M4 = self.encoder_moving(moving)
#         F1, F2, F3, F4 = self.encoder_fixed(fixed)

#         m_128, m_64, m_32 = moving_feats if moving_feats is not None else (None, None, None)
#         f_128, f_64, f_32 = fixed_feats if fixed_feats is not None else (None, None, None)

#         # =====================================================================
#         # Scale 3 (1/8 尺度, 20x24x20)
#         # =====================================================================
#         C4 = torch.cat([F4, M4], dim=1)
#         C4 = self.cconv_4(C4)
#         flow = self.defconv4(C4)
#         flow = self.diff[3](flow) # 得到初始形变场 flow
        
#         # 用 flow 变形 M4
#         warped = self.warp[3](M4, flow)
        
#         # 🌟🌟🌟【在你要求的 C4 = self.dconv4(...) 位置进行大模型特征变形融合】🌟🌟🌟
#         if m_32 is not None and f_32 is not None:
#             F4_fused = self.fuse_decoder_sam(F4, m_32, f_32, level=3, flow=flow)
#         else:
#             F4_fused = F4

#         # 精准拼接并计算残差位移
#         C4 = self.dconv4(torch.cat([F4_fused, warped, C4], dim=1))
#         v = self.defconv4(C4)
#         w = self.diff[3](v)

#         # =====================================================================
#         # Scale 2 (1/4 尺度, 40x48x40)
#         # =====================================================================
#         D3 = self.upconv3(C4)
#         flow = self.upsample_trilin(2*(self.warp[3](flow, w)+w))
        
#         warped = self.warp[2](M3, flow)
#         C3 = self.cconv_3(F3, warped, D3)
#         v = self.defconv3(C3)
#         w = self.diff[2](v)
#         flow = self.warp[2](flow, w)+w

#         # 用更新后的 flow 再次变形 M3
#         warped = self.warp[2](M3, flow)
        
#         # 🌟🌟🌟【在 dconv3 / C3 拼接位置进行大模型特征变形融合】🌟🌟🌟
#         if m_64 is not None and f_64 is not None:
#             F3_fused = self.fuse_decoder_sam(F3, m_64, f_64, level=2, flow=flow)
#         else:
#             F3_fused = F3

#         D3 = self.dconv3(C3)
#         C3 = self.cconv_3(F3_fused, warped, D3)
#         v = self.defconv3(C3)
#         w = self.diff[2](v)

#         # =====================================================================
#         # Scale 1 (1/2 尺度, 80x96x80)
#         # =====================================================================
#         D2 = self.upconv2(C3)
#         flow = self.upsample_trilin(2*(self.warp[2](flow, w)+w))

#         warped = self.warp[1](M2, flow)
#         C2 = self.cconv_2(F2, warped, D2)
#         v = self.defconv2(C2)
#         w = self.diff[1](v)
#         flow = self.warp[1](flow, w)+w

#         warped = self.warp[1](M2, flow)
#         D2 = self.dconv2(C2)
#         C2 = self.cconv_2(F2, warped, D2)
#         v = self.defconv2(C2)
#         w = self.diff[1](v)

#         flow = self.warp[1](flow, w)+w

#         # 用更新后的 flow 变形 M2
#         warped = self.warp[1](M2, flow)
        
#         # 🌟🌟🌟【在 dconv2 / C2 拼接位置进行大模型特征变形融合】🌟🌟🌟
#         if m_128 is not None and f_128 is not None:
#             F2_fused = self.fuse_decoder_sam(F2, m_128, f_128, level=1, flow=flow)
#         else:
#             F2_fused = F2

#         D2 = self.dconv2(C2)
#         C2 = self.cconv_2(F2_fused, warped, D2)
#         v = self.defconv2(C2)
#         w = self.diff[1](v)

#         # =====================================================================
#         # Scale 0 (1/1 尺度, 160x192x160)
#         # =====================================================================
#         D1 = self.upconv1(C2)
#         flow = self.upsample_trilin(2*(self.warp[1](flow, w)+w))

#         warped = self.warp[0](M1, flow)
#         C1 = self.cconv_1(F1, warped, D1)
#         v = self.defconv1(C1)
#         w = self.diff[0](v)
#         flow = self.warp[0](flow, w)+w

#         y_moved = self.warp[0](moving, flow)

#         return flow, y_moved