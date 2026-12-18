# 配准+分割。  
# 对于两条分支解码器，不单单返回一个分割结果，同时把每一层的特征返回，在配准解码的时候加到里边
# 在配准解码过程中设计一个特征融合模块
# 特征融合模块不改变通道数，模块后使用卷积模块改变通道数
# 特征融合模块： 将5个特征分为S,R,Fuse三类，为这三个分别算一个global权重。然后三个特征分别乘各自的权重进行融合得到initial
# 对initial ， 再计算一下local权重，这个之前是使用的空间注意力。92.23%.  现在可以对initial再去计算一下高低频信息。

import sys
import math
import numpy as np
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as nnf
import torch.utils.checkpoint as checkpoint
from torch.distributions.normal import Normal
from einops.layers.torch import Rearrange
import TransMatch_LPBA40_config as configs
import Networks.LWCA as LWCA
# network
import torch
import torch.nn as nn
import torch.nn.functional as F

class MedSAM2Adapter(nn.Module):
    def __init__(self, in_ch, out_ch=64, reduction=8, use_checkpoint=True):
        super(MedSAM2Adapter, self).__init__()
        self.use_checkpoint = use_checkpoint
        self.pre_norm = nn.InstanceNorm3d(in_ch)
        self.se = SEBlock3D(out_ch, reduction=reduction)
        self.project = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.depth_smooth = nn.Conv3d(
            out_ch, out_ch, kernel_size=(3, 1, 1),
            padding=(1, 0, 0), groups=out_ch, bias=False
        )
        # 4. 可选：插值后的细化层 (如果显存允许)
        # self.refine = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)

    def Adapter_forward(self, x, target_size):
        B, D, K, C, H, W = x.shape
        x = x.float().reshape(B, D, K * C, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        # print(f"Mean: {x.mean().item():.4f}, Std: {x.std().item():.4f}")
        # print(f"Min: {x.min().item():.4f}, Max: {x.max().item():.4f}")
        x = self.pre_norm(x)
        x = self.project(x)
        x = self.se(x)
        x = self.depth_smooth(x)
        x = F.interpolate(x, size=target_size, mode='trilinear', align_corners=True)
        # print(f"Mean: {x.mean().item():.4f}, Std: {x.std().item():.4f}")
        # print(f"Min: {x.min().item():.4f}, Max: {x.max().item():.4f}")
        # 如果需要修复插值后的模糊，可以在这里加一个 refine
        # x = self.refine(x)
        return x

    def forward(self, x, target_size):
        if x.dim() == 5:
            x = x.unsqueeze(0)
        if self.use_checkpoint and x.requires_grad:
            return checkpoint.checkpoint(self.Adapter_forward, x, target_size, use_reentrant=False)
        else:
            return self.Adapter_forward(x, target_size)

class Net(nn.Module):
    def __init__(self, in_channels=1, enc_channels=8, for_train=False, use_checkpoint=True):
        super().__init__()
        self.Encoder = encoder(in_channels, enc_channels, use_checkpoint)
        
        # --- 在 class Net 的 __init__ 中 ---
        # 1. 给 att4 (20尺度) 用：输入 768 -> 吐出 64 (channel_num*8)
        self.adapter_20 = MedSAM2Adapter(768, 64, use_checkpoint) 

        # 2. 给 att3 (40尺度) 用：输入 768 (强力支持) -> 吐出 32 (channel_num*4)
        self.adapter_40 = MedSAM2Adapter(768, 32, use_checkpoint) 

        # 3. 给 att2 (80尺度) 用：输入 192 (中间层) -> 吐出 32 (channel_num*4)
        self.adapter_80 = MedSAM2Adapter(192, 32, use_checkpoint) 

        # 4. 给 att1 (160尺度) 用：输入 96 (浅层) -> 吐出 16 (channel_num*2)
        self.adapter_160 = MedSAM2Adapter(96, 16, use_checkpoint)
        
        self.Reg_Decoder = Registration_decoder(in_channels, enc_channels, use_checkpoint)
        self.for_train = for_train
        if self.for_train:
            self.STN = SpatialTransformer_block(mode='bilinear')

    def forward(self, moving, fixed, feat_m_raw, feat_f_raw):
        # 1. Encoder 提取图像特征 (R类)
        f_enc = self.Encoder(fixed)
        m_enc = self.Encoder(moving)

        # 生成四个尺度的 SAM 特征对
        # Fixed 图像的 SAM 特征提取
        sf20 = self.adapter_20(feat_f_raw[0], f_enc[3].shape[2:]) # 64ch
        sf40 = self.adapter_40(feat_f_raw[0], f_enc[2].shape[2:]) # 32ch
        sf80 = self.adapter_80(feat_f_raw[1], f_enc[1].shape[2:]) # 32ch
        sf160 = self.adapter_160(feat_f_raw[2], f_enc[0].shape[2:]) # 16ch
        # Moving 图像的 SAM 特征提取
        # 1. 20 尺度：用 adapter_20，吐出 64 通道
        sm20 = self.adapter_20(feat_m_raw[0], m_enc[3].shape[2:]) 
        # 2. 40 尺度：用 adapter_40，吐出 32 通道
        sm40 = self.adapter_40(feat_m_raw[0], m_enc[2].shape[2:]) 
        # 3. 80 尺度：用 adapter_80，吐出 32 通道
        sm80 = self.adapter_80(feat_m_raw[1], m_enc[1].shape[2:]) 
        # 4. 160 尺度：用 adapter_160，吐出 16 通道
        sm160 = self.adapter_160(feat_m_raw[2], m_enc[0].shape[2:]) 
        #组装 Moving 特征列表
        sam_m_list = [sm20, sm40, sm80, sm160]
        #组装 Fixed 特征列表
        sam_f_list = [sf20, sf40, sf80, sf160]
    
        flow = self.Reg_Decoder(m_enc, f_enc, sam_f_list, sam_m_list)
        
        if self.for_train:
            return flow, self.STN(moving, flow)
        return flow


class Nets(nn.Module):
    def __init__(self, in_channels=1, enc_channels=8, for_train=False, use_checkpoint=True):
        super().__init__()
        self.Encoder = encoder(in_channels, enc_channels, use_checkpoint)
        self.Reg_Decoder = Registrations_decoder(in_channels, enc_channels, use_checkpoint)
        self.for_train = for_train
        if self.for_train:
            self.STN = SpatialTransformer_block(mode='bilinear')

    def forward(self, moving, fixed, feat_m_raw, feat_f_raw):
        
        f_enc = self.Encoder(fixed)
        m_enc = self.Encoder(moving)

        flow = self.Reg_Decoder(m_enc, f_enc, feat_f_raw, feat_m_raw)
        
        if self.for_train:
            return flow, self.STN(moving, flow)
        return flow
  
# encoder  
class encoder(nn.Module):
    
    def __init__(self, 
                 in_channels: int,
                 channel_num: int,
                 use_checkpoint: bool = True
                 ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.conv_1 = Conv_block(in_channels, channel_num*2,use_checkpoint)
        self.conv_2 = Conv_block(channel_num*2, channel_num*4,use_checkpoint)
        self.conv_3 = Conv_block(channel_num*4, channel_num*4,use_checkpoint)
        self.conv_4 = Conv_block(channel_num*4, channel_num*8,use_checkpoint)
        self.conv_5 = Conv_block(channel_num*8, channel_num*8,use_checkpoint)
        self.downsample = nn.AvgPool3d(2, stride=2)

    def forward(self, x_in):

        x_1 = self.conv_1(x_in)  # 1,1,160,,->1,16,160,,
        
        x = self.downsample(x_1)  # 1,16,80,,
        x_2 = self.conv_2(x)    # 1,32,80,,
        
        x = self.downsample(x_2)  # 1,32,40,,
        x_3 = self.conv_3(x)     # 1,32,40,,
        
        x = self.downsample(x_3)   # 1,32,20,,
        x_4 = self.conv_4(x)     # 1,64,20,,
        
        x = self.downsample(x_4)   # 1，64，10，，
        x_5 = self.conv_5(x)    # 1,64,10,,
        
        return [x_1, x_2, x_3, x_4, x_5]
    

class Registration_decoder(nn.Module):
    def __init__(self, 
                 in_channels: int,
                 channel_num: int,
                 use_checkpoint: bool = True
                 ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        
        # 1. --- 基础卷积层 ---
        self.conv_5 = Conv_block(channel_num*8+channel_num*8, channel_num*8, use_checkpoint)
        self.conv_4 = Conv_block(channel_num*8, channel_num*4, use_checkpoint)
        self.conv_3 = Conv_block(channel_num*4, channel_num*4, use_checkpoint)
        self.conv_2 = Conv_block(channel_num*4, channel_num*2, use_checkpoint)
        self.conv_1 = Conv_block(channel_num*2, channel_num*2, use_checkpoint)
        
        # 2. --- 几何变换模块 ---
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.STN = SpatialTransformer_block(mode='bilinear')
        
        # 传入的参数是每层对应的通道数
        self.att4 = att_registration(channel_num*8, use_checkpoint) # 20尺度
        self.att3 = att_registration(channel_num*4, use_checkpoint) # 40尺度
        self.att2 = att_registration(channel_num*4, use_checkpoint) # 80尺度
        self.att1 = att_registration(channel_num*2, use_checkpoint) # 160尺度
        
        # 直接输出 3 维位移场 (x, y, z)
        self.flowhead_5 = nn.Conv3d(channel_num*8, 3, kernel_size=3, padding='same')
        self.flowhead_4 = nn.Conv3d(channel_num*4, 3, kernel_size=3, padding='same')
        self.flowhead_3 = nn.Conv3d(channel_num*4, 3, kernel_size=3, padding='same')
        self.flowhead_2 = nn.Conv3d(channel_num*2, 3, kernel_size=3, padding='same')
        self.flowhead_1 = nn.Conv3d(channel_num*2, 3, kernel_size=3, padding='same')

        # 初始化 Flow 为 0
        for head in [self.flowhead_5, self.flowhead_4, self.flowhead_3, self.flowhead_2, self.flowhead_1]:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, m_enc, f_enc, sam_f_list, sam_m_list):
        x_fix_1, x_fix_2, x_fix_3, x_fix_4, x_fix_5 = f_enc
        x_mov_1, x_mov_2, x_mov_3, x_mov_4, x_mov_5 = m_enc
        
        #Step 1: 顶层
        x5 = torch.cat([x_fix_5, x_mov_5], dim=1)
        y5 = self.conv_5(x5)
        flow_5 = self.flowhead_5(y5) 

        #Step 2: (20x24x20尺度)
        flow_5_up = self.ResizeTransformer(flow_5)
        x_mov_4_warped = self.STN(x_mov_4, flow_5_up)
        y_up = self.upsample(y5)
        
        y4 = self.att4(y_up, x_fix_4, x_mov_4_warped, sam_f_list[0], sam_m_list[0])
        y4 = self.conv_4(y4)
        delta_flow_4 = self.flowhead_4(y4)
        flow_4 = delta_flow_4 + self.STN(flow_5_up, delta_flow_4)

        #Step 3: (40x48x40尺度)
        flow_4_up = self.ResizeTransformer(flow_4)
        x_mov_3_warped = self.STN(x_mov_3, flow_4_up)
        y_up = self.upsample(y4)
        
        y3 = self.att3(y_up, x_fix_3, x_mov_3_warped, sam_f_list[1], sam_m_list[1])
        y3 = self.conv_3(y3)
        delta_flow_3 = self.flowhead_3(y3)
        flow_3 = delta_flow_3 + self.STN(flow_4_up, delta_flow_3)

        #Step 4: (80x96x80尺度)
        flow_3_up = self.ResizeTransformer(flow_3)
        x_mov_2_warped = self.STN(x_mov_2, flow_3_up)
        y_up = self.upsample(y3)
        
        y2 = self.att2(y_up, x_fix_2, x_mov_2_warped, sam_f_list[2], sam_m_list[2])
        y2 = self.conv_2(y2)
        delta_flow_2 = self.flowhead_2(y2)
        flow_2 = delta_flow_2 + self.STN(flow_3_up, delta_flow_2)

        #Step 5: (160x192x160尺度)
        flow_2_up = self.ResizeTransformer(flow_2)
        x_mov_1_warped = self.STN(x_mov_1, flow_2_up)
        y_up = self.upsample(y2)
        
        y1 = self.att1(y_up, x_fix_1, x_mov_1_warped, sam_f_list[3], sam_m_list[3])
        y1 = self.conv_1(y1)
        delta_flow_1 = self.flowhead_1(y1)
        flow_1 = delta_flow_1 + self.STN(flow_2_up, delta_flow_1)
        
        return flow_1
        



class Registrations_decoder(nn.Module):
    def __init__(self, 
                 in_channels: int,
                 channel_num: int,
                 use_checkpoint: bool = True
                 
                 ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        # self.use_spatial_gate : bool = True
        self.use_spatial_gate : bool = False
        
        # 1. --- 基础卷积层 ---
        self.conv_5 = Conv_block(channel_num*8+channel_num*8, channel_num*8, use_checkpoint)
        self.conv_4 = Conv_block(channel_num*8, channel_num*4, use_checkpoint)
        self.conv_3 = Conv_block(channel_num*4, channel_num*4, use_checkpoint)
        self.conv_2 = Conv_block(channel_num*4, channel_num*2, use_checkpoint)
        self.conv_1 = Conv_block(channel_num*2, channel_num*2, use_checkpoint)
        
        # 2. --- 几何变换模块 ---
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.STN = SpatialTransformer_block(mode='bilinear')
        
        # 传入的参数是每层对应的通道数
        self.att4 = MedSAM2FeatureFusionModule(sam_in_ch=768, reg_channel=channel_num*8, use_checkpoint=use_checkpoint) # 20尺度
        self.att3 = MedSAM2FeatureFusionModule(sam_in_ch=768, reg_channel=channel_num*4, use_checkpoint=use_checkpoint) # 40尺度
        self.att2 = MedSAM2FeatureFusionModule(sam_in_ch=192, reg_channel=channel_num*4, use_checkpoint=use_checkpoint) # 80尺度
        self.att1 = MedSAM2FeatureFusionModule(sam_in_ch=96,  reg_channel=channel_num*2, use_checkpoint=use_checkpoint) # 160尺度
        
        self.to_spatial_gate_80 = nn.Conv3d(channel_num*8, 1, kernel_size=1)
        self.to_spatial_gate_160 = nn.Conv3d(channel_num*8, 1, kernel_size=1)
        
        # 直接输出 3 维位移场 (x, y, z)
        self.flowhead_5 = nn.Conv3d(channel_num*8, 3, kernel_size=3, padding='same')
        self.flowhead_4 = nn.Conv3d(channel_num*4, 3, kernel_size=3, padding='same')
        self.flowhead_3 = nn.Conv3d(channel_num*4, 3, kernel_size=3, padding='same')
        self.flowhead_2 = nn.Conv3d(channel_num*2, 3, kernel_size=3, padding='same')
        self.flowhead_1 = nn.Conv3d(channel_num*2, 3, kernel_size=3, padding='same')

        # 初始化 Flow 为 0
        for head in [self.flowhead_5, self.flowhead_4, self.flowhead_3, self.flowhead_2, self.flowhead_1]:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, m_enc, f_enc, feat_f_raw, feat_m_raw):
        x_fix_1, x_fix_2, x_fix_3, x_fix_4, x_fix_5 = f_enc
        x_mov_1, x_mov_2, x_mov_3, x_mov_4, x_mov_5 = m_enc
        
        # --- Step 1: 顶层 (保持不变) ---
        x5 = torch.cat([x_fix_5, x_mov_5], dim=1)
        y5 = self.conv_5(x5)
        flow_5 = self.flowhead_5(y5) 

        # --- Step 2: (20x24x20尺度) ---
        flow_5_up = self.ResizeTransformer(flow_5)
        x_mov_4_warped = self.STN(x_mov_4, flow_5_up)
        y_up = self.upsample(y5)
        
        y4, sf20, sm20 = self.att4(y_up, x_fix_4, x_mov_4_warped, feat_f_raw[0], feat_m_raw[0])
        
        y4 = self.conv_4(y4)
        delta_flow_4 = self.flowhead_4(y4)
        flow_4 = delta_flow_4 + self.STN(flow_5_up, delta_flow_4)

        # --- Step 3: (40x48x40尺度 - 保持原样) ---
        flow_4_up = self.ResizeTransformer(flow_4)
        x_mov_3_warped = self.STN(x_mov_3, flow_4_up)
        y_up = self.upsample(y4)
        
        y3, _, _ = self.att3(y_up, x_fix_3, x_mov_3_warped, feat_f_raw[0], feat_m_raw[0])
        y3 = self.conv_3(y3)
        delta_flow_3 = self.flowhead_3(y3)
        flow_3 = delta_flow_3 + self.STN(flow_4_up, delta_flow_3)

        # --- Step 4: (80x96x80尺度 -降维注入低层全局引导) ---
        flow_3_up = self.ResizeTransformer(flow_3)
        x_mov_2_warped = self.STN(x_mov_2, flow_3_up)
        y_up = self.upsample(y3)
        
        mask_f_80, mask_m_80 = None, None
        if self.use_spatial_gate:
            mask_f_80 = torch.sigmoid(self.to_spatial_gate_80(sf20))
            mask_m_80 = torch.sigmoid(self.to_spatial_gate_80(sm20))
            mask_f_80 = F.interpolate(mask_f_80, size=x_fix_2.shape[2:], mode='trilinear', align_corners=True)
            mask_m_80 = F.interpolate(mask_m_80, size=x_mov_2_warped.shape[2:], mode='trilinear', align_corners=True)
        
        y2, _, _ = self.att2(y_up, x_fix_2, x_mov_2_warped, feat_f_raw[1], feat_m_raw[1], mask_f_80, mask_m_80)
        y2 = self.conv_2(y2)
        delta_flow_2 = self.flowhead_2(y2)
        flow_2 = delta_flow_2 + self.STN(flow_3_up, delta_flow_2)

        # --- Step 5: (160x192x160尺度 - 降维注入低层全局引导) ---
        flow_2_up = self.ResizeTransformer(flow_2)
        x_mov_1_warped = self.STN(x_mov_1, flow_2_up)
        y_up = self.upsample(y2)
        
        mask_f_160, mask_m_160 = None, None
        if self.use_spatial_gate:
            mask_f_160 = torch.sigmoid(self.to_spatial_gate_160(sf20))
            mask_m_160 = torch.sigmoid(self.to_spatial_gate_160(sm20))
            target_grid_size = x_fix_1.shape[2:]
            mask_f_160 = F.interpolate(mask_f_160, size=target_grid_size, mode='trilinear', align_corners=True)
            mask_m_160 = F.interpolate(mask_m_160, size=target_grid_size, mode='trilinear', align_corners=True)
        
        y1, _, _ = self.att1(y_up, x_fix_1, x_mov_1_warped, feat_f_raw[2], feat_m_raw[2], mask_f_160, mask_m_160)
        y1 = self.conv_1(y1)
        delta_flow_1 = self.flowhead_1(y1)
        flow_1 = delta_flow_1 + self.STN(flow_2_up, delta_flow_1)
        
        return flow_1

# 空间转换网络 STN
class SpatialTransformer_block(nn.Module):
    
    def __init__(self, mode='bilinear'):
        super().__init__()
        self.mode = mode

    def forward(self, src, flow):
        shape = flow.shape[2:]

        vectors = [torch.arange(0, s) for s in shape]
        grids = torch.meshgrid(vectors)
        # grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)
        grid = grid.to(flow.device)

        new_locs = grid + flow
        for i in range(len(shape)):
            new_locs[:,i] = 2*(new_locs[:,i]/(shape[i]-1) - 0.5)

        new_locs = new_locs.permute(0, 2, 3, 4, 1)
        new_locs = new_locs[..., [2,1,0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode)
    
    
class ResizeTransformer_block(nn.Module):

    def __init__(self, resize_factor, mode='trilinear'):
        super().__init__()
        self.factor = resize_factor
        self.mode = mode

    def forward(self, x):
        if self.factor < 1:
            # resize first to save memory
            x = nnf.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
            x = self.factor * x

        elif self.factor > 1:
            # multiply first to save memory
            x = self.factor * x
            x = nnf.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)

        return x




class Conv_block(nn.Module):
    def __init__(self, 
                 in_channels, 
                 out_channels,
                 kernal_size=3, 
                 stride=1, 
                 padding='same', 
                 alpha=0.2,
                 use_checkpoint: bool=True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernal_size, stride, padding)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernal_size, stride, padding)
        
        self.acti = nn.LeakyReLU(alpha)
        self.Norm = nn.InstanceNorm3d(out_channels)
       
    def InsNormActivate(self,x):
        x = self.acti(x)
        x = self.Norm(x)
        return x
        
    def Conv_forward(self, x_in):
        out = self.conv1(x_in)
        out = self.InsNormActivate(out)
        out = self.conv2(out)
        out = self.InsNormActivate(out)
        return out
    def forward(self,x_in):
        
        if self.use_checkpoint and x_in.requires_grad:
            x_out = checkpoint.checkpoint(self.Conv_forward, x_in)
        else:
            x_out = self.Conv_forward(x_in)
        
        return x_out


class SEBlock3D(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock3D, self).__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.avg_pool(x)
        w = self.fc(w)
        return x * w

class SE_block(nn.Module):
    def __init__(self, channel):
        super(SE_block, self).__init__()
       
        self.avg_pool = nn.AdaptiveAvgPool3d(1)   
        self.fc = nn.Sequential(
                nn.Linear(channel, channel // 3, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(channel // 3, channel, bias=False),
                nn.Sigmoid()
        )
 
    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y
    
class SegHead_block(nn.Module):
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int, 
                 use_checkpoint: bool = True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.seg_head = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1)
        self.softmax = nn.Softmax(dim=1)
    
    def Seg_forward(self, x_in):
        
        x = self.seg_head(x_in)
        x_out = self.softmax(x)
        
        return x_out
    
    def forward(self, x_in):
        
        if self.use_checkpoint and x_in.requires_grad:
            x_out = checkpoint.checkpoint(self.Seg_forward, x_in)
        else:
            x_out = self.Seg_forward(x_in)
        
        return x_out




class MedSAM2FeatureFusionModule(nn.Module):
    def __init__(self, sam_in_ch, reg_channel, reduction=8, use_checkpoint=True, fusion_mode='concat_conv'):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.fusion_mode = fusion_mode
        
        # 1. 适配器核心组件 (只负责基础整理，不含通道注意力)
        # self.pre_norm = nn.InstanceNorm3d(sam_in_ch)
        self.pre_norm = nn.GroupNorm(num_groups=1, num_channels=sam_in_ch)
        self.project = nn.Sequential(
            nn.Conv3d(sam_in_ch, reg_channel, kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.depth_smooth = nn.Conv3d(
            reg_channel, reg_channel, kernel_size=(3, 1, 1),
            padding=(1, 0, 0), groups=reg_channel, bias=False
        )
        
        if self.fusion_mode == 'concat_conv':
            self.mask_fuser = nn.Conv3d(reg_channel + 1, reg_channel, kernel_size=1)
            
        #  通道注意力：集成在融合模块内部
        self.se = SEBlock3D(reg_channel, reduction=reduction)
        
        # 2. 融合层核心组件
        self.conv_R = nn.Conv3d(reg_channel * 2, reg_channel, kernel_size=3, stride=1, padding='same')
        self.conv_S = nn.Conv3d(reg_channel * 2, reg_channel, kernel_size=3, stride=1, padding='same')
        self.global_weight = AdaptiveParameterLearning(3, reg_channel)
        self.conv = nn.Conv3d(reg_channel * 3, reg_channel, kernel_size=3, stride=1, padding='same')
        self.acti_fn = nn.LeakyReLU(0.2)
        self.Norm = nn.InstanceNorm3d(reg_channel)    
        self.spatial_att = SpatialAttention()
        self.conv_out = nn.Conv3d(reg_channel * 2, reg_channel, kernel_size=3, stride=1, padding='same')

    def _adapt_feature(self, x, target_size):
        B, D, K, C, H, W = x.shape
        x = x.float().reshape(B, D, K * C, H, W)
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        # print("\n" + "="*50)
        # print(f" [诊断] 归一化前 - 前3个通道的原始空间均值: {x[0, :3].mean(dim=(1,2,3)).cpu().detach().numpy()}")
        # print(f" [诊断] 归一化前 - 前3个通道的原始空间标准差: {x[0, :3].std(dim=(1,2,3)).cpu().detach().numpy()}")
        x = self.pre_norm(x)
        # print(f" [诊断] 归一化后 - 整个特征图的全局总均值: {x.mean().item():.4f}")
        # print(f" [诊断] 归一化后 - 整个特征图的全局标准差: {x.std().item():.4f}")
        # print(f" [诊断] 归一化后 - 前3个通道的实际空间均值: {x[0, :3].mean(dim=(1,2,3)).cpu().detach().numpy()}")
        # print(f" [诊断] 归一化后 - 前3个通道的实际空间标准差: {x[0, :3].std(dim=(1,2,3)).cpu().detach().numpy()}")
        # print("="*50 + "\n")
        x = self.project(x)
        x = self.depth_smooth(x)
        x = F.interpolate(x, size=target_size, mode='trilinear', align_corners=True)
        return x

    def fuse_forward(self, Fuse, R_f, R_m, raw_feat_f, raw_feat_m, spatial_mask_f=None, spatial_mask_m=None):   
        target_size = R_f.shape[2:]
        
        # Step A: 基础特征规整与空间缩放
        S_f_adapted = self._adapt_feature(raw_feat_f, target_size)
        S_m_adapted = self._adapt_feature(raw_feat_m, target_size)
        
        #  Step B: 先通过通道注意力（SEBlock3D）提炼通道分布（此时未被空间掩膜污染，计算最准！）
        S_f = self.se(S_f_adapted)
        S_m = self.se(S_m_adapted)
        
        #  Step C: 修正位置！在这里，再引入跨尺度全局空间门控引导！
        if spatial_mask_f is not None and spatial_mask_m is not None:
            if self.fusion_mode == 'hard_gating':
                S_f = S_f * spatial_mask_f
                S_m = S_m * spatial_mask_m
            elif self.fusion_mode == 'soft_gating':
                S_f = S_f * (1.0 + spatial_mask_f)
                S_m = S_m * (1.0 + spatial_mask_m)
            elif self.fusion_mode == 'concat_conv':
                S_f = self.mask_fuser(torch.cat([S_f, spatial_mask_f], dim=1))
                S_m = self.mask_fuser(torch.cat([S_m, spatial_mask_m], dim=1))

        # Step D: 后续多特征协同交互流程
        R = torch.cat([R_f, R_m], dim=1)
        R = self.conv_R(R)
        R = self.acti_fn(R)
        R = self.Norm(R)
        
        S = torch.cat([S_f, S_m], dim=1)
        S = self.conv_S(S)
        S = self.acti_fn(S)
        S = self.Norm(S)
        
        features = [R, S, Fuse]
        global_weights = self.global_weight(features)
        x = torch.cat([R * global_weights[0, 0], S * global_weights[0, 1], Fuse * global_weights[0, 2]], dim=1)
        x = self.conv(x)
        x = self.acti_fn(x)
        x = self.Norm(x)
        
        sam_boundary_gate = self.spatial_att(S)
        out = torch.cat([x, sam_boundary_gate], dim=1)
        out = self.conv_out(out)
        out = self.acti_fn(out)
        out = self.Norm(out)
        
        return out, S_f, S_m

    def forward(self, Fuse, R_f, R_m, raw_feat_f, raw_feat_m, spatial_mask_f=None, spatial_mask_m=None):
        if self.use_checkpoint and Fuse.requires_grad:
            return checkpoint.checkpoint(self.fuse_forward, Fuse, R_f, R_m, raw_feat_f, raw_feat_m, spatial_mask_f, spatial_mask_m, use_reentrant=False)
        else:
            return self.fuse_forward(Fuse, R_f, R_m, raw_feat_f, raw_feat_m, spatial_mask_f, spatial_mask_m)

##############################
###########att################
# gaussian 1
class att_registration(nn.Module):
    def __init__(self,
                 channel,
                 use_checkpoint: bool = True):
        super().__init__()
        
        self.use_checkpoint = use_checkpoint
        self.conv_R = nn.Conv3d(channel*2,channel,kernel_size=3,stride=1,padding='same')
        self.conv_S = nn.Conv3d(channel*2,channel,kernel_size=3,stride=1,padding='same')
        self.global_weight = AdaptiveParameterLearning(3,channel)
        self.conv = nn.Conv3d(channel*3, channel, kernel_size=3, stride=1, padding='same')
        self.acti_fn = nn.LeakyReLU(0.2)
        self.Norm = nn.InstanceNorm3d(channel)    
        self.spatial_att = SpatialAttention()
        self.GaussianFilter = GaussianKernel(channels=channel)
        self.conv_out = nn.Conv3d(channel*2, channel, kernel_size=3,stride=1,padding='same')
        
    def fuse_forward(self,Fuse,R_f,R_m,S_f,S_m):   
        
        R = torch.cat([R_f,R_m],dim=1)
        R = self.conv_R(R)
        R = self.acti_fn(R)
        R = self.Norm(R)
        
        S = torch.cat([S_f,S_m],dim=1)
        S =self.conv_S(S)
        S = self.acti_fn(S)
        S = self.Norm(S)
        
        features = [R,S,Fuse]
        global_weights = self.global_weight(features)
        x = torch.cat([R*global_weights[0,0],S*global_weights[0,1],Fuse*global_weights[0,2]],dim=1)
        x = self.conv(x)
        x = self.acti_fn(x)
        x = self.Norm(x)
        
        low_frequency = self.GaussianFilter(x)
        high_frequency = x-low_frequency
        
        low_frequency_out = self.spatial_att(low_frequency)
        high_frequency_out = self.spatial_att(high_frequency)
        
        out = torch.cat([low_frequency_out,high_frequency_out],dim=1)
        out = self.conv_out(out)
        out = self.acti_fn(out)
        out = self.Norm(out)
        
        return out
    def forward(self,Fuse,R_f,R_m,S_f,S_m):
        if self.use_checkpoint and Fuse.requires_grad:
            x_out = checkpoint.checkpoint(self.fuse_forward, Fuse,R_f,R_m,S_f,S_m)
        else:
            x_out = self.fuse_forward(Fuse,R_f,R_m,S_f,S_m)
        return x_out

class atten_registration(nn.Module):
    def __init__(self,
                 channel,
                 use_checkpoint: bool = True):
        super().__init__()
        
        self.use_checkpoint = use_checkpoint
        self.conv_R = nn.Conv3d(channel*2,channel,kernel_size=3,stride=1,padding='same')
        self.conv_S = nn.Conv3d(channel*2,channel,kernel_size=3,stride=1,padding='same')
        self.global_weight = AdaptiveParameterLearning(3,channel)
        self.conv = nn.Conv3d(channel*3, channel, kernel_size=3, stride=1, padding='same')
        self.acti_fn = nn.LeakyReLU(0.2)
        self.Norm = nn.InstanceNorm3d(channel)    
        self.spatial_att = SpatialAttention()
        self.GaussianFilter = GaussianKernel(channels=channel)
        self.conv_out = nn.Conv3d(channel*2, channel, kernel_size=3,stride=1,padding='same')
        
    def fuse_forward(self,Fuse,R_f,R_m,S_f,S_m):   
        
        R = torch.cat([R_f,R_m],dim=1)
        R = self.conv_R(R)
        R = self.acti_fn(R)
        R = self.Norm(R)
        
        S = torch.cat([S_f,S_m],dim=1)
        S =self.conv_S(S)
        S = self.acti_fn(S)
        S = self.Norm(S)
        
        features = [R,S,Fuse]
        global_weights = self.global_weight(features)
        x = torch.cat([R*global_weights[0,0],S*global_weights[0,1],Fuse*global_weights[0,2]],dim=1)
        x = self.conv(x)
        x = self.acti_fn(x)
        x = self.Norm(x)
        
        sam_boundary_gate = self.spatial_att(S)
        out = torch.cat([x, sam_boundary_gate], dim=1)
        out = self.conv_out(out)
        out = self.acti_fn(out)
        out = self.Norm(out)
        
        return out
    def forward(self,Fuse,R_f,R_m,S_f,S_m):
        if self.use_checkpoint and Fuse.requires_grad:
            x_out = checkpoint.checkpoint(self.fuse_forward, Fuse,R_f,R_m,S_f,S_m)
        else:
            x_out = self.fuse_forward(Fuse,R_f,R_m,S_f,S_m)
        return x_out


class transformer_att_registration(nn.Module):
    def __init__(self, channel, window_size=(5, 6, 5), use_checkpoint=True):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        
        # 💡 配置 Swin Transformer 参数
        config = configs.get_TransMatch_LPBA40_config()
        config.window_size = window_size
        config.depths = [2] # 每一层不需要太深，2层足够提取对应关系
        config.num_heads = [1] # 4个头，多头注意力能捕获不同维度的结构
        
        # 1. --- 图像结构对齐器 (R) ---
        # 接收图像 Rf, Rm，通过交叉注意力寻找对齐特征
        self.lwca_R = LWCA.LWCA(config, dim_diy=channel)
        
        # 2. --- 局部语义对齐器 (S_Local) ---
        # 接收 MedSAM2 的各层特征 sf, sm
        self.lwca_S_L = LWCA.LWCA(config, dim_diy=channel)
        
        # 3. --- 全局锚点对齐器 (S_Global) ---
        # 💡 创新点：接收你老师说的 feat_raw[0] 全局特征
        # 因为全局源始终是 64 通道(假设)，所以 dim_diy 固定
        self.lwca_S_G = LWCA.LWCA(config, dim_diy=channel) 
        
        # 4. --- 动态话语权分配 (R, S_L, S_G, Fuse) ---
        self.global_weight = AdaptiveParameterLearning(4, channel)
        
        # 5. --- 最后的精炼层 ---
        self.post_conv = nn.Conv3d(channel * 4, channel, kernel_size=3, padding='same')
        self.norm = nn.InstanceNorm3d(channel)
        self.acti = nn.LeakyReLU(0.2)

    def fuse_forward(self, y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm):
        # 1. Transformer 交叉对齐 (这是现在的核心，替代了空间注意力和高低频)
        R = self.lwca_R(x_f, x_m)         # 图像对齐
        S_L = self.lwca_S_L(l_sf, l_sm)   # 局部语义对齐
        S_G = self.lwca_S_G(g_sf, g_sm)   # 全局向导对齐
        
        # 2. 全局动态加权
        features = [R, S_L, S_G, y_up]
        w = self.global_weight(features)
        
        # 3. 拼接输出
        fused = torch.cat([R*w[:,0:1], S_L*w[:,1:2], S_G*w[:,2:3], y_up*w[:,3:4]], dim=1)
        
        # 4. 仅保留一个 Refine 层，把 Transformer 的输出转化为下一层的 Fuse 特征
        out = self.norm(self.acti(self.post_conv(fused)))
        out = out + y_up 
        return out

    def forward(self, y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm):
        # 建议开启 checkpoint，因为 Transformer 很吃显存
        if self.use_checkpoint and y_up.requires_grad:
            return checkpoint.checkpoint(self.fuse_forward, y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm, use_reentrant=False)
        return self.fuse_forward(y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm)

class AdaptiveParameterLearning(nn.Module):
    def __init__(self, num_features, num_channels):
        super(AdaptiveParameterLearning, self).__init__()
        self.num_features = num_features
        # 为每个特征图的全局均值和最大值预测权重
        self.fc = nn.Sequential(
            nn.Linear(num_channels * num_features * 2,num_channels * num_features),  # 假设输入特征的维度是通道数的两倍（均值和最大值）
            nn.ReLU(),
            nn.Linear(num_channels * num_features, num_channels),
            nn.ReLU(),
            nn.Linear(num_channels , num_features),
            nn.Softmax(dim=1)
        )

    def forward(self, features):
        # features 应该是一个列表，包含五个特征图
        batch_size = features[0].size(0)
        global_stats = []
        
        for f in features:
            # 全局平均池化和全局最大池化
            avg_pool = nnf.adaptive_avg_pool3d(f, 1)
            max_pool = nnf.adaptive_max_pool3d(f, 1)
            # 将均值和最大值展平并合并
            pooled_features = torch.cat((avg_pool, max_pool), dim=1).view(batch_size, -1)
            global_stats.append(pooled_features)
        
        # 将所有特征图的统计信息合并
        global_stats = torch.cat(global_stats, dim=1)
        
        # 通过全连接层计算权重
        weights = self.fc(global_stats)
        
        return weights


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_3 = nn.Conv3d(2, 1, kernel_size=3, padding='same')
        self.conv_5 = nn.Conv3d(2, 1, kernel_size=5, padding='same')
        self.conv_7 = nn.Conv3d(2, 1, kernel_size=7, padding='same')
        self.conv_out = nn.Conv3d(3, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x_avg = torch.mean(x,dim=1,keepdim=True)
        x_max,_ = torch.max(x,dim=1,keepdim=True)
        out = torch.cat([x_avg,x_max],dim=1)
        
        out_3 = self.conv_3(out)
        out_5 = self.conv_5(out)
        out_7 = self.conv_7(out)
        
        out = torch.cat([out_3,out_5,out_7],dim=1)
        out = self.conv_out(out)
        out = self.sigmoid(out)
        
        return x * out  # 应用空间注意力图

    
class GaussianKernel(nn.Module):
    def __init__(self, channels, kernel_size=3, sigma=1):
        super(GaussianKernel, self).__init__()
       
        x_coord = torch.arange(kernel_size)
        x_grid = x_coord.repeat(kernel_size, kernel_size).view(kernel_size, kernel_size, kernel_size).float()
        y_grid = x_grid.transpose(0, 1)
        z_grid = x_grid.transpose(0, 2)
        xyz_grid = torch.stack([x_grid, y_grid, z_grid], dim=-1)

        mean = (kernel_size - 1) / 2.
        variance = sigma**2.
        
        gaussian_kernel = (1./(2.*math.pi*variance)) * torch.exp(
                              -torch.sum((xyz_grid - mean)**2., dim=-1) / 
                              (2*variance)
                          )
       
        gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
        
        gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size, kernel_size)
        gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1, 1)
        
        self.register_buffer('weight', gaussian_kernel)
        self.groups = channels
        self.kernel_size = kernel_size

    def forward(self, x):
        
        padding = self.kernel_size // 2
        return nnf.conv3d(x, self.weight, padding=padding, groups=self.groups)
    







class Transformer_Att_Registration(nn.Module):
    def __init__(self, channel,window_size=(5, 6, 5),num_heads=1, use_global=False, use_checkpoint=True):
        super().__init__()
        self.use_global = use_global
        self.use_checkpoint = use_checkpoint
        
        config = configs.get_TransMatch_LPBA40_config()
        config.window_size = window_size
        config.depths = [2] 
        config.num_heads =[num_heads]
        
        # 1. 图像和局部语义始终保留
        self.lwca_R = LWCA.LWCA(config, dim_diy=channel)
        self.lwca_S_L = LWCA.LWCA(config, dim_diy=channel)
        
        # 💡 只有开启全局引导时，才初始化这两层
        if self.use_global:
            self.lwca_S_G = LWCA.LWCA(config, dim_diy=channel) 
            self.proj_G = nn.Conv3d(64, channel, kernel_size=1) 
            num_feats = 4 # R, S_L, S_G, Fuse
        else:
            num_feats = 3 # R, S_L, Fuse

        self.global_weight = AdaptiveParameterLearning(num_features=num_feats, num_channels=channel)
        
        # 💡 动态计算投影层的输入通道
        self.post_conv = nn.Conv3d(channel * num_feats, channel, kernel_size=3, padding='same')
        self.norm = nn.InstanceNorm3d(channel)
        self.acti = nn.LeakyReLU(0.2)

    def fuse_forward(self, y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm):
        # 图像和局部语义对齐
        R = self.lwca_R(x_f, x_m)
        S_L = self.lwca_S_L(l_sf, l_sm)
        
        if self.use_global:
            # A. 全局路径
            g_sf_p = self.proj_G(g_sf)
            g_sm_p = self.proj_G(g_sm)
            S_G = self.lwca_S_G(g_sf_p, g_sm_p)
            
            # B. 四路融合
            features = [R, S_L, S_G, y_up]
            w = self.global_weight(features)
            fused = torch.cat([R * w[:,0:1], S_L * w[:,1:2], S_G * w[:,2:3], y_up * w[:,3:4]], dim=1)
        else:
            # C. 三路融合 (不加 Global)
            features = [R, S_L, y_up]
            w = self.global_weight(features)
            fused = torch.cat([R * w[:,0:1], S_L * w[:,1:2], y_up * w[:,2:3]], dim=1)
        
        x = self.norm(self.acti(self.post_conv(fused)))
        return x + y_up

    def forward(self, y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm):
        if self.use_checkpoint and y_up.requires_grad:
            return checkpoint.checkpoint(self.fuse_forward, y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm, use_reentrant=False)
        return self.fuse_forward(y_up, x_f, x_m, g_sf, g_sm, l_sf, l_sm)
    







class TransFusion_Decoder(nn.Module):
    def __init__(self, channel_num=8, use_checkpoint=True, use_global=False):
        super().__init__()
        self.use_global = use_global
        # 1. 卷积层与变换组件
        self.conv_5 = Conv_block(channel_num*16, channel_num*8, use_checkpoint) # 顶层128->64
        self.conv_4 = Conv_block(channel_num*8, channel_num*4, use_checkpoint)
        self.conv_3 = Conv_block(channel_num*4, channel_num*4, use_checkpoint)
        self.conv_2 = Conv_block(channel_num*4, channel_num*2, use_checkpoint)
        self.conv_1 = Conv_block(channel_num*2, channel_num*2, use_checkpoint)
        
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.STN = SpatialTransformer_block(mode='bilinear')
        
        # 💡 使用 Transformer 融合模块 (20, 40, 80, 160尺度)
        self.att4 = Transformer_Att_Registration(channel_num*8, window_size=(5, 6, 5),num_heads=2,use_global=use_global,use_checkpoint=use_checkpoint)
        self.att3 = Transformer_Att_Registration(channel_num*4, window_size=(5, 6, 5),num_heads=1,use_global=use_global,use_checkpoint=use_checkpoint)
        self.att2 = Transformer_Att_Registration(channel_num*4, window_size=(5, 6, 5),num_heads=1,use_global=use_global,use_checkpoint=use_checkpoint)
        self.att1 = Transformer_Att_Registration(channel_num*2, window_size=(5, 6, 5),num_heads=1,use_global=use_global,use_checkpoint=use_checkpoint)
        
        # 位移场回归头
        self.flowhead_5 = nn.Conv3d(channel_num*8, 3, kernel_size=3, padding='same')
        self.flowhead_4 = nn.Conv3d(channel_num*4, 3, kernel_size=3, padding='same')
        self.flowhead_3 = nn.Conv3d(channel_num*4, 3, kernel_size=3, padding='same')
        self.flowhead_2 = nn.Conv3d(channel_num*2, 3, kernel_size=3, padding='same')
        self.flowhead_1 = nn.Conv3d(channel_num*2, 3, kernel_size=3, padding='same')

        # ==========================================================
        # 👑 [楚云硬核续命] 专属精准零初始化
        # 强行把 5 个回归头的权重和偏置全部清零！
        # 确保 Epoch 1 的第一步输出的初始全局位移场是绝对完美的 0
        # ==========================================================
        for m in [self.flowhead_5, self.flowhead_4, self.flowhead_3, self.flowhead_2, self.flowhead_1]:
            nn.init.zeros_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        # ==========================================================

    def forward(self, m_enc, f_enc, sam_f_list, sam_m_list, g_sf, g_sm):
        x_f1, x_f2, x_f3, x_f4, x_f5 = f_enc
        x_m1, x_m2, x_m3, x_m4, x_m5 = m_enc

        # --- Step 1: 顶层 (10尺度) ---
        y5 = self.conv_5(torch.cat([x_f5, x_m5], dim=1))
        flow_5 = self.flowhead_5(y5)

        # --- Step 2: (20尺度) ---
        flow_5_up = self.ResizeTransformer(flow_5)
        x_m4_w = self.STN(x_m4, flow_5_up)
        y_up = self.upsample(y5)
        y4 = self.att4(y_up, x_f4, x_m4_w, g_sf, g_sm, sam_f_list[0], sam_m_list[0])
        y4 = self.conv_4(y4)
        flow_4 = self.flowhead_4(y4) + self.STN(flow_5_up, self.flowhead_4(y4))

        # --- Step 3: (40尺度) ---
        flow_4_up = self.ResizeTransformer(flow_4)
        x_m3_w = self.STN(x_m3, flow_4_up)
        y_up = self.upsample(y4)
        g_sf_40 = nnf.interpolate(g_sf, size=x_f3.shape[2:], mode='trilinear', align_corners=True)
        g_sm_40 = nnf.interpolate(g_sm, size=x_m3.shape[2:], mode='trilinear', align_corners=True)
        y3 = self.att3(y_up, x_f3, x_m3_w, g_sf_40, g_sm_40, sam_f_list[1], sam_m_list[1])
        y3 = self.conv_3(y3)
        flow_3 = self.flowhead_3(y3) + self.STN(flow_4_up, self.flowhead_3(y3))

        # --- Step 4: (80尺度) ---
        flow_3_up = self.ResizeTransformer(flow_3)
        x_m2_w = self.STN(x_m2, flow_3_up)
        y_up = self.upsample(y3)
        g_sf_80 = nnf.interpolate(g_sf, size=x_f2.shape[2:], mode='trilinear', align_corners=True)
        g_sm_80 = nnf.interpolate(g_sm, size=x_m2.shape[2:], mode='trilinear', align_corners=True)
        y2 = self.att2(y_up, x_f2, x_m2_w, g_sf_80, g_sm_80, sam_f_list[2], sam_m_list[2])
        y2 = self.conv_2(y2)
        flow_2 = self.flowhead_2(y2) + self.STN(flow_3_up, self.flowhead_2(y2))

        # --- Step 5: (160尺度) ---
        flow_2_up = self.ResizeTransformer(flow_2)
        x_m1_w = self.STN(x_m1, flow_2_up)
        y_up = self.upsample(y2)
        g_sf_160 = nnf.interpolate(g_sf, size=x_f1.shape[2:], mode='trilinear', align_corners=True)
        g_sm_160 = nnf.interpolate(g_sm, size=x_m1.shape[2:], mode='trilinear', align_corners=True)
        y1 = self.att1(y_up, x_f1, x_m1_w, g_sf_160, g_sm_160, sam_f_list[3], sam_m_list[3])
        y1 = self.conv_1(y1)
        flow_1 = self.flowhead_1(y1) + self.STN(flow_2_up, self.flowhead_1(y1))

        return flow_1
    




class TransFusionNet(nn.Module):
    def __init__(self, in_channels=1, enc_channels=4, for_train=False,use_global=False, use_checkpoint=True):
        super().__init__()
        self.for_train = for_train
        # 1. 编码器
        self.Encoder = encoder(in_channels, enc_channels, use_checkpoint)
        
        # 2. MedSAM2 特征适配器
        self.adapter_20 = MedSAM2Adapter(768, 32, use_checkpoint)   # 💡 64 -> 32
        self.adapter_40 = MedSAM2Adapter(768, 16, use_checkpoint)   # 💡 32 -> 16
        self.adapter_80 = MedSAM2Adapter(192, 16, use_checkpoint)   # 💡 32 -> 16
        self.adapter_160 = MedSAM2Adapter(96, 8, use_checkpoint)    # 💡 16 -> 8
        
        # 3. 💡 调用新的 Transformer 级联解码器
        self.Reg_Decoder = TransFusion_Decoder(enc_channels, use_checkpoint, use_global)
        
        if self.for_train:
            self.STN = SpatialTransformer_block(mode='bilinear')

    def forward(self, moving, fixed, feat_m_raw, feat_f_raw):
        # Step 1: 提取图像 Encoder 特征 (R类)
        f_enc = self.Encoder(fixed)
        m_enc = self.Encoder(moving)

        # Step 2: 提取局部语义 (S_Local)
        # 每一个尺度都有自己对应的专家特征
        sf20 = self.adapter_20(feat_f_raw[0], f_enc[3].shape[2:]) 
        sm20 = self.adapter_20(feat_m_raw[0], m_enc[3].shape[2:])
        sf40 = self.adapter_40(feat_f_raw[0], f_enc[2].shape[2:]) 
        sm40 = self.adapter_40(feat_m_raw[0], m_enc[2].shape[2:])
        sf80 = self.adapter_80(feat_f_raw[1], f_enc[1].shape[2:]) 
        sm80 = self.adapter_80(feat_m_raw[1], m_enc[1].shape[2:])
        sf160 = self.adapter_160(feat_f_raw[2], f_enc[0].shape[2:]) 
        sm160 = self.adapter_160(feat_m_raw[2], m_enc[0].shape[2:])

        sam_f_list = [sf20, sf40, sf80, sf160]
        sam_m_list = [sm20, sm40, sm80, sm160]

        # Step 3: 锁定全局锚点 (G类)
        # 我们使用 20 尺度下由 768 维特征生成的强语义作为全局导航
        global_sf = sf20
        global_sm = sm20

        # Step 4: 运行 Transformer 解码器
        flow = self.Reg_Decoder(m_enc, f_enc, sam_f_list, sam_m_list, global_sf, global_sm)
        
        if self.for_train:
            return flow, self.STN(moving, flow)
        return flow