# 配准+分割。  
# 先不用任何注意力机制解耦
# 对于两条分支解码器，不单单返回一个分割结果，同时把每一层的特征返回，在配准解码的时候加到里边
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

# network
class Net(nn.Module):
    
    def __init__(self, 
                 in_channels: int = 1, 
                 enc_channels: int = 8, 
                 for_train: bool = False,
                 use_checkpoint: bool = False, 
                 batchnorm: bool = True):
        super().__init__()
        self.for_train = for_train
        self.Encoder = encoder(in_channels=in_channels,
                                    channel_num=enc_channels,
                                    batchnorm=batchnorm)
        self.Reg_Decoder = Registration_decoder(in_channels=in_channels,
                                     channel_num=enc_channels,
                                     use_checkpoint = use_checkpoint, 
                                     batchnorm=batchnorm)
        self.Mor_Decoder = Morphology_decoder(in_channels=in_channels,
                                     channel_num=enc_channels,
                                     use_checkpoint=use_checkpoint, 
                                     batchnorm=batchnorm)
        
        if for_train:
            self.STN = SpatialTransformer_block(mode='bilinear')
            self.NearSTN = SpatialTransformer_block(mode='nearest')
    def forward(self,moving,fixed):

        fix_enc = self.Encoder(fixed)
        mov_enc = self.Encoder(moving)
        
        mseg_feat = self.Mor_Decoder(mov_enc)
        fseg_feat = self.Mor_Decoder(fix_enc)
        
        
        flow_1 = self.Reg_Decoder(mov_enc,fix_enc,fseg_feat,mseg_feat)
        if self.for_train:

            warped1 = self.STN(moving, flow_1)
            return flow_1,warped1
        else:
            return flow_1
  
# encoder  
class encoder(nn.Module):
    
    def __init__(self, 
                 in_channels: int,
                 channel_num: int,
                 batchnorm: bool = True):
        super().__init__()
        
        self.conv_1 = Conv_block(in_channels, channel_num*2, batchnorm=batchnorm)
        self.conv_2 = Conv_block(channel_num*2, channel_num*4, batchnorm=batchnorm)
        self.conv_3 = Conv_block(channel_num*4, channel_num*4, batchnorm=batchnorm)
        self.conv_4 = Conv_block(channel_num*4, channel_num*8, batchnorm=batchnorm)
        self.conv_5 = Conv_block(channel_num*8, channel_num*8, batchnorm=batchnorm)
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
    
    
class Morphology_decoder(nn.Module):
    def __init__(self, 
                 in_channels: int,
                 channel_num: int,
                 use_checkpoint: bool = False, 
                 batchnorm: bool = True):
        super().__init__()

        self.conv_1 = Conv_block(channel_num*8+channel_num*8, channel_num*8, batchnorm=batchnorm)  
        self.conv_2 = Conv_block(channel_num*8+channel_num*4, channel_num*4, batchnorm=batchnorm)
        self.conv_3 = Conv_block(channel_num*4+channel_num*4, channel_num*4, batchnorm=batchnorm)
        self.conv_4 = Conv_block(channel_num*4+channel_num*2, channel_num*2, batchnorm=batchnorm)
        
        self.seghead = SegHead_block(channel_num*2, 4, use_checkpoint)
        
        self.att1 = att_segmentation(channel_num*8,channel_num*8,channel_num*8)
        self.att2 = att_segmentation(channel_num*8,channel_num*4,channel_num*4)
        self.att3 = att_segmentation(channel_num*4,channel_num*4,channel_num*4)
        self.att4 = att_segmentation(channel_num*4,channel_num*2,channel_num*2)
        
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.softmax = nn.Softmax(dim=1)
      
        
    def forward(self,x_enc):
        # y = self.SE(x_enc[-1])
        y = self.upsample(x_enc[-1])    # 1,64,10,,,->1,64,20,,,
        y1 = self.att1(y,x_enc[-2])
        
        # y = torch.cat([y,x_enc[-2]],dim=1)   # 1,128,20,,
        # y1 = self.conv_1(y)   # 1,64,20,,
        
        y = self.upsample(y1)   # 1,64,40,,
        y2 = self.att2(y,x_enc[-3])
        
        # y = torch.cat([y,x_enc[-3]],dim=1)  # 1,96,40,,
        # y2 = self.conv_2(y)   # 1,32,40,,
        
        y = self.upsample(y2)   # 1,32,80,,
        y3 = self.att3(y,x_enc[-4])
        
        # y = torch.cat([y,x_enc[-4]],dim=1)   # 1,64,80,,
        # y3 = self.conv_3(y)   # 1,32,80,,,
        
        y = self.upsample(y3)   # 1,32,160,,
        y4 = self.att4(y,x_enc[-5])
        
        # y = torch.cat([y,x_enc[-5]],dim=1)   # 1,48,160,,
        # y4 = self.conv_4(y)   # 1,16,160,,
        
        feat = [y1, y2, y3, y4]
        return feat

class Registration_decoder(nn.Module):
    def __init__(self, 
                 in_channels: int,
                 channel_num: int,
                 use_checkpoint: bool = False,
                 batchnorm: bool = True):
        super().__init__()

        self.conv_5 = Conv_block(channel_num*8+channel_num*8, channel_num*8, batchnorm=batchnorm)
        # self.conv_4 = Conv_block(channel_num*12+channel_num*12+channel_num*16, channel_num*4, batchnorm=batchnorm)
        # self.conv_3 = Conv_block(channel_num*4+channel_num*4+channel_num*4+channel_num*8, channel_num*4, batchnorm=batchnorm)
        # self.conv_2 = Conv_block(channel_num*4+channel_num*4+channel_num*4+channel_num*4, channel_num*2, batchnorm=batchnorm)
        # self.conv_1 = Conv_block(channel_num*2+channel_num*2+channel_num*2 + 2+channel_num*2, channel_num*2, batchnorm=batchnorm)
        
        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2,mode='trilinear')
        self.STN = SpatialTransformer_block(mode='bilinear')
        
        self.Sample = Sample_block()
        self.Integration = Integration_block(int_steps=7)
        self.reghead_5 = RegHead_block(channel_num*8, use_checkpoint)
        self.reghead_4 = RegHead_block(channel_num*4, use_checkpoint)
        self.reghead_3 = RegHead_block(channel_num*4, use_checkpoint)
        self.reghead_2 = RegHead_block(channel_num*2, use_checkpoint)
        self.reghead_1 = RegHead_block(channel_num*2, use_checkpoint)
        
        self.att4 = att_registration(channel_num*8,channel_num*4)
        self.att3 = att_registration(channel_num*4,channel_num*4)
        self.att2 = att_registration(channel_num*4,channel_num*2)
        self.att1 = att_registration(channel_num*2,channel_num*2)
        
   
        
        
    def forward(self,m_enc,f_enc,fseg_feat,mseg_feat):
        x_fix_1, x_fix_2, x_fix_3, x_fix_4, x_fix_5 = f_enc
        x_mov_1, x_mov_2, x_mov_3, x_mov_4, x_mov_5 = m_enc
        
        # step1
        x5 = torch.cat([x_fix_5,x_mov_5],dim=1)   # 1,128,10,,,
        # x5 = self.SE(x5)
   
        
        y5 = self.conv_5(x5)   # 1,64,10,,
        svf_mean_5,svf_sigma_5 = self.reghead_5(y5)
        SVF_5 = self.Sample(svf_mean_5, svf_sigma_5)
        flow_5 = self.Integration(SVF_5) # 1,3,10,
     
        # step2
        flow_5_up = self.ResizeTransformer(flow_5)  # 1,3,20,,
        x_mov_4 = self.STN(x_mov_4,flow_5_up)   # 1,64,20,,
        
        y = self.upsample(y5)  # 1,64,20,,
        
        # y = torch.cat([y,x_fix_4,x_mov_4,fseg_feat[0],mseg_feat[0]],dim=1)   # 1,192,20,,
        # y4 = self.conv_4(y)   # 1,32,20,,
        
        y4 = self.att4(y,x_fix_4,x_mov_4,fseg_feat[0],mseg_feat[0])    # 64,64.64.64,64
        
        
        
        svf_mean_4,svf_sigma_4 = self.reghead_4(y4)
        SVF_4 = self.Sample(svf_mean_4, svf_sigma_4)
        x = self.Integration(SVF_4) # 1,3,10,
        
        flow_4 = x + self.STN(flow_5_up,x)
        # flow_4 = x + flow_5_up
        
        # step3
        flow_4_up = self.ResizeTransformer(flow_4)
        x_mov_3 = self.STN(x_mov_3,flow_4_up)
        
        y = self.upsample(y4)   # 1,32,40,,
        
        # y = torch.cat([y,x_fix_3,x_mov_3,fseg_feat[1],mseg_feat[1]],dim=1)   # 1,96,40,,
        # y3 = self.conv_3(y)   # 1,32,40,,
        y3 = self.att3(y,x_fix_3,x_mov_3,fseg_feat[1],mseg_feat[1])
        
        svf_mean_3,svf_sigma_3 = self.reghead_3(y3)
        SVF_3 = self.Sample(svf_mean_3, svf_sigma_3)
        x = self.Integration(SVF_3) # 1,3,10,
        # flow_3 = x + flow_4_up
        flow_3 = x + self.STN(flow_4_up,x)
        
        # step4
        flow_3_up = self.ResizeTransformer(flow_3)
        x_mov_2 = self.STN(x_mov_2,flow_3_up)
        
        y = self.upsample(y3)   # 1,32,80,,
        
        # y = torch.cat([y,x_fix_2,x_mov_2,fseg_feat[2],mseg_feat[2]],dim=1)   # 1,96,80,,
        # y2 = self.conv_2(y)    # 1,16,80,,
        y2 = self.att2(y,x_fix_2,x_mov_2,fseg_feat[2],mseg_feat[2])
                
        svf_mean_2,svf_sigma_2 = self.reghead_2(y2)
        SVF_2 = self.Sample(svf_mean_2, svf_sigma_2)
        x = self.Integration(SVF_2) # 1,3,10,
        # flow_2 = x + flow_3_up
        flow_2 = x + self.STN(flow_3_up,x)
        # step5
        
        
        flow_2_up = self.ResizeTransformer(flow_2)
        x_mov_1 = self.STN(x_mov_1,flow_2_up)
        
        y = self.upsample(y2)  # 1,16,160,,
        # y = torch.cat([y,x_fix_1,x_mov_1,pre_fix_seg_argmax,pre_mov_seg_argmax,fseg_feat[3],mseg_feat[3]],dim=1)  # 1,48,160,,
        # y1 = self.conv_1(y)  # 1,16,160,,
        y1 = self.att1(y,x_fix_1,x_mov_1,fseg_feat[3],mseg_feat[3])
       
        
        svf_mean_1,svf_sigma_1 = self.reghead_1(y1)
        SVF_1 = self.Sample(svf_mean_1, svf_sigma_1)
        x = self.Integration(SVF_1) # 1,3,10,
        # flow_1 = x + flow_2_up
        flow_1 = x + self.STN(flow_2_up,x)
        
        return flow_1
        
     
class Sample_block(nn.Module):
    
    def __init__(self):
        super().__init__()

    def forward(self, mean, sigma):

        noise = torch.normal(torch.zeros(mean.shape), torch.ones(mean.shape)).to(mean.device)   # torch.normal()从给定均值和方差的正态分布中抽取随机数
        x_out = mean + torch.exp(sigma/2.0) * noise    
        
        return x_out
    
class Integration_block(nn.Module):
    
    def __init__(self, int_steps=7):
        super().__init__()
        self.int_steps = int_steps

    def forward(self, Velocity):
        shape = Velocity.shape[2:]

        vectors = [torch.arange(0, s) for s in shape]
        grids = torch.meshgrid(vectors)
        # grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)
        grid = grid.to(Velocity.device)
        
        flow = Velocity / (2.0 ** self.int_steps)
        for _ in range(self.int_steps):
            new_locs = grid + flow
            for i in range(len(shape)):
                new_locs[:,i] = 2*(new_locs[:,i]/(shape[i]-1) - 0.5)

            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2,1,0]]
            flow = flow + nnf.grid_sample(flow, new_locs, align_corners=True, mode='bilinear')

        return flow
    
class RegHead_block(nn.Module):
    
    def __init__(self, 
                 in_channels: int, 
                 use_checkpoint: bool = False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        
        self.Conv = nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=1,padding=1)
        self.LeakyReLU = nn.LeakyReLU(0.2)
        self.Norm = nn.InstanceNorm3d(in_channels)
        
        self.mean_head = nn.Conv3d(in_channels, 3, kernel_size=3, stride=1,padding=1)
        self.mean_head.weight = nn.Parameter(Normal(0, 1e-5).sample(self.mean_head.weight.shape))
        self.mean_head.bias = nn.Parameter(torch.zeros(self.mean_head.bias.shape))
 
        self.sigma_head = nn.Conv3d(in_channels, 3, kernel_size=3, stride=1,padding=1)
        self.sigma_head.weight = nn.Parameter(Normal(0, 1e-10).sample(self.sigma_head.weight.shape))
        self.sigma_head.bias = nn.Parameter(torch.full(self.sigma_head.bias.shape, -10.0))
    
    def Reg_forward(self, x_in):
        
        x = self.Conv(x_in)
        x = self.LeakyReLU(x)
        x = self.Norm(x)   # F9fuse
        
        Velocity_mean = self.mean_head(x)
        Velocity_sigma = self.sigma_head(x)
        
        return Velocity_mean, Velocity_sigma
    
    def forward(self, x_in):
        
        if self.use_checkpoint and x_in.requires_grad:
            Velocity_mean, Velocity_sigma = checkpoint.checkpoint(self.Reg_forward, x_in)
        else:
            Velocity_mean, Velocity_sigma = self.Reg_forward(x_in)
        
        return Velocity_mean, Velocity_sigma     
    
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
    def __init__(self, in_channels, out_channels,kernal_size=3, stride=1, padding=1, alpha=0.2, batchnorm = True):
        super().__init__()
        self.batchnorm = batchnorm
        self.conv_fn = nn.Conv3d(in_channels, out_channels, kernal_size, stride, padding)
        self.bn_fn = nn.BatchNorm3d(out_channels)
        self.acti_fn = nn.LeakyReLU(alpha)
        self.Norm_1 = nn.InstanceNorm3d(out_channels)
        
    def forward(self, x):
        batchnorm = self.batchnorm
        if batchnorm:
            out = self.conv_fn(x)
            out = self.acti_fn(out)
            out = self.Norm_1(out)
        else:
            out = self.conv_fn(x)
            out = self.acti_fn(out)
        return out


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
                 use_checkpoint: bool = False):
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
    

#############################################
##############   att      ###################



class att_registration(nn.Module):
    def __init__(self, channel,out_channel):
        super().__init__()
        
      
        self.conv_in = nn.Conv3d(channel*5, channel, kernel_size=3, stride=1, padding=1)
        self.acti_fn = nn.LeakyReLU(0.2)
        
        self.weight_Fuse = nn.Parameter(torch.ones(1, requires_grad=True))
        self.weight_R_f = nn.Parameter(torch.ones(1, requires_grad=True))
        self.weight_R_m = nn.Parameter(torch.ones(1, requires_grad=True))
        self.weight_S_f = nn.Parameter(torch.ones(1, requires_grad=True))
        self.weight_S_m = nn.Parameter(torch.ones(1, requires_grad=True))
        
        self.conv3 = nn.Conv3d(channel,channel,kernel_size=3,stride=1,padding='same')
        self.conv5 = nn.Conv3d(channel,channel,kernel_size=5,stride=1,padding='same')
        self.conv7 = nn.Conv3d(channel,channel,kernel_size=7,stride=1,padding='same')
        
        # self.pooling = AdvancedPoolingAttention(channel,size)
        
        self.conv_cat = nn.Conv3d(channel*3,out_channel,kernel_size=1)
        
        # self.conv_out = nn.Conv3d(channel*2, out_channel, kernel_size=1)
        self.Norm = nn.InstanceNorm3d(out_channel)
        
    def forward(self,Fuse,R_f,R_m,S_f,S_m):   
        
        initial  = torch.cat([Fuse*self.weight_Fuse,R_f*self.weight_R_f,R_m*self.weight_R_m,S_f*self.weight_S_f,S_m*self.weight_S_m],dim=1)
        initial = self.conv_in(initial)
        initial = self.acti_fn(initial)
        
        initial_3 = self.conv3(initial)
        # initial_3 = self.pooling(initial_3)
        
        initial_5 = self.conv5(initial)
        # initial_5 = self.pooling(initial_5)
        
        initial_7 = self.conv7(initial)
        # initial_7 = self.pooling(initial_7)
        
        initial_cat= torch.cat([initial_3,initial_5,initial_7],dim=1)
        
        initial_cat = self.conv_cat(initial_cat)

        out = initial_cat + initial
        out = self.acti_fn(out)
        out = self.Norm(out)
        
        return out
 
 
class att_segmentation(nn.Module):
    def __init__(self, channel_fuse,channel_senc,out_channel):
        super().__init__()
        
        
        self.conv_in = nn.Conv3d(channel_fuse+channel_senc, out_channel, kernel_size=3, stride=1, padding=1)
        self.acti_fn = nn.LeakyReLU(0.2)
        
        self.weight_Fuse = nn.Parameter(torch.ones(1, requires_grad=True))
        self.weight_S_enc = nn.Parameter(torch.ones(1, requires_grad=True))
        
        
        self.conv3 = nn.Conv3d(out_channel,out_channel,kernel_size=3,stride=1,padding='same')
        self.conv5 = nn.Conv3d(out_channel,out_channel,kernel_size=5,stride=1,padding='same')
        self.conv7 = nn.Conv3d(out_channel,out_channel,kernel_size=7,stride=1,padding='same')
      
        
        self.conv_cat = nn.Conv3d(out_channel*3,out_channel,kernel_size=1)
        
       
        self.Norm = nn.InstanceNorm3d(out_channel)
    
    def forward(self,Fuse,S_enc):   
        
        initial  = torch.cat([Fuse*self.weight_Fuse,S_enc*self.weight_S_enc],dim=1)
        initial = self.conv_in(initial)
        initial = self.acti_fn(initial)
        
        initial_3 = self.conv3(initial)
        initial_5 = self.conv5(initial)
        initial_7 = self.conv7(initial)
        
        initial_cat= torch.cat([initial_3,initial_5,initial_7],dim=1)
        
        initial_cat = self.conv_cat(initial_cat)

        out = initial_cat + initial
        out = self.acti_fn(out)
        out = self.Norm(out)
        
        return out
    
 
 
 
 
 
 
 
 
 
 
 
 
 
    
# class AdvancedPoolingAttention(nn.Module):
#     def __init__(self, channel,size):
#         super(AdvancedPoolingAttention, self).__init__()
#         x,y,z = size
#         self.avg_pool = nn.AdaptiveAvgPool3d((x,y,z))
#         self.max_pool = nn.AdaptiveMaxPool3d((x,y,z))
        
#         # 共享权重的卷积层用于合并平均池化和最大池化的结果
#         self.fc = nn.Sequential(
#             nn.Conv3d(2 * channel, channel, 1),
#             nn.LeakyReLU(0.2),  
#         )

#     def forward(self, x):
#         avg_out = self.avg_pool(x)
#         max_out = self.max_pool(x)
#         x = torch.cat([avg_out, max_out], dim=1)  # 将平均和最大池化结果拼接
#         x = self.fc(x)
#         return x