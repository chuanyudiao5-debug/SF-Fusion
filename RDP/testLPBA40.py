
# # python imports
# import os
# import glob
# # external imports
# import torch
# import numpy as np
# import time
# import SimpleITK as sitk
# # internal imports
# from write_excel import *
# import argparse
# import losses_my
# import re

# from models import RDP,SpatialTransformer







# def compute_label_dice(gt, pred):
#     # 需要计算的标签类别，不包括背景和图像中不存在的区域
#     cls_lst = [1,2,3]   # 1 脑积液  2脑灰质    3脑白质   
#     dice_lst = []
#     for cls in cls_lst:
#         # 判断等于标签值的像素位置为True，否为Fasle，得到两个矩阵内元素为True或Fasle
#         # gt = [True,True,Fasle,..., True
#         #       Fasle,False,True,...,Fasle
#         #       Fasle,True,True,...,Fasle]
#         dice = losses_my.DSC(gt == cls, pred == cls)
#         dice_lst.append(dice)
#     return dice_lst


# def Dice(vol1, vol2, labels=None, nargout=1):
    
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))  # remove background

#     if len(labels)==0:
#         return 0.0
        
#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = vol1 == lab
#         vol2l = vol2 == lab
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
#         dicem[idx] = top / bottom

#     if nargout == 1:
#         # return np.mean(dicem)
#         return dicem
#     else:
#         return (dicem, labels)


# def Dice1(vol1, vol2, labels=None, nargout=1):
    
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))  # remove background

#     if len(labels)==0:
#         return 0.0
        
#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = vol1 == lab
#         vol2l = vol2 == lab
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
#         dicem[idx] = top / bottom

#     if nargout == 1:
#         return np.mean(dicem)
#         # return dicem
#     else:
#         return (dicem, labels)

# def NJD(flow):

#     D_y = (flow[:, 1:, :-1, :-1, :] - flow[:, :-1, :-1, :-1, :])
#     D_x = (flow[:, :-1, 1:, :-1, :] - flow[:, :-1, :-1, :-1, :])
#     D_z = (flow[:, :-1, :-1, 1:, :] - flow[:, :-1, :-1, :-1, :])
#     D1 = (D_x[..., 0] + 1) * ((D_y[..., 1] + 1) * (D_z[..., 2] + 1) - D_z[..., 1] * D_y[..., 2])
#     D2 = (D_x[..., 1]) * (D_y[..., 0] * (D_z[..., 2] + 1) - D_y[..., 2] * D_x[..., 0])
#     D3 = (D_x[..., 2]) * (D_y[..., 0] * D_z[..., 1] - (D_y[..., 1] + 1) * D_z[..., 0])
#     Ja_value = D1-D2+D3
    
#     return np.sum(Ja_value<0)

# def make_dirs():
#     if not os.path.exists(args.test_result):
#         os.makedirs(args.test_result)
    

# def save_image(img, ref_img, name):
#     img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
#     # img = sitk.GetImageFromArray(img)
#     img.SetOrigin(ref_img.GetOrigin())
#     img.SetDirection(ref_img.GetDirection())
#     img.SetSpacing(ref_img.GetSpacing())
#     sitk.WriteImage(img, os.path.join(args.test_result, name))

# model_dir = 'model/LPBA40/'

# def test(model_name,args):
    
#     make_dirs()
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
#     f_img = sitk.ReadImage("../data/LPBA/test/S01.delineation.skullstripped.nii.gz")
#     input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
#     input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
#     f_seg = sitk.ReadImage(os.path.join('../data/LPBA/test', "S01.delineation.skullstripped_seg.nii.gz"))
#     fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
#     fixed_label = torch.from_numpy(fixed_label).to(device).float()

    
#     test_file_lst = glob.glob(os.path.join('../data/LPBA/test/image1', "*.nii.gz"))
#     print("The number of test data: ", len(test_file_lst))
#     model_num = len(get_models)
#     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
#     img_size = (160,192,160)
#     for a in range(0,model_num):
#         current_model = sorted_models[a]
#         print('current model and i: ', current_model)
        
#          # prepare model
#         model = RDP(img_size, channels=16)
#         model.load_state_dict(torch.load(current_model,map_location='cuda:1'))
#         model.to(device)
#         model.eval()
        
#         # transfer model
#         STN_img = SpatialTransformer(mode='bilinear',size=img_size)  
#         STN_img.to(device)
#         STN_img.eval()
        
#         STN_label = SpatialTransformer(mode='nearest',size=img_size)  
#         STN_label.to(device)
#         STN_label.eval()
        
#         Dice_result = [] 
#         csf_result = []
#         gm_result = []
#         wm_result = []
#         NJD_result = []
   
      
#         Runtime_result = []
        
#         for file in test_file_lst:
#             name = os.path.split(file)[1]
#             input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
#             input_moving = torch.from_numpy(input_moving).to(device).float()
            
#             label_file = glob.glob(os.path.join('../data/LPBA/test/label1', name[:3] + "*"))[0]
#             input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
#             input_label = torch.from_numpy(input_label).to(device).float()   
            
            
#             total_params = sum(p.numel() for p in model.parameters())
#             print(f"total parameters: {total_params}")
            
#             t = time.time()
#             with torch.no_grad():
#                 flow_1,warped= model(input_moving,input_fixed)
#             Runtime_val = time.time() - t
            
          
#             warp_seg = STN_label(input_label, flow_1)
#             warp_seg11 = warp_seg
#             warp_seg = warp_seg.detach().cpu().numpy().squeeze()
#             fix_seg = fixed_label.detach().cpu().numpy().squeeze()
#             mov_seg = input_label.detach().cpu().numpy().squeeze()
            
#             Dice_val = Dice(warp_seg, fix_seg)
#             Dice_result.append(Dice_val)
#             csf_result.append(Dice_val[0])
#             gm_result.append(Dice_val[1])
#             wm_result.append(Dice_val[2])
            
            
#             flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#             NJD_val = losses_my.Get_Ja(flow)
#             NJD_result.append(NJD_val)
        
            
#             Runtime_result.append(Runtime_val)
            
#             print('name:',name)
#             print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
#             print('NJD: {:.3f}'.format(NJD_val))
#             print('Runtime: {:.3f}'.format(Runtime_val))
            
#             b = [[current_model,name,np.mean(Dice_result),np.std(Dice_result)                  
#                 ]]
#             write_excel_xls_append('RDP.xlsx',b)
         
#             # if '07' in file:  
#             #         save_image(flow_1.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "LPBA40_RDP_flow.nii.gz")
#             #         save_image(warped, f_img, "LPBA40_RDP_warped.nii.gz")       
#             #         save_image(warp_seg11, f_img, "LPBA40_RDP_warpedlabel.nii.gz") 
#             # del flow,warped  
          
#         # b = [[current_model,np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
#         #     np.mean(NJD_result),np.std(NJD_result)]]  
      
#         # write_excel_xls_append('excel/LPBA40_RDP.xlsx',b)
        
#         Dice_result = np.array(Dice_result)
#         print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
#         csf_result = np.array(csf_result)
#         print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
#         gm_result = np.array(gm_result)
#         print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
#         wm_result = np.array(wm_result)
#         print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
#         NJD_result = np.array(NJD_result)
#         print('Average NJD: {:.3f} ({:.3f})'.format(np.mean(NJD_result), np.std(NJD_result)))
#         Runtime_result = np.array(Runtime_result)
#         print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        
        
# if __name__ == "__main__":
    
#         get_models = glob.glob(model_dir + '610.pth')
#         parser = argparse.ArgumentParser()
#         parser.add_argument("--gpu", type=str, help="gpu id",
#                         dest="gpu", default='1')
#         parser.add_argument("--test_result", type=str, help="test_result",
#                          dest="test_result", default="img/LPBA40_RDP")
#         args = parser.parse_args()
#         test(get_models,args)



# -*- coding: utf-8 -*-
"""
动态LSDF (PyTorch 级联 - Atlas单模板配准测试评估脚本)
严格对齐 SimpleITK [Z, Y, X] 空间轴并完美对齐大模型特征。
一次性预加载 S01 模板大模型特征，极大加快测试评估效率。
"""

# 🌟 1. NumPy 1.24+ 兼容性热补丁：必须放在所有其他库导入的最前方，彻底根除 binary.py 报错 🌟
import numpy as np
if not hasattr(np, 'bool'):
    np.bool = bool
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float

# python imports
import os
import glob
import sys
import time
import argparse
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
import SimpleITK as sitk

# internal imports
from write_excel import write_excel_xls_append
import losses_my

# 从您当前在本地的 models_sam 中导入 RDP 主网络与 STN
from models_sam import RDP, SpatialTransformer


# =====================================================================
# 大模型多尺度特征的读取和 CPU 高性能插值缩放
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
        # 载入原始 PyTorch 特征，转为 float() 防止 CPU 三线性插值异常
        feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
        
        # 转换为 PyTorch 标准 3D 插值布局: [Batch=S, Channel=C, Depth=D_original, Height=H, Width=W]
        feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
        # 使用 PyTorch 进行多尺度下采样
        feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
        # 转置为 PyTorch 专用的 [D_target, S, C_target, H_target, W_target] 布局
        feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
        
        # 增加 Batch 维度并送入 GPU
        feat_pytorch = feat_pytorch.unsqueeze(0).to(device).float()
    except Exception as e:
        # 特征加载失败时的全零填充
        feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)
        
    return feat_pytorch


def Dice(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))  # 移除背景

    if len(labels) == 0:
        return 0.0
        
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)  # 引入极小值防止除零
        dicem[idx] = top / bottom

    if nargout == 1:
        return dicem
    else:
        return (dicem, labels)


def make_dirs():
    if not os.path.exists(args.test_result):
        os.makedirs(args.test_result)


def test(get_models, args):
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 劫持全局的 SpatialTransformer.forward，在测试精度下进行安全的 float32 空间变换
    original_stn_forward = SpatialTransformer.forward
    def patched_stn_forward(self, src, flow):
        with torch.cuda.amp.autocast(enabled=False):
            return original_stn_forward(self, src.float(), flow.float())
    SpatialTransformer.forward = patched_stn_forward

    # 🌟 2. 读取 Fixed 图像模板 S01 (对齐 [Z, Y, X] 轴向)
    f_img = sitk.ReadImage("/home/chaosuan/dcy/data/LPBA/test/S01.delineation.skullstripped.nii.gz")
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
    f_seg = sitk.ReadImage(os.path.join('/home/chaosuan/dcy/data/LPBA/test', "S01.delineation.skullstripped_seg.nii.gz"))
    fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
    fixed_label = torch.from_numpy(fixed_label).to(device).float()

    # 🌟 3. 在循环外部一次性预加载并缩放 S01 固定图像的大模型 3D 特征 (极大加快推理速度)
    print("Preloading S01 Fixed Atlas large-model features...")
    fixed_sub_name = "S01.delineation.skullstripped"
    f_128 = load_sam_features(args.feature_dir, fixed_sub_name, 128, device)
    f_64  = load_sam_features(args.feature_dir, fixed_sub_name, 64, device)
    f_32  = load_sam_features(args.feature_dir, fixed_sub_name, 32, device)
    fixed_feats = (f_128, f_64, f_32)

    test_file_lst = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/image1', "*.nii.gz"))
    print("The number of test data: ", len(test_file_lst))
    
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    img_size = (160, 192, 160)
    
    for a in range(0, model_num):
        current_model = sorted_models[a]
        print('\n' + '='*70)
        print('Current model and checkpoint: ', current_model)
        print('='*70)
        
        # 初始化主网络
        model = RDP(img_size, channels=16)
        
        # 🌟 4. 动态注册兼容性补丁：手动在测试脚本中构造全连接层，以支持加载您的历史权重 [1]
        c = 16  # channels
        weight_params = [
            (1, 2 * c, 2, 2 * c, 2 * c * 2 * 2),  # Level 1
            (2, 4 * c, 2, 4 * c, 4 * c * 2 * 2),  # Level 2
            (3, 8 * c, 2, 8 * c, 8 * c * 2 * 2),  # Level 3
        ]
        for idx, num_channels, num_features, out_channels, in_dim in weight_params:
            weight_layer = getattr(model.sam_fusion, f"global_weight_{idx}")
            mid_dim = in_dim // 2
            out_dim = num_features * num_channels
            weight_layer.fc = nn.Sequential(
                nn.Linear(in_dim, mid_dim),
                nn.ReLU(inplace=True),
                nn.Linear(mid_dim, num_channels),
                nn.ReLU(inplace=True),
                nn.Linear(num_channels, out_dim)
            )
            
        model.load_state_dict(torch.load(current_model, map_location=device))
        model.to(device)
        model.eval()
        
        # 初始化采样器 (Bilinear 与 Nearest)
        STN_img = SpatialTransformer(mode='bilinear', size=img_size).to(device)
        STN_img.eval()
        
        STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device)
        STN_label.eval()
        
        Dice_result = [] 
        csf_result = []
        gm_result = []
        wm_result = []
        NJD_result = []
        Runtime_result = []
        
        for file in test_file_lst:
            name = os.path.split(file)[1]
            name_clean = name.replace('.nii.gz', '').replace('.nii', '')
            
            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()
            
            label_file = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/label1', name[:3] + "*"))[0]
            input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()   
            
            # 🌟 5. 动态加载当前 Moving 样本的 SAM 三维特征
            m_128 = load_sam_features(args.feature_dir, name_clean, 128, device)
            m_64  = load_sam_features(args.feature_dir, name_clean, 64, device)
            m_32  = load_sam_features(args.feature_dir, name_clean, 32, device)
            moving_feats = (m_128, m_64, m_32)
            
            t = time.time()
            with torch.no_grad():
                # 🌟 输入大模型特征估计形变场
                flow_1, warped = model(
                    input_moving, input_fixed,
                    moving_feats=moving_feats, fixed_feats=fixed_feats
                )
            Runtime_val = time.time() - t
            
            warp_seg = STN_label(input_label, flow_1)
            warp_seg = warp_seg.detach().cpu().numpy().squeeze()
            fix_seg = fixed_label.detach().cpu().numpy().squeeze()
            
            Dice_val = Dice(warp_seg, fix_seg)
            Dice_result.append(Dice_val)
            csf_result.append(Dice_val[0])
            gm_result.append(Dice_val[1])
            wm_result.append(Dice_val[2])
            
            flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = losses_my.Get_Ja(flow)
            NJD_result.append(NJD_val)
            
            Runtime_result.append(Runtime_val)
            
            print('name:', name)
            print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
            print('NJD: {:.3f}'.format(NJD_val))
            print('Runtime: {:.3f}'.format(Runtime_val))
            
            b = [[current_model, name, np.mean(Dice_result), np.std(Dice_result)]]
            write_excel_xls_append('RDP.xlsx', b)
            
            # 🌟 显存垃圾即时回收：清除多余变量，防止循环间显存持续积累
            del input_moving, input_label, m_128, m_64, m_32, moving_feats, flow_1, warped, warp_seg
            torch.cuda.empty_cache()
            
        Dice_result = np.array(Dice_result)
        print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
        print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
        csf_result = np.array(csf_result)
        print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
        gm_result = np.array(gm_result)
        print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
        wm_result = np.array(wm_result)
        print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
        NJD_result = np.array(NJD_result)
        print('Average NJD: {:.3f} ({:.3f})'.format(np.mean(NJD_result), np.std(NJD_result)))
        Runtime_result = np.array(Runtime_result)
        print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        print('-'*80 + '\n')
        
        # 清除固定大特征缓存
        del f_128, f_64, f_32
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # 配置要评估的模型文件夹及权重模式
    model_dir = 'model/LPBA40/'
    get_models = glob.glob(model_dir + '800.pth')
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id",
                    dest="gpu", default='0')
    parser.add_argument("--test_result", type=str, help="test_result",
                     dest="test_result", default="img/LPBA40_RDP")
    # 预提取的大模型特征存放路径
    parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted SAM features",
                     dest="feature_dir", default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/")
    args = parser.parse_args()
    test(get_models, args)