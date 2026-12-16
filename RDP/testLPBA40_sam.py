# # # -*- coding: utf-8 -*-
# # """
# # 动态LSDF (PyTorch 级联 - 两两随机配准测试评估脚本)
# # 完美对齐 SAM 大模型多尺度三维特征提取与融合框架
# # """

# # # python imports
# # import os
# # import glob
# # import sys
# # import time
# # import argparse
# # import re
# # import numpy as np
# # import torch
# # import torch.nn.functional as F
# # import SimpleITK as sitk

# # # internal imports
# # from write_excel import write_excel_xls_append
# # import losses_my

# # # 🌟 从您修改后的 models_sam 中导入含有大模型特征融合的 RDP 主网络与 STN
# # from models_sam import RDP, SpatialTransformer


# # # =====================================================================
# # # 大模型多尺度特征的读取和 CPU 高性能插值缩放（对齐测试高精度设计）
# # # =====================================================================
# # def load_sam_features(feature_dir, sub_name, level, device):
# #     """
# #     在数据加载阶段直接完成多尺度三维插值。
# #     输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式。
# #     """
# #     if level == 128:
# #         file_suffix = '_fused_128.pt'
# #         target_size = [80, 96, 80]    # 对应 Scale 1/2
# #         c_dim = 32
# #     elif level == 64:
# #         file_suffix = '_fused_64.pt'
# #         target_size = [40, 48, 40]    # 对应 Scale 1/4
# #         c_dim = 64
# #     else:
# #         file_suffix = '_src_32.pt'
# #         target_size = [20, 24, 20]    # 对应 Scale 1/8
# #         c_dim = 256
        
# #     try:
# #         # 1. 载入原始 PyTorch 特征，转为 float() 防止 CPU 三线性插值异常
# #         feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
        
# #         # 2. 转换为 PyTorch 标准 3D 插值布局: [Batch=S, Channel=C, Depth=D_original, Height=H, Width=W]
# #         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
# #         # 3. 使用 PyTorch 进行多尺度下采样
# #         feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
# #         # 4. 转置为 PyTorch 专用的 [D_target, S, C_target, H_target, W_target] 布局
# #         feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
        
# #         # 5. 增加 Batch 维度并送入 GPU (保持 Float32 以确保测试精度一致)
# #         feat_pytorch = feat_pytorch.unsqueeze(0).to(device).float()
# #     except Exception as e:
# #         # 特征加载失败时的全零填充
# #         feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)
        
# #     return feat_pytorch


# # def Dice(vol1, vol2, labels=None, nargout=1):
# #     if labels is None:
# #         labels = np.unique(np.concatenate((vol1, vol2)))
# #         labels = np.delete(labels, np.where(labels == 0))  # 移除背景

# #     if len(labels) == 0:
# #         return 0.0
        
# #     dicem = np.zeros(len(labels))
# #     for idx, lab in enumerate(labels):
# #         vol1l = vol1 == lab
# #         vol2l = vol2 == lab
# #         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
# #         bottom = np.sum(vol1l) + np.sum(vol2l)
# #         bottom = np.maximum(bottom, np.finfo(float).eps)  # 引入极小值防止除零
# #         dicem[idx] = top / bottom

# #     if nargout == 1:
# #         return dicem
# #     else:
# #         return (dicem, labels)


# # def make_dirs():
# #     if not os.path.exists(args.test_result):
# #         os.makedirs(args.test_result)


# # def test(get_models, args):
# #     make_dirs()
# #     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
# #     print(f"Using device: {device}")

# #     # 劫持全局的 SpatialTransformer.forward，在测试精度下进行安全的 float32 空间变换
# #     original_stn_forward = SpatialTransformer.forward
# #     def patched_stn_forward(self, src, flow):
# #         with torch.cuda.amp.autocast(enabled=False):
# #             return original_stn_forward(self, src.float(), flow.float())
# #     SpatialTransformer.forward = patched_stn_forward

# #     test_file_lst = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/image10', "*.nii.gz"))
# #     test_file_lst = sorted(test_file_lst)
# #     print("The number of test data: ", len(test_file_lst))
    
# #     model_num = len(get_models)
# #     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
# #     for a in range(0, model_num):
# #         current_model = sorted_models[a]
# #         print('\n' + '='*70)
# #         print('Current model and checkpoint: ', current_model)
# #         print('='*70)
        
# #         # 初始化模型
# #         img_size = (160, 192, 160)
# #         model = RDP(img_size, channels=16)
        
# #         # 兼容性多卡映射加载
# #         model.load_state_dict(torch.load(current_model, map_location=device))
# #         model.to(device)
# #         model.eval()
        
# #         # 初始化采样器 (Bilinear 与 Nearest)
# #         STN_img = SpatialTransformer(mode='bilinear', size=img_size).to(device)
# #         STN_img.eval()
        
# #         STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device)
# #         STN_label.eval()
        
# #         Dice_result = [] 
# #         csf_result = []
# #         gm_result = []
# #         wm_result = []
# #         NJD_result = []
        
# #         hcsf = []
# #         hgm = []
# #         hwm = []
# #         Runtime_result = []
        
# #         for file_i in test_file_lst:
# #             fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
# #             fix_name = os.path.split(file_i)[1]
# #             fix_name_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')
            
# #             fix_seg_lst = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/label10', fix_name[:3] + "*"))[0]
# #             fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
            
# #             # 🌟 动态加载 Fixed 图像样本的 SAM 大模型多尺度特征
# #             f_128 = load_sam_features(args.feature_dir, fix_name_clean, 128, device)
# #             f_64  = load_sam_features(args.feature_dir, fix_name_clean, 64, device)
# #             f_32  = load_sam_features(args.feature_dir, fix_name_clean, 32, device)
# #             fixed_feats = (f_128, f_64, f_32)
            
# #             for file_j in test_file_lst:
# #                 if file_i != file_j:
# #                     mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
# #                     mov_name = os.path.split(file_j)[1]
# #                     mov_name_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')
                    
# #                     mov_seg_lst = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/label10', mov_name[:3] + "*"))[0]
# #                     mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
                    
# #                     # 🌟 动态加载 Moving 图像样本的 SAM 大模型多尺度特征
# #                     m_128 = load_sam_features(args.feature_dir, mov_name_clean, 128, device)
# #                     m_64  = load_sam_features(args.feature_dir, mov_name_clean, 64, device)
# #                     m_32  = load_sam_features(args.feature_dir, mov_name_clean, 32, device)
# #                     moving_feats = (m_128, m_64, m_32)
                    
# #                     t = time.time()
# #                     with torch.no_grad():
# #                         # 🌟 输入带有大模型特征前向估计形变场
# #                         flow_1, warped = model(
# #                             mov_img, fix_img, 
# #                             moving_feats=moving_feats, fixed_feats=fixed_feats
# #                         )
# #                     Runtime_val = time.time() - t
                    
# #                     warp_seg1 = STN_label(mov_seg, flow_1)
# #                     warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
                    
# #                     fix_label = fix_seg.detach().cpu().numpy().squeeze()
                    
# #                     # 指标计算
# #                     Dice_val = Dice(warp_seg, fix_label)
# #                     Dice_result.append(Dice_val)
# #                     csf_result.append(Dice_val[0])
# #                     gm_result.append(Dice_val[1])
# #                     wm_result.append(Dice_val[2])
                    
# #                     h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
# #                     hcsf.append(h[0][0])
# #                     hgm.append(h[0][1])
# #                     hwm.append(h[0][2])
                    
# #                     flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
# #                     NJD_val = losses_my.Get_Ja(flow)
# #                     NJD_result.append(NJD_val)
                    
# #                     Runtime_result.append(Runtime_val)
                    
# #                     print('fix:', fix_name, 'mov:', mov_name)
# #                     print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
# #                     print('NJD: {:.3f}'.format(NJD_val))
# #                     print('Runtime: {:.3f}'.format(Runtime_val))
                    
# #                     # 🌟 显存垃圾即时回收：清除多余变量，防止循环间显存持续积累导致 OOM
# #                     del mov_img, mov_seg, m_128, m_64, m_32, moving_feats, flow_1, warped, warp_seg1
# #                     torch.cuda.empty_cache()
            
# #             # 回收固定图像特征显存
# #             del fix_img, fix_seg, f_128, f_64, f_32, fixed_feats
# #             torch.cuda.empty_cache()
            
# #         b = [[current_model, np.mean(Dice_result), np.std(Dice_result), np.mean(csf_result), np.std(csf_result), np.mean(gm_result), np.std(gm_result), np.mean(wm_result), np.std(wm_result),                    
# #                 np.mean(NJD_result), np.std(NJD_result), np.mean(hcsf), np.std(hcsf), np.mean(hgm), np.std(hgm), np.mean(hwm), np.std(hwm)]]            
        
# #         write_excel_xls_append('excel/Dice-Assd-Njd.xlsx', b)
        
# #         Dice_result = np.array(Dice_result)
# #         print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
# #         print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
# #         csf_result = np.array(csf_result)
# #         print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
# #         gm_result = np.array(gm_result)
# #         print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
# #         wm_result = np.array(wm_result)
# #         print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
# #         NJD_result = np.array(NJD_result)
# #         print('Average NJD: {:.3f} ({:.3f})'.format(np.mean(NJD_result), np.std(NJD_result)))
# #         Runtime_result = np.array(Runtime_result)
# #         print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
# #         print('-'*80 + '\n')


# # if __name__ == "__main__":
# #     # 配置要评估的模型文件夹及权重模式
# #     model_dir = 'model/LPBA40/'
# #     get_models = glob.glob(model_dir + '610.pth')
    
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--gpu", type=str, help="gpu id",
# #                     dest="gpu", default='0')
# #     parser.add_argument("--test_result", type=str, help="test_result",
# #                      dest="test_result", default="img/")
# #     # 🌟 新增：预提取的大模型特征存放路径
# #     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted SAM features",
# #                      dest="feature_dir", default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/")
# #     args = parser.parse_args()
    
# #     test(get_models, args)


# # # -*- coding: utf-8 -*-
# # """
# # 动态LSDF (PyTorch 级联 - 两两随机配准测试评估脚本)
# # 完美对齐 SAM 大模型多尺度三维特征提取与融合框架（动态全连接层兼容 + 完美兼容 NumPy 1.24+ 移除别名报错）
# # """

# # # 🌟 1. NumPy 1.24+ 兼容性热补丁：必须放在所有其他库导入的最前方，彻底根除 binary.py 报错 🌟
# # import numpy as np
# # if not hasattr(np, 'bool'):
# #     np.bool = bool
# # if not hasattr(np, 'int'):
# #     np.int = int
# # if not hasattr(np, 'float'):
# #     np.float = float

# # # python imports
# # import os
# # import glob
# # import sys
# # import time
# # import argparse
# # import re
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import SimpleITK as sitk

# # # internal imports
# # from write_excel import write_excel_xls_append
# # import losses_my

# # # 从您当前在本地的 models_sam 中导入 RDP 主网络与 STN
# # from models_sam import RDP, SpatialTransformer


# # # =====================================================================
# # # 大模型多尺度特征的读取和 CPU 高性能插值缩放
# # # =====================================================================
# # def load_sam_features(feature_dir, sub_name, level, device):
# #     """
# #     在数据加载阶段直接完成多尺度三维插值。
# #     输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式。
# #     """
# #     if level == 128:
# #         file_suffix = '_fused_128.pt'
# #         target_size = [80, 96, 80]    # 对应 Scale 1/2
# #         c_dim = 32
# #     elif level == 64:
# #         file_suffix = '_fused_64.pt'
# #         target_size = [40, 48, 40]    # 对应 Scale 1/4
# #         c_dim = 64
# #     else:
# #         file_suffix = '_src_32.pt'
# #         target_size = [20, 24, 20]    # 对应 Scale 1/8
# #         c_dim = 256
        
# #     try:
# #         # 🌟 载入原始 PyTorch 特征，转为 float() 防止 CPU 三线性插值异常
# #         feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
        
# #         # 转换为 PyTorch 标准 3D 插值布局: [Batch=S, Channel=C, Depth=D_original, Height=H, Width=W]
# #         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
# #         # 使用 PyTorch 进行多尺度下采样
# #         feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
# #         # 转置为 PyTorch 专用的 [D_target, S, C_target, H_target, W_target] 布局
# #         feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
        
# #         # 增加 Batch 维度并送入 GPU
# #         feat_pytorch = feat_pytorch.unsqueeze(0).to(device).float()
# #     except Exception as e:
# #         # 特征加载失败时的全零填充
# #         feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)
        
# #     return feat_pytorch


# # def Dice(vol1, vol2, labels=None, nargout=1):
# #     if labels is None:
# #         labels = np.unique(np.concatenate((vol1, vol2)))
# #         labels = np.delete(labels, np.where(labels == 0))  # 移除背景

# #     if len(labels) == 0:
# #         return 0.0
        
# #     dicem = np.zeros(len(labels))
# #     for idx, lab in enumerate(labels):
# #         vol1l = vol1 == lab
# #         vol2l = vol2 == lab
# #         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
# #         bottom = np.sum(vol1l) + np.sum(vol2l)
# #         bottom = np.maximum(bottom, np.finfo(float).eps)  # 引入极小值防止除零
# #         dicem[idx] = top / bottom

# #     if nargout == 1:
# #         return dicem
# #     else:
# #         return (dicem, labels)


# # def make_dirs():
# #     if not os.path.exists(args.test_result):
# #         os.makedirs(args.test_result)


# # def test(get_models, args):
# #     make_dirs()
# #     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
# #     print(f"Using device: {device}")

# #     # 劫持全局的 SpatialTransformer.forward，在测试精度下进行安全的 float32 空间变换
# #     original_stn_forward = SpatialTransformer.forward
# #     def patched_stn_forward(self, src, flow):
# #         with torch.cuda.amp.autocast(enabled=False):
# #             return original_stn_forward(self, src.float(), flow.float())
# #     SpatialTransformer.forward = patched_stn_forward

# #     test_file_lst = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/image10', "*.nii.gz"))
# #     test_file_lst = sorted(test_file_lst)
# #     print("The number of test data: ", len(test_file_lst))
    
# #     model_num = len(get_models)
# #     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
# #     for a in range(0, model_num):
# #         current_model = sorted_models[a]
# #         print('\n' + '='*70)
# #         print('Current model and checkpoint: ', current_model)
# #         print('='*70)
        
# #         # 1. 初始化模型
# #         img_size = (160, 192, 160)
# #         model = RDP(img_size, channels=16)
        
# #         # 🌟 2. 关键补丁：在加载 state_dict 之前，手动为动态自适应注意力模块实例化并注册 fc 层！
# #         # 这样可以 100% 兼容您之前用动态代码训练出的权重，直接完美导入参数而不会报错。
# #         c = 16  # channels
# #         weight_params = [
# #             (1, 2 * c, 2, 2 * c, 2 * c * 2 * 2),  # Level 1 (channels=32, in_dim=128)
# #             (2, 4 * c, 2, 4 * c, 4 * c * 2 * 2),  # Level 2 (channels=64, in_dim=256)
# #             (3, 8 * c, 2, 8 * c, 8 * c * 2 * 2),  # Level 3 (channels=128, in_dim=512)
# #         ]
        
# #         for idx, num_channels, num_features, out_channels, in_dim in weight_params:
# #             weight_layer = getattr(model.sam_fusion, f"global_weight_{idx}")
# #             mid_dim = in_dim // 2
# #             out_dim = num_features * num_channels
            
# #             # 手动在模型加载前把 fc 实例化，让 load_state_dict 能顺利找到对应的权重参数
# #             weight_layer.fc = nn.Sequential(
# #                 nn.Linear(in_dim, mid_dim),
# #                 nn.ReLU(inplace=True),
# #                 nn.Linear(mid_dim, num_channels),
# #                 nn.ReLU(inplace=True),
# #                 nn.Linear(num_channels, out_dim)
# #             )
        
# #         # 3. 兼容性多卡映射加载（此时 fc 已经就绪，不会再报 Unexpected key 错误）
# #         model.load_state_dict(torch.load(current_model, map_location=device))
# #         model.to(device)
# #         model.eval()
        
# #         # 初始化采样器 (Bilinear 与 Nearest)
# #         STN_img = SpatialTransformer(mode='bilinear', size=img_size).to(device)
# #         STN_img.eval()
        
# #         STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device)
# #         STN_label.eval()
        
# #         Dice_result = [] 
# #         csf_result = []
# #         gm_result = []
# #         wm_result = []
# #         NJD_result = []
        
# #         hcsf = []
# #         hgm = []
# #         hwm = []
# #         Runtime_result = []
        
# #         for file_i in test_file_lst:
# #             fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
# #             fix_name = os.path.split(file_i)[1]
# #             fix_name_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')
            
# #             fix_seg_lst = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/label10', fix_name[:3] + "*"))[0]
# #             fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
            
# #             # 动态加载 Fixed 图像样本的 SAM 大模型多尺度特征
# #             f_128 = load_sam_features(args.feature_dir, fix_name_clean, 128, device)
# #             f_64  = load_sam_features(args.feature_dir, fix_name_clean, 64, device)
# #             f_32  = load_sam_features(args.feature_dir, fix_name_clean, 32, device)
# #             fixed_feats = (f_128, f_64, f_32)
            
# #             for file_j in test_file_lst:
# #                 if file_i != file_j:
# #                     mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
# #                     mov_name = os.path.split(file_j)[1]
# #                     mov_name_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')
                    
# #                     mov_seg_lst = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/label10', mov_name[:3] + "*"))[0]
# #                     mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
                    
# #                     # 动态加载 Moving 图像样本的 SAM 大模型多尺度特征
# #                     m_128 = load_sam_features(args.feature_dir, mov_name_clean, 128, device)
# #                     m_64  = load_sam_features(args.feature_dir, mov_name_clean, 64, device)
# #                     m_32  = load_sam_features(args.feature_dir, mov_name_clean, 32, device)
# #                     moving_feats = (m_128, m_64, m_32)
                    
# #                     t = time.time()
# #                     with torch.no_grad():
# #                         # 输入带有大模型特征前向估计形变场
# #                         flow_1, warped = model(
# #                             mov_img, fix_img, 
# #                             moving_feats=moving_feats, fixed_feats=fixed_feats
# #                         )
# #                     Runtime_val = time.time() - t
                    
# #                     warp_seg1 = STN_label(mov_seg, flow_1)
# #                     warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
                    
# #                     fix_label = fix_seg.detach().cpu().numpy().squeeze()
                    
# #                     # 指标计算
# #                     Dice_val = Dice(warp_seg, fix_label)
# #                     Dice_result.append(Dice_val)
# #                     csf_result.append(Dice_val[0])
# #                     gm_result.append(Dice_val[1])
# #                     wm_result.append(Dice_val[2])
                    
# #                     h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
# #                     hcsf.append(h[0][0])
# #                     hgm.append(h[0][1])
# #                     hwm.append(h[0][2])
                    
# #                     flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
# #                     NJD_val = losses_my.Get_Ja(flow)
# #                     NJD_result.append(NJD_val)
                    
# #                     Runtime_result.append(Runtime_val)
                    
# #                     print('fix:', fix_name, 'mov:', mov_name)
# #                     print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
# #                     print('NJD: {:.3f}'.format(NJD_val))
# #                     print('Runtime: {:.3f}'.format(Runtime_val))
                    
# #                     # 显存回收
# #                     del mov_img, mov_seg, m_128, m_64, m_32, moving_feats, flow_1, warped, warp_seg1
# #                     torch.cuda.empty_cache()
            
# #             # 回收固定图像特征显存
# #             del fix_img, fix_seg, f_128, f_64, f_32, fixed_feats
# #             torch.cuda.empty_cache()
            
# #         b = [[current_model, np.mean(Dice_result), np.std(Dice_result), np.mean(csf_result), np.std(csf_result), np.mean(gm_result), np.std(gm_result), np.mean(wm_result), np.std(wm_result),                    
# #                 np.mean(NJD_result), np.std(NJD_result), np.mean(hcsf), np.std(hcsf), np.mean(hgm), np.std(hgm), np.mean(hwm), np.std(hwm)]]            
        
# #         write_excel_xls_append('excel/Dice-Assd-Njd.xlsx', b)
        
# #         Dice_result = np.array(Dice_result)
# #         print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
# #         print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
# #         csf_result = np.array(csf_result)
# #         print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
# #         gm_result = np.array(gm_result)
# #         print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
# #         wm_result = np.array(wm_result)
# #         print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
# #         NJD_result = np.array(NJD_result)
# #         print('Average NJD: {:.3f} ({:.3f})'.format(np.mean(NJD_result), np.std(NJD_result)))
# #         Runtime_result = np.array(Runtime_result)
# #         print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
# #         print('-'*80 + '\n')


# # if __name__ == "__main__":
# #     # 配置要评估的模型文件夹及权重模式
# #     model_dir = 'model/LPBA40_sam/'
# #     get_models = glob.glob(model_dir + '*.pth')
    
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--gpu", type=str, help="gpu id",
# #                     dest="gpu", default='0')
# #     parser.add_argument("--test_result", type=str, help="test_result",
# #                      dest="test_result", default="img/")
# #     # 预提取的大模型特征存放路径
# #     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted SAM features",
# #                      dest="feature_dir", default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/")
# #     args = parser.parse_args()
    
# #     test(get_models, args)



# # -*- coding: utf-8 -*-
# """
# 动态LSDF (PyTorch 级联 - 两两随机配准测试评估脚本)
# 完美对接 SAM 大模型多尺度三维特征提取与融合框架（原生兼容版）
# """

# # 🌟 1. NumPy 1.24+ 兼容性热补丁（必须置顶，防止外部过时配准库报错）
# import numpy as np
# if not hasattr(np, 'bool'):
#     np.bool = bool
# if not hasattr(np, 'int'):
#     np.int = int
# if not hasattr(np, 'float'):
#     np.float = float

# # python imports
# import os
# import glob
# import sys
# import time
# import argparse
# import re
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import SimpleITK as sitk

# # internal imports
# from write_excel import write_excel_xls_append
# import losses_my

# # 从本地 models_sam 中导入 RDP 主网络与 STN
# from models_sam import RDP, SpatialTransformer


# # =====================================================================
# # 大模型多尺度特征的读取和 CPU 高性能插值缩放
# # =====================================================================
# def load_sam_features(feature_dir, sub_name, level, device):
#     """
#     在数据加载阶段直接完成多尺度三维插值。
#     输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式。
#     """
#     if level == 128:
#         file_suffix = '_fused_128.pt'
#         target_size = [80, 96, 80]    # 对应 Scale 1/2
#         c_dim = 32
#     elif level == 64:
#         file_suffix = '_fused_64.pt'
#         target_size = [40, 48, 40]    # 对应 Scale 1/4
#         c_dim = 64
#     else:
#         file_suffix = '_src_32.pt'
#         target_size = [20, 24, 20]    # 对应 Scale 1/8
#         c_dim = 256
        
#     try:
#         # 载入原始 PyTorch 特征，转为 float() 防止 CPU 三线性插值异常
#         feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
        
#         # 转换为 PyTorch 标准 3D 插值布局: [Batch=S, Channel=C, Depth=D_original, Height=H, Width=W]
#         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
#         # 使用 PyTorch 进行多尺度下采样
#         feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
#         # 转置为 PyTorch 专用的 [D_target, S, C_target, H_target, W_target] 布局
#         feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
        
#         # 增加 Batch 维度并送入 GPU
#         feat_pytorch = feat_pytorch.unsqueeze(0).to(device).float()
#     except Exception as e:
#         # 特征加载失败时的全零填充
#         feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)
        
#     return feat_pytorch


# def Dice(vol1, vol2, labels=None, nargout=1):
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))  # 移除背景

#     if len(labels) == 0:
#         return 0.0
        
#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = vol1 == lab
#         vol2l = vol2 == lab
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)  # 引入极小值防止除零
#         dicem[idx] = top / bottom

#     if nargout == 1:
#         return dicem
#     else:
#         return (dicem, labels)


# def make_dirs():
#     if not os.path.exists(args.test_result):
#         os.makedirs(args.test_result)


# def test(get_models, args):
#     make_dirs()
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")

#     # 劫持全局的 SpatialTransformer.forward，在测试精度下进行安全的 float32 空间变换
#     original_stn_forward = SpatialTransformer.forward
#     def patched_stn_forward(self, src, flow):
#         with torch.cuda.amp.autocast(enabled=False):
#             return original_stn_forward(self, src.float(), flow.float())
#     SpatialTransformer.forward = patched_stn_forward

#     test_file_lst = glob.glob(os.path.join('/data_10T/dcy/data/LPBA/test/image10', "*.nii.gz"))
#     test_file_lst = sorted(test_file_lst)
#     print("The number of test data: ", len(test_file_lst))
    
#     model_num = len(get_models)
#     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
#     for a in range(0, model_num):
#         current_model = sorted_models[a]
#         print('\n' + '='*70)
#         print('Current model and checkpoint: ', current_model)
#         print('='*70)
        
#         # 1. 原生初始化模型（不再需要手动 fc 补丁，直接完美导入！）
#         img_size = (160, 192, 160)
#         model = RDP(img_size, channels=16)
        
#         # 2. 兼容性多卡映射加载
#         model.load_state_dict(torch.load(current_model, map_location=device))
#         model.to(device)
#         model.eval()
        
#         # 初始化采样器 (Bilinear 与 Nearest)
#         STN_img = SpatialTransformer(mode='bilinear', size=img_size).to(device)
#         STN_img.eval()
        
#         STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device)
#         STN_label.eval()
        
#         Dice_result = [] 
#         csf_result = []
#         gm_result = []
#         wm_result = []
#         NJD_result = []
        
#         hcsf = []
#         hgm = []
#         hwm = []
#         Runtime_result = []
        
#         for file_i in test_file_lst:
#             fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
#             fix_name = os.path.split(file_i)[1]
#             fix_name_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')
            
#             # 增加匹配标签的安全机制，防止由于 glob 返回空值导致 IndexError
#             label_search_path = os.path.join('/data_10T/dcy/data/LPBA/test/label10', fix_name[:3] + "*")
#             matched_labels = glob.glob(label_search_path)
#             if len(matched_labels) == 0:
#                 raise FileNotFoundError(f"Error: 无法为 Fixed 图像 {fix_name} 找到相对应的 Label 标签文件！请检查路径 {label_search_path}")
#             fix_seg_lst = matched_labels[0]
#             fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
            
#             # 动态加载 Fixed 图像样本的 SAM 大模型多尺度特征
#             f_128 = load_sam_features(args.feature_dir, fix_name_clean, 128, device)
#             f_64  = load_sam_features(args.feature_dir, fix_name_clean, 64, device)
#             f_32  = load_sam_features(args.feature_dir, fix_name_clean, 32, device)
#             fixed_feats = (f_128, f_64, f_32)
            
#             for file_j in test_file_lst:
#                 if file_i != file_j:
#                     mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
#                     mov_name = os.path.split(file_j)[1]
#                     mov_name_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')
                    
#                     matched_mov_labels = glob.glob(os.path.join('/data_10T/dcy/data/LPBA/test/label10', mov_name[:3] + "*"))
#                     if len(matched_mov_labels) == 0:
#                         raise FileNotFoundError(f"Error: 无法为 Moving 图像 {mov_name} 找到相对应的 Label 标签文件！")
#                     mov_seg_lst = matched_mov_labels[0]
#                     mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
                    
#                     # 动态加载 Moving 图像样本的 SAM 大模型多尺度特征
#                     m_128 = load_sam_features(args.feature_dir, mov_name_clean, 128, device)
#                     m_64  = load_sam_features(args.feature_dir, mov_name_clean, 64, device)
#                     m_32  = load_sam_features(args.feature_dir, mov_name_clean, 32, device)
#                     moving_feats = (m_128, m_64, m_32)
                    
#                     t = time.time()
#                     with torch.no_grad():
#                         # 输入带有大模型特征前向估计形变场
#                         flow_1, warped = model(
#                             mov_img, fix_img, 
#                             moving_feats=moving_feats, fixed_feats=fixed_feats
#                         )
#                     Runtime_val = time.time() - t
                    
#                     warp_seg1 = STN_label(mov_seg, flow_1)
#                     warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
                    
#                     fix_label = fix_seg.detach().cpu().numpy().squeeze()
                    
#                     # 指标计算
#                     Dice_val = Dice(warp_seg, fix_label)
#                     Dice_result.append(Dice_val)
#                     csf_result.append(Dice_val[0])
#                     gm_result.append(Dice_val[1])
#                     wm_result.append(Dice_val[2])
                    
#                     h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
#                     hcsf.append(h[0][0])
#                     hgm.append(h[0][1])
#                     hwm.append(h[0][2])
                    
#                     flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#                     NJD_val = losses_my.Get_Ja(flow)
#                     NJD_result.append(NJD_val)
                    
#                     Runtime_result.append(Runtime_val)
                    
#                     print('fix:', fix_name, 'mov:', mov_name)
#                     print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
#                     print('NJD: {:.3f}'.format(NJD_val))
#                     print('Runtime: {:.3f}'.format(Runtime_val))
                    
#                     # 显存即时回收
#                     del mov_img, mov_seg, m_128, m_64, m_32, moving_feats, flow_1, warped, warp_seg1
#                     torch.cuda.empty_cache()
            
#             # 回收固定图像特征显存
#             del fix_img, fix_seg, f_128, f_64, f_32, fixed_feats
#             torch.cuda.empty_cache()
            
#         b = [[current_model, np.mean(Dice_result), np.std(Dice_result), np.mean(csf_result), np.std(csf_result), np.mean(gm_result), np.std(gm_result), np.mean(wm_result), np.std(wm_result),                    
#                 np.mean(NJD_result), np.std(NJD_result), np.mean(hcsf), np.std(hcsf), np.mean(hgm), np.std(hgm), np.mean(hwm), np.std(hwm)]]            
        
#         write_excel_xls_append('excel/Dice-Assd-Njd.xlsx', b)
        
#         Dice_result = np.array(Dice_result)
#         print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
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
#         print('-'*80 + '\n')


# if __name__ == "__main__":
#     # 配置要评估的模型文件夹及权重模式
#     model_dir = '/home/data_10T/dcy/RDP/model/LPBA40_sam1_qupinghua1/'
#     get_models = glob.glob(model_dir + '610.pth')
    
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, help="gpu id",
#                     dest="gpu", default='1')
#     parser.add_argument("--test_result", type=str, help="test_result",
#                      dest="test_result", default="img/")
#     # 预提取的大模型特征存放路径
#     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted SAM features",
#                      dest="feature_dir", default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result3/")
#     args = parser.parse_args()
    
#     test(get_models, args)



# python imports
import os
import glob
import time
import argparse
import re
import SimpleITK as sitk

# external imports
import torch
import torch.nn.functional as F
import numpy as np

# internal imports
from write_excel import *
import losses_my
from models_sam import RDP, SpatialTransformer


# =====================================================================
# 1. 辅助函数与 SAM 特征处理
# =====================================================================
def Dice(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))  # 剔除背景

    if len(labels) == 0:
        return 0.0
        
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)
        dicem[idx] = top / bottom

    if nargout == 1:
        return dicem
    else:
        return (dicem, labels)


def process_sam_feat(feat_pt, target_size):
    """ 转置并三维插值缩放 SAM 特征，强转 float32 防 Half 类型插值报错 """
    feat_pt = feat_pt.float()
    feat_pt = feat_pt.permute(1, 2, 0, 3, 4)  # [S, C, D, H, W]
    feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
    feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)  # [D_target, S, C, H_target, W_target]
    return feat_pytorch.unsqueeze(0)  # 增加 Batch 维 -> [1, D, S, C, H, W]


def load_sam_feats_for_subject(feature_dir, file_name, device):
    """ 载入单个样本的 3 个 SAM 特征文件并做尺寸适配 """
    base_prefix = file_name.replace('.nii.gz', '').replace('.nii', '')
    path_128 = os.path.join(feature_dir, f"{base_prefix}_fused_128.pt")
    path_64  = os.path.join(feature_dir, f"{base_prefix}_fused_64.pt")
    path_32  = os.path.join(feature_dir, f"{base_prefix}_src_32.pt")

    if not (os.path.exists(path_128) and os.path.exists(path_64) and os.path.exists(path_32)):
        raise FileNotFoundError(f"找不到特征文件:\n{path_128}\n{path_64}\n{path_32}")

    feat_128 = torch.load(path_128, map_location='cpu')
    feat_64  = torch.load(path_64,  map_location='cpu')
    feat_32  = torch.load(path_32,  map_location='cpu')

    f_128 = process_sam_feat(feat_128, [80, 96, 80]).to(device)
    f_64  = process_sam_feat(feat_64,  [40, 48, 40]).to(device)
    f_32  = process_sam_feat(feat_32,  [20, 24, 20]).to(device)

    return (f_128, f_64, f_32)


def make_dirs(test_result_dir):
    if not os.path.exists(test_result_dir):
        os.makedirs(test_result_dir)


# =====================================================================
# 2. 快速权重筛选主程序
# =====================================================================
def test_quick(args):
    make_dirs(args.test_result)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    # --- 1. 读取固定图 (Fixed Template S01) 与其 SAM 特征 ---
    print(f"Loading Fixed Template: {args.fixed_img}")
    f_img_sitk = sitk.ReadImage(args.fixed_img)
    input_fixed = torch.from_numpy(sitk.GetArrayFromImage(f_img_sitk)[np.newaxis, np.newaxis, ...]).to(device).float()
    
    f_seg_sitk = sitk.ReadImage(args.fixed_seg)
    fixed_label = sitk.GetArrayFromImage(f_seg_sitk).squeeze()

    fixed_file_name = os.path.basename(args.fixed_img)
    fixed_sam_feats = load_sam_feats_for_subject(args.feature_dir, fixed_file_name, device)

    # --- 2. 预先加载并缓存所有 Moving 图及 SAM 特征 ---
    test_file_lst = glob.glob(os.path.join(args.data_dir, "image1", "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    print(f"Found {len(test_file_lst)} moving test images. Caching SAM features...")

    moving_data_cache = []
    for mov_path in test_file_lst:
        mov_name = os.path.basename(mov_path)
        mov_img_sitk = sitk.ReadImage(mov_path)
        input_moving = torch.from_numpy(sitk.GetArrayFromImage(mov_img_sitk)[np.newaxis, np.newaxis, ...]).to(device).float()

        # 读取 Label
        label_file = glob.glob(os.path.join(args.data_dir, "label1", mov_name[:3] + "*"))[0]
        input_label = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]).to(device).float()

        # 读取并预处理 SAM 特征
        mov_sam_feats = load_sam_feats_for_subject(args.feature_dir, mov_name, device)

        moving_data_cache.append({
            'name': mov_name,
            'img': input_moving,
            'label': input_label,
            'sam_feats': mov_sam_feats
        })
    print("All moving test data cached successfully!\n")

    # --- 3. 匹配并按数字顺序排列所有的模型权重 (.pth) ---
    get_models = glob.glob(os.path.join(args.model_dir, "*.pth"))
    if len(get_models) == 0:
        raise FileNotFoundError(f"No .pth checkpoints found in {args.model_dir}")
        
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    print(f"Found {len(sorted_models)} models to evaluate.")

    # --- 4. 初始化全局组件 ---
    img_size = (160, 192, 160)
    STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device).eval()

    model = RDP(inshape=img_size, channels=16, use_checkpoint=False).to(device)

    excel_path = os.path.join(args.test_result, 'LPBA40_RDP.xlsx')

    # --- 5. 遍历评估各个 Epoch 的权重 ---
    for current_model in sorted_models:
        epoch_num = int(re.search(r'/(\d+)\.pth$', current_model).group(1))
        print(f"\n>>>> Evaluating Model Epoch: {epoch_num} ({current_model})")
        
        # 加载当前权重
        model.load_state_dict(torch.load(current_model, map_location=device))
        model.eval()

        Dice_result, csf_result, gm_result, wm_result = [], [], [], []
        NJD_result, Runtime_result = [], []

        for item in moving_data_cache:
            mov_name = item['name']
            input_moving = item['img']
            input_label = item['label']
            mov_sam_feats = item['sam_feats']

            t = time.time()
            with torch.no_grad():
                flow_1, warped = model(input_moving, input_fixed, mov_sam_feats, fixed_sam_feats)
            Runtime_val = time.time() - t

            # 变形标签
            warp_seg = STN_label(input_label, flow_1).detach().cpu().numpy().squeeze()

            # 计算 Dice
            Dice_val = Dice(warp_seg, fixed_label)
            Dice_result.append(Dice_val)
            csf_result.append(Dice_val[0])
            gm_result.append(Dice_val[1])
            wm_result.append(Dice_val[2])

            # 计算 NJD
            flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = losses_my.Get_Ja(flow)
            NJD_result.append(NJD_val)
            Runtime_result.append(Runtime_val)

        # 统计当前模型指标
        mean_dice = np.mean(Dice_result)
        std_dice = np.std(Dice_result)
        mean_csf, mean_gm, mean_wm = np.mean(csf_result), np.mean(gm_result), np.mean(wm_result)
        mean_njd = np.mean(NJD_result)
        mean_time = np.mean(Runtime_result)

        print(f"Epoch {epoch_num:3d} | Avg Dice: {mean_dice:.4f} (±{std_dice:.4f}) | CSF: {mean_csf:.4f} | GM: {mean_gm:.4f} | WM: {mean_wm:.4f} | NJD: {mean_njd:.4f}")

        # 写入 Excel
        row_data = [[
            current_model, epoch_num,
            mean_dice, std_dice,
            mean_csf, np.std(csf_result),
            mean_gm, np.std(gm_result),
            mean_wm, np.std(wm_result),
            mean_njd, np.std(NJD_result),
            mean_time
        ]]
        write_excel_xls_append(excel_path, row_data)


# =====================================================================
# 3. 参数配置与入口
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default='1', help="gpu id")
    
    # 路径配置
    parser.add_argument("--model_dir", type=str, default="model/LPBA40_sam", help="folder containing saved .pth files")
    parser.add_argument("--data_dir", type=str, default="/data_10T/dcy/data/LPBA/test", help="test data root directory")
    parser.add_argument("--feature_dir", type=str, default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result3/", help="SAM features directory")
    parser.add_argument("--test_result", type=str, default="excel/", help="output excel folder")
    
    # Fixed 模板配置
    parser.add_argument("--fixed_img", type=str, default="/data_10T/dcy/data/LPBA/test/S01.delineation.skullstripped.nii.gz", help="fixed image path")
    parser.add_argument("--fixed_seg", type=str, default="/data_10T/dcy/data/LPBA/test/S01.delineation.skullstripped_seg.nii.gz", help="fixed label path")

    args = parser.parse_args()
    test_quick(args)