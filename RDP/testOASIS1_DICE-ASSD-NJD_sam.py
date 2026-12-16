# # # # python imports
# # # import os
# # # import glob
# # # import time
# # # import argparse
# # # import re
# # # import SimpleITK as sitk

# # # # external imports
# # # import torch
# # # import torch.nn.functional as F
# # # import numpy as np

# # # # 🌟 修复 NumPy 1.24+ 删除了 np.bool 导致的 AttributeError
# # # if not hasattr(np, 'bool'):
# # #     np.bool = bool
# # # if not hasattr(np, 'float'):
# # #     np.float = float

# # # # internal imports
# # # from write_excel import *
# # # import losses_my
# # # from models_sam import RDP, SpatialTransformer


# # # # =====================================================================
# # # # 1. 辅助函数与 SAM 特征加载器
# # # # =====================================================================
# # # def Dice(vol1, vol2, labels=[1, 2, 3], nargout=1):
# # #     """ 计算指定类别的 Dice（OASIS1: 1:CSF, 2:GM, 3:WM） """
# # #     if labels is None:
# # #         labels = np.unique(np.concatenate((vol1, vol2)))
# # #         labels = np.delete(labels, np.where(labels == 0))  # remove background

# # #     if len(labels) == 0:
# # #         return 0.0
        
# # #     dicem = np.zeros(len(labels))
# # #     for idx, lab in enumerate(labels):
# # #         vol1l = (vol1 == lab)
# # #         vol2l = (vol2 == lab)
# # #         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
# # #         bottom = np.sum(vol1l) + np.sum(vol2l)
# # #         bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
# # #         dicem[idx] = top / bottom

# # #     if nargout == 1:
# # #         return dicem
# # #     else:
# # #         return (dicem, labels)


# # # def process_sam_feat(feat_pt, target_size):
# # #     """ 对单个 SAM 特征进行转置与 3D 插值缩放，并防止 Half 类型插值报错 """
# # #     feat_pt = feat_pt.float()  # 转 Float32 防止 CPU/GPU 插值 Half 报错
    
# # #     # 🌟 维度纠偏：若是 6 维则先降回 5 维 [D, S, C, H, W]
# # #     if feat_pt.dim() == 6:
# # #         feat_pt = feat_pt.squeeze(0)

# # #     feat_pt = feat_pt.permute(1, 2, 0, 3, 4)  # [S, C, D, H, W]
# # #     feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
# # #     feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)  # [D_target, S, C, H_target, W_target]
# # #     return feat_pytorch.unsqueeze(0)  # 增加 Batch 维 -> [1, D, S, C, H, W]


# # # def load_sam_feats_for_subject(feature_dir, file_name, device):
# # #     """ 载入单个样本的 3 个 SAM 特征文件并做尺寸适配 """
# # #     base_prefix = file_name.replace('.nii.gz', '').replace('.nii', '')
# # #     path_128 = os.path.join(feature_dir, f"{base_prefix}_fused_128.pt")
# # #     path_64  = os.path.join(feature_dir, f"{base_prefix}_fused_64.pt")
# # #     path_32  = os.path.join(feature_dir, f"{base_prefix}_src_32.pt")

# # #     if not (os.path.exists(path_128) and os.path.exists(path_64) and os.path.exists(path_32)):
# # #         raise FileNotFoundError(f"找不到特征文件:\n{path_128}\n{path_64}\n{path_32}")

# # #     # feat_128 = torch.load(path_128, map_location='cpu')
# # #     # feat_64  = torch.load(path_64,  map_location='cpu')
# # #     # feat_32  = torch.load(path_32,  map_location='cpu')

# # #     # f_128 = process_sam_feat(feat_128, [80, 96, 80]).to(device)
# # #     # f_64  = process_sam_feat(feat_64,  [40, 48, 40]).to(device)
# # #     # f_32  = process_sam_feat(feat_32,  [20, 24, 20]).to(device)
# # #     # 1. 读入内存后直接扔进 GPU
# # #     feat_128 = torch.load(path_128, map_location='cpu').to(device)
# # #     feat_64 = torch.load(path_64, map_location='cpu').to(device)
# # #     feat_32 = torch.load(path_32, map_location='cpu').to(device)

# # #     # 2. GPU 几毫秒就能完成三维插值！
# # #     f_128 = process_sam_feat(feat_128, [80, 96, 80])
# # #     f_64 = process_sam_feat(feat_64, [40, 48, 40])
# # #     f_32 = process_sam_feat(feat_32, [20, 24, 20])

# # #     # 3. 插值完成后转回 CPU 存放，防止 50 张图把显存挤爆
# # #     return (f_128.cpu(), f_64.cpu(), f_32.cpu())

# # #     # return (f_128, f_64, f_32)


# # # def make_dirs(test_result_dir):
# # #     if not os.path.exists(test_result_dir):
# # #         os.makedirs(test_result_dir, exist_ok=True)


# # # # =====================================================================
# # # # 2. 核心测试逻辑
# # # # =====================================================================
# # # def test(get_models, args):
# # #     make_dirs(args.test_result)
# # #     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
# # #     # 🌟 1. 获取 OASIS-1 测试文件列表（优先检索 image/ 目录）
# # #     test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, 'image', "*.nii.gz")))
# # #     if len(test_file_lst) == 0:
# # #         test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, "*.nii.gz")))
# # #         test_file_lst = [f for f in test_file_lst if not f.endswith('_fseg.nii.gz') and not f.endswith('_seg.nii.gz')]
    
# # #     print("The number of test data: ", len(test_file_lst))

# # #     # 🌟 2. 预先加载所有测试样本的 SAM 特征（字典缓存，大幅提速）
# # #     print("Pre-loading and downsampling SAM features...")
# # #     sam_cache = {}
# # #     for img_path in test_file_lst:
# # #         file_name = os.path.basename(img_path)
# # #         sam_cache[file_name] = load_sam_feats_for_subject(args.feature_dir, file_name, device)
# # #     print("SAM features loaded successfully.")

# # #     # 3. 按模型权重编号排序
# # #     model_num = len(get_models)
# # #     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)) if re.search(r'/(\d+)\.pth$', x) else 0)
    
# # #     img_size = (160, 192, 160)

# # #     for a in range(0, model_num):
# # #         current_model = sorted_models[a]
# # #         print('\n' + '='*50)
# # #         print('Current evaluating model: ', current_model)
# # #         print('='*50)
        
# # #         # 初始化模型 (测试模式下设置 use_checkpoint=False)
# # #         model = RDP(img_size, channels=16, use_checkpoint=False)
# # #         model.load_state_dict(torch.load(current_model, map_location=device), strict=False)
# # #         model.to(device)
# # #         model.eval()
        
# # #         # 标签变形变换器
# # #         STN_label = SpatialTransformer(mode='nearest', size=img_size)  
# # #         STN_label.to(device)
# # #         STN_label.eval()
        
# # #         Dice_result, csf_result, gm_result, wm_result = [], [], [], []
# # #         NJD_result, Runtime_result = [], []
# # #         hcsf, hgm, hwm = [], [], []
        
# # #         # 双重循环交叉测试 (Pairwise Registration)
# # #         for file_i in test_file_lst:
# # #             fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
# # #             fix_name = os.path.basename(file_i)
# # #             fix_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')

# # #             # 🌟 匹配 OASIS-1 Fixed 标签文件（自动在 label 文件夹找 _fseg 或 _seg）
# # #             fix_seg_file = os.path.join(args.data_dir, 'label', fix_clean + '_fseg.nii.gz')
# # #             if not os.path.exists(fix_seg_file):
# # #                 fix_seg_file = os.path.join(args.data_dir, 'label', fix_clean + '_seg.nii.gz')
# # #             if not os.path.exists(fix_seg_file):
# # #                 fix_seg_file = file_i.replace('.nii.gz', '_fseg.nii.gz')

# # #             fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_file))[np.newaxis, np.newaxis, ...]).to(device).float()
# # #             # fix_sam_feats = sam_cache[fix_name]
# # #             fix_sam_feats = tuple(feat.to(device) for feat in sam_cache[fix_name])

# # #             for file_j in test_file_lst:
# # #                 if file_i != file_j:
# # #                     mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
# # #                     mov_name = os.path.basename(file_j)
# # #                     mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

# # #                     # 🌟 匹配 OASIS-1 Moving 标签文件
# # #                     mov_seg_file = os.path.join(args.data_dir, 'label', mov_clean + '_fseg.nii.gz')
# # #                     if not os.path.exists(mov_seg_file):
# # #                         mov_seg_file = os.path.join(args.data_dir, 'label', mov_clean + '_seg.nii.gz')
# # #                     if not os.path.exists(mov_seg_file):
# # #                         mov_seg_file = file_j.replace('.nii.gz', '_fseg.nii.gz')

# # #                     mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_file))[np.newaxis, np.newaxis, ...]).to(device).float()
# # #                     # mov_sam_feats = sam_cache[mov_name]
# # #                     mov_sam_feats = tuple(feat.to(device) for feat in sam_cache[mov_name])
# # #                     # 测速与前向推断
# # #                     t = time.time()
# # #                     with torch.no_grad():
# # #                         flow_1, warped = model(mov_img, fix_img, mov_sam_feats, fix_sam_feats)
# # #                     Runtime_val = time.time() - t
                    
# # #                     # 变形 Segmentation Label
# # #                     warp_seg1 = STN_label(mov_seg, flow_1)
# # #                     warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
# # #                     fix_label = fix_seg.detach().cpu().numpy().squeeze()
                    
# # #                     # 评估指标计算
# # #                     Dice_val = Dice(warp_seg, fix_label, labels=[1, 2, 3])
# # #                     Dice_result.append(Dice_val)
# # #                     csf_result.append(Dice_val[0])
# # #                     gm_result.append(Dice_val[1])
# # #                     wm_result.append(Dice_val[2])
                    
# # #                     # ASSD 计算
# # #                     try:
# # #                         h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
# # #                         hcsf.append(h[0][0])
# # #                         hgm.append(h[0][1])
# # #                         hwm.append(h[0][2])
# # #                         mean_pair_assd = np.mean([h[0][0], h[0][1], h[0][2]])
# # #                     except Exception:
# # #                         hcsf.append(0.0)
# # #                         hgm.append(0.0)
# # #                         hwm.append(0.0)
# # #                         mean_pair_assd = 0.0
                    
# # #                     # NJD (Jacobian 折叠率)
# # #                     flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
# # #                     try:
# # #                         NJD_val = losses_my.Get_Ja(flow)
# # #                     except Exception:
# # #                         NJD_val = losses_my.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1)).item()
# # #                     NJD_result.append(NJD_val)
                    
# # #                     Runtime_result.append(Runtime_val)
                    
# # #                     print(f'fix: {fix_clean[:12]} | mov: {mov_clean[:12]}')
# # #                     print(f'Dice: {np.mean(Dice_val)*100:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | '
# # #                           f'ASSD: {mean_pair_assd:.3f} | NJD: {NJD_val:.4f} | Runtime: {Runtime_val:.3f}s')
                    
# # #         # 结果汇总并追加写入 Excel
# # #         b = [[current_model, 
# # #               np.mean(Dice_result)*100, np.std(Dice_result)*100, 
# # #               np.mean(csf_result)*100, np.std(csf_result)*100, 
# # #               np.mean(gm_result)*100, np.std(gm_result)*100, 
# # #               np.mean(wm_result)*100, np.std(wm_result)*100,                    
# # #               np.mean(NJD_result), np.std(NJD_result), 
# # #               np.mean(hcsf), np.std(hcsf), 
# # #               np.mean(hgm), np.std(hgm), 
# # #               np.mean(hwm), np.std(hwm)]]            
        
# # #         excel_path = os.path.join(args.test_result, 'OASIS1_SAM_RDP_Results.xlsx')
# # #         write_excel_xls_append(excel_path, b)
        
# # #         # 计算平均 ASSD
# # #         mean_all_assd = np.mean([np.mean(hcsf), np.mean(hgm), np.mean(hwm)])
        
# # #         print('\n' + '='*50)
# # #         print(f'Model: {current_model}')
# # #         print(f'Average Dice: {np.mean(Dice_result)*100:.2f}% ({np.std(Dice_result)*100:.2f}%)')
# # #         print(f'csf Dice    : {np.mean(csf_result)*100:.2f}% ({np.std(csf_result)*100:.2f}%)')
# # #         print(f'gm Dice     : {np.mean(gm_result)*100:.2f}% ({np.std(gm_result)*100:.2f}%)')
# # #         print(f'wm Dice     : {np.mean(wm_result)*100:.2f}% ({np.std(wm_result)*100:.2f}%)')
# # #         print('-'*30)
# # #         print(f'Average ASSD: {mean_all_assd:.4f}')
# # #         print(f'csf ASSD    : {np.mean(hcsf):.4f} ({np.std(hcsf):.4f})')
# # #         print(f'gm ASSD     : {np.mean(hgm):.4f} ({np.std(hgm):.4f})')
# # #         print(f'wm ASSD     : {np.mean(hwm):.4f} ({np.std(hwm):.4f})')
# # #         print('-'*30)
# # #         print(f'Average NJD : {np.mean(NJD_result):.4f} ({np.std(NJD_result):.4f})')
# # #         print(f'Average Time: {np.mean(Runtime_result[1:] if len(Runtime_result)>1 else Runtime_result):.4f}s')
# # #         print('='*50 + '\n')


# # # # =====================================================================
# # # # 3. 参数入口
# # # # =====================================================================
# # # if __name__ == "__main__":
# # #     parser = argparse.ArgumentParser()
# # #     parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
    
# # #     # 🌟 路径参数默认值匹配 OASIS-1 训练环境
# # #     parser.add_argument("--model_dir", type=str, help="model weight path pattern", 
# # #                         dest="model_dir", default="model/OASIS1_sam_RDP/300.pth")
# # #     parser.add_argument("--data_dir", type=str, help="test data root folder", 
# # #                         dest="data_dir", default="/data_10T/dcy/data/OASIS11/test/")
# # #     parser.add_argument("--feature_dir", type=str, help="SAM feature directory", 
# # #                         dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
# # #     parser.add_argument("--test_result", type=str, help="output result folder", 
# # #                         dest="test_result", default="excel/")
    
# # #     args = parser.parse_args()
    
# # #     # 查找要测试的模型权重文件
# # #     get_models = glob.glob(args.model_dir)
# # #     if len(get_models) == 0:
# # #         print(f"未找到匹配的模型文件: {args.model_dir}")
# # #     else:
# # #         test(get_models, args)


# # # python imports
# # import os
# # import glob
# # import time
# # import argparse
# # import re
# # import SimpleITK as sitk

# # # external imports
# # import torch
# # import torch.nn.functional as F
# # import numpy as np

# # if not hasattr(np, 'bool'):
# #     np.bool = bool
# # if not hasattr(np, 'float'):
# #     np.float = float

# # from write_excel import *
# # import losses_my
# # from models_sam import RDP, SpatialTransformer


# # def safe_write_excel_append(path, value, sheet_name="sheet1"):
# #     dir_name = os.path.dirname(path)
# #     if dir_name and not os.path.exists(dir_name):
# #         os.makedirs(dir_name, exist_ok=True)
# #     if not os.path.exists(path):
# #         write_excel_xls(path, sheet_name, value)
# #     else:
# #         write_excel_xls_append(path, value)


# # def Dice(vol1, vol2, labels=[1, 2, 3], nargout=1):
# #     if labels is None:
# #         labels = np.unique(np.concatenate((vol1, vol2)))
# #         labels = np.delete(labels, np.where(labels == 0))

# #     if len(labels) == 0:
# #         return 0.0
        
# #     dicem = np.zeros(len(labels))
# #     for idx, lab in enumerate(labels):
# #         vol1l = (vol1 == lab)
# #         vol2l = (vol2 == lab)
# #         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
# #         bottom = np.sum(vol1l) + np.sum(vol2l)
# #         bottom = np.maximum(bottom, np.finfo(float).eps)
# #         dicem[idx] = top / bottom

# #     return dicem if nargout == 1 else (dicem, labels)


# # def process_sam_feat(feat_pt, target_size):
# #     feat_pt = feat_pt.float()
# #     if feat_pt.dim() == 6:
# #         feat_pt = feat_pt.squeeze(0)

# #     feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
# #     feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
# #     feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
# #     return feat_pytorch.unsqueeze(0)


# # # 🌟 一个个读取：读进来直接在 GPU 上插值，随用随扔
# # def load_single_subject_sam(feature_dir, file_name, device):
# #     base_prefix = file_name.replace('.nii.gz', '').replace('.nii', '')
# #     path_128 = os.path.join(feature_dir, f"{base_prefix}_fused_128.pt")
# #     path_64  = os.path.join(feature_dir, f"{base_prefix}_fused_64.pt")
# #     path_32  = os.path.join(feature_dir, f"{base_prefix}_src_32.pt")

# #     if not (os.path.exists(path_128) and os.path.exists(path_64) and os.path.exists(path_32)):
# #         raise FileNotFoundError(f"找不到特征文件: {path_128}")

# #     feat_128 = torch.load(path_128, map_location='cpu').to(device)
# #     feat_64  = torch.load(path_64,  map_location='cpu').to(device)
# #     feat_32  = torch.load(path_32,  map_location='cpu').to(device)

# #     f_128 = process_sam_feat(feat_128, [80, 96, 80])
# #     f_64  = process_sam_feat(feat_64,  [40, 48, 40])
# #     f_32  = process_sam_feat(feat_32,  [20, 24, 20])

# #     del feat_128, feat_64, feat_32
# #     return (f_128, f_64, f_32)


# # def make_dirs(test_result_dir):
# #     if not os.path.exists(test_result_dir):
# #         os.makedirs(test_result_dir, exist_ok=True)


# # def test(get_models, args):
# #     make_dirs(args.test_result)
# #     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
# #     print(f"👉 当前激活计算设备: {device}")
    
# #     test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, 'image', "*.nii.gz")))
# #     if len(test_file_lst) == 0:
# #         test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, "*.nii.gz")))
# #         test_file_lst = [f for f in test_file_lst if not f.endswith('_fseg.nii.gz') and not f.endswith('_seg.nii.gz')]
    
# #     total_imgs = len(test_file_lst)
# #     total_pairs = total_imgs * (total_imgs - 1)
# #     print(f"检测到测试图像: {total_imgs} 张, 总测试配对数: {total_pairs} pairs")

# #     model_num = len(get_models)
# #     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)) if re.search(r'/(\d+)\.pth$', x) else 0)
# #     img_size = (160, 192, 160)

# #     for a in range(0, model_num):
# #         current_model = sorted_models[a]
# #         print('\n' + '='*60)
# #         print('Current evaluating model: ', current_model)
# #         print('='*60)
        
# #         model = RDP(img_size, channels=16, use_checkpoint=False)
# #         model.load_state_dict(torch.load(current_model, map_location=device), strict=False)
# #         model.to(device)
# #         model.eval()
        
# #         STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device).eval()
        
# #         Dice_result, csf_result, gm_result, wm_result = [], [], [], []
# #         NJD_result, Runtime_result = [], []
# #         hcsf, hgm, hwm = [], [], []
        
# #         pair_idx = 0

# #         # 外层循环：读入 Fixed 图像与标签
# #         for file_i in test_file_lst:
# #             fix_name = os.path.basename(file_i)
# #             fix_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')

# #             fix_seg_file = os.path.join(args.data_dir, 'label', fix_clean + '_fseg.nii.gz')
# #             if not os.path.exists(fix_seg_file):
# #                 fix_seg_file = os.path.join(args.data_dir, 'label', fix_clean + '_seg.nii.gz')
# #             if not os.path.exists(fix_seg_file):
# #                 fix_seg_file = file_i.replace('.nii.gz', '_fseg.nii.gz')

# #             fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
# #             fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_file))[np.newaxis, np.newaxis, ...]).to(device).float()
# #             fix_label = fix_seg.detach().cpu().numpy().squeeze()
            
# #             # 🌟 一个个读：当前 Fixed 样本只读一次，给内层的 49 次复用
# #             fix_sam_feats = load_single_subject_sam(args.feature_dir, fix_name, device)

# #             # 内层循环：读入 Moving 图像与标签
# #             for file_j in test_file_lst:
# #                 if file_i != file_j:
# #                     pair_idx += 1
# #                     mov_name = os.path.basename(file_j)
# #                     mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

# #                     mov_seg_file = os.path.join(args.data_dir, 'label', mov_clean + '_fseg.nii.gz')
# #                     if not os.path.exists(mov_seg_file):
# #                         mov_seg_file = os.path.join(args.data_dir, 'label', mov_clean + '_seg.nii.gz')
# #                     if not os.path.exists(mov_seg_file):
# #                         mov_seg_file = file_j.replace('.nii.gz', '_fseg.nii.gz')

# #                     mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
# #                     mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_file))[np.newaxis, np.newaxis, ...]).to(device).float()
                    
# #                     # 🌟 一个个读：当前用哪张 Moving，就读哪张 Moving 特征！
# #                     mov_sam_feats = load_single_subject_sam(args.feature_dir, mov_name, device)

# #                     # 配准推理
# #                     t = time.time()
# #                     with torch.no_grad():
# #                         flow_1, warped = model(mov_img, fix_img, mov_sam_feats, fix_sam_feats)
# #                     Runtime_val = time.time() - t
                    
# #                     # 计算指标
# #                     warp_seg1 = STN_label(mov_seg, flow_1)
# #                     warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
                    
# #                     Dice_val = Dice(warp_seg, fix_label, labels=[1, 2, 3])
# #                     Dice_result.append(Dice_val)
# #                     csf_result.append(Dice_val[0])
# #                     gm_result.append(Dice_val[1])
# #                     wm_result.append(Dice_val[2])
                    
# #                     try:
# #                         h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
# #                         hcsf.append(h[0][0]); hgm.append(h[0][1]); hwm.append(h[0][2])
# #                         mean_pair_assd = np.mean([h[0][0], h[0][1], h[0][2]])
# #                     except Exception:
# #                         hcsf.append(0.0); hgm.append(0.0); hwm.append(0.0)
# #                         mean_pair_assd = 0.0
                    
# #                     flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
# #                     try:
# #                         NJD_val = losses_my.Get_Ja(flow)
# #                     except Exception:
# #                         NJD_val = losses_my.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1)).item()
# #                     NJD_result.append(NJD_val)
# #                     Runtime_result.append(Runtime_val)
                    
# #                     # 🌟 每一对算完立即实时输出，绝不卡顿！
# #                     print(f'[{pair_idx:04d}/{total_pairs:04d}] fix: {fix_clean[:10]} | mov: {mov_clean[:10]} | '
# #                           f'Dice: {np.mean(Dice_val)*100:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | '
# #                           f'ASSD: {mean_pair_assd:.3f} | NJD: {NJD_val:.4f} | Time: {Runtime_val:.3f}s', flush=True)
                    
# #                     # 🌟 算完立刻从显存中彻底销毁 Moving，显存永远保持干净
# #                     del mov_img, mov_seg, mov_sam_feats, flow_1, warped, warp_seg1
            
# #             # 外层 Fixed 跑完也立刻释放
# #             del fix_img, fix_seg, fix_sam_feats
# #             torch.cuda.empty_cache()
                    
# #         # 写入 Excel
# #         b = [[current_model, 
# #               np.mean(Dice_result)*100, np.std(Dice_result)*100, 
# #               np.mean(csf_result)*100, np.std(csf_result)*100, 
# #               np.mean(gm_result)*100, np.std(gm_result)*100, 
# #               np.mean(wm_result)*100, np.std(wm_result)*100,                    
# #               np.mean(NJD_result), np.std(NJD_result), 
# #               np.mean(hcsf), np.std(hcsf), 
# #               np.mean(hgm), np.std(hgm), 
# #               np.mean(hwm), np.std(hwm)]]            
        
# #         excel_path = os.path.join(args.test_result, 'OASIS1_SAM_RDP_Results.xlsx')
# #         safe_write_excel_append(excel_path, b)
        
# #         mean_all_assd = np.mean([np.mean(hcsf), np.mean(hgm), np.mean(hwm)])
        
# #         print('\n' + '='*60)
# #         print(f'Model: {current_model}')
# #         print(f'Average Dice: {np.mean(Dice_result)*100:.2f}% ({np.std(Dice_result)*100:.2f}%)')
# #         print(f'csf Dice    : {np.mean(csf_result)*100:.2f}% ({np.std(csf_result)*100:.2f}%)')
# #         print(f'gm Dice     : {np.mean(gm_result)*100:.2f}% ({np.std(gm_result)*100:.2f}%)')
# #         print(f'wm Dice     : {np.mean(wm_result)*100:.2f}% ({np.std(wm_result)*100:.2f}%)')
# #         print('-'*40)
# #         print(f'Average ASSD: {mean_all_assd:.4f}')
# #         print(f'csf ASSD    : {np.mean(hcsf):.4f} ({np.std(hcsf):.4f})')
# #         print(f'gm ASSD     : {np.mean(hgm):.4f} ({np.std(hgm):.4f})')
# #         print(f'wm ASSD     : {np.mean(hwm):.4f} ({np.std(hwm):.4f})')
# #         print('-'*40)
# #         print(f'Average NJD : {np.mean(NJD_result):.4f} ({np.std(NJD_result):.4f})')
# #         print(f'Average Time: {np.mean(Runtime_result[1:] if len(Runtime_result)>1 else Runtime_result):.4f}s')
# #         print('='*60 + '\n')


# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     # 记得根据 nvidia-smi 查看有空的卡号（如果是 0 就填 0，如果是 1 就填 1）
# #     parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
    
# #     parser.add_argument("--model_dir", type=str, help="model weight path pattern", 
# #                         dest="model_dir", default="model/OASIS1_sam_RDP/300.pth")
# #     parser.add_argument("--data_dir", type=str, help="test data root folder", 
# #                         dest="data_dir", default="/data_10T/dcy/data/OASIS11/test/")
# #     parser.add_argument("--feature_dir", type=str, help="SAM feature directory", 
# #                         dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
# #     parser.add_argument("--test_result", type=str, help="output result folder", 
# #                         dest="test_result", default="excel/")
    
# #     args = parser.parse_args()
    
# #     get_models = glob.glob(args.model_dir)
# #     if len(get_models) == 0:
# #         print(f"❌ 未找到匹配的模型文件: {args.model_dir}")
# #     else:
# #         test(get_models, args)


# # -*- coding: utf-8 -*-
# """
# RDP (SAM 特征融合版) - OASIS-3 跨队列泛化测试脚本
# 1. 固定单模板: OAS30981 (图像与标签直接位于根目录下)
# 2. 待测移动图像: 从 args.data_dir/image 中读取 (49 张)
# 3. 待测移动标签: 从 args.data_dir/label 中匹配
# 4. 默认使用 GPU 0 (cuda:0)
# 5. 计算 Dice (CSF/GM/WM/Mean)、ASSD (mm)、NJD (%) 与 Runtime (s) 并导出 Excel
# """

# import os
# import glob
# import time
# import argparse
# import re
# import SimpleITK as sitk

# import torch
# import torch.nn.functional as F
# import numpy as np

# # 兼容 NumPy 1.20+ 别名
# for _alias, _type in [('bool', bool), ('int', int), ('float', float)]:
#     if not hasattr(np, _alias):
#         try:
#             setattr(np, _alias, _type)
#         except Exception:
#             pass

# from write_excel import write_excel_xls, write_excel_xls_append
# import losses_my
# from models_sam import RDP, SpatialTransformer


# def safe_write_excel_append(path, value, sheet_name="sheet1"):
#     dir_name = os.path.dirname(path)
#     if dir_name and not os.path.exists(dir_name):
#         os.makedirs(dir_name, exist_ok=True)
#     if not os.path.exists(path):
#         write_excel_xls(path, sheet_name, value)
#     else:
#         write_excel_xls_append(path, value)


# def Dice(vol1, vol2, labels=[1, 2, 3], nargout=1):
#     """ 计算指定类别的 Dice (1:CSF, 2:GM, 3:WM) """
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))

#     if len(labels) == 0:
#         return 0.0
        
#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = (vol1 == lab)
#         vol2l = (vol2 == lab)
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)
#         dicem[idx] = top / bottom

#     return dicem if nargout == 1 else (dicem, labels)


# def process_sam_feat(feat_pt, target_size):
#     """ 对单个 SAM 特征在 GPU 上进行极速三维插值 """
#     feat_pt = feat_pt.float()
#     if feat_pt.dim() == 6:
#         feat_pt = feat_pt.squeeze(0)

#     feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
#     feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
#     feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
#     return feat_pytorch.unsqueeze(0)


# def load_single_subject_sam(feature_dir, file_name, device):
#     """ 
#     加载单个样本的三尺度 SAM 特征并调整为网络对应尺寸：
#     128 -> [80, 96, 80]
#     64  -> [40, 48, 40]
#     32  -> [20, 24, 20]
#     """
#     base_prefix = file_name.replace('.nii.gz', '').replace('.nii', '')
#     path_128 = os.path.join(feature_dir, f"{base_prefix}_fused_128.pt")
#     path_64  = os.path.join(feature_dir, f"{base_prefix}_fused_64.pt")
#     path_32  = os.path.join(feature_dir, f"{base_prefix}_src_32.pt")

#     if not (os.path.exists(path_128) and os.path.exists(path_64) and os.path.exists(path_32)):
#         raise FileNotFoundError(f"找不到特征文件:\n{path_128}\n{path_64}\n{path_32}")

#     feat_128 = torch.load(path_128, map_location='cpu').to(device)
#     feat_64  = torch.load(path_64,  map_location='cpu').to(device)
#     feat_32  = torch.load(path_32,  map_location='cpu').to(device)

#     f_128 = process_sam_feat(feat_128, [80, 96, 80])
#     f_64  = process_sam_feat(feat_64,  [40, 48, 40])
#     f_32  = process_sam_feat(feat_32,  [20, 24, 20])

#     del feat_128, feat_64, feat_32
#     return (f_128, f_64, f_32)


# def make_dirs(test_result_dir):
#     if not os.path.exists(test_result_dir):
#         os.makedirs(test_result_dir, exist_ok=True)


# def test_oasis3_generalization(get_models, args):
#     make_dirs(args.test_result)
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
#     print(f"👉 当前激活计算设备: {device}")

#     # 1. 绝对定位固定参考模板 OAS30981 图像与标签
#     fixed_name = "OAS30981_MR_d0074-reorient-n3-stripped-n3"
#     fixed_path = os.path.join(args.data_dir, fixed_name + ".nii.gz")
#     fixed_seg_path = os.path.join(args.data_dir, fixed_name + "_fseg.nii.gz")

#     if not os.path.exists(fixed_path):
#         raise FileNotFoundError(f"❌ 未找到固定参考图像: {fixed_path}")
#     if not os.path.exists(fixed_seg_path):
#         raise FileNotFoundError(f"❌ 未找到固定参考标签: {fixed_seg_path}")

#     print(f"Fixed Image : {fixed_path}")
#     print(f"Fixed Label : {fixed_seg_path}")

#     fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fixed_path))[np.newaxis, np.newaxis, ...]).to(device).float()
#     fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fixed_seg_path))[np.newaxis, np.newaxis, ...]).to(device).float()
#     fix_label = fix_seg.detach().cpu().numpy().squeeze()

#     # 预加载固定模板 SAM 特征 (内存常驻)
#     print("Loading OAS30981 template SAM features...")
#     fix_sam_feats = load_single_subject_sam(args.feature_dir, fixed_name, device)
#     print("OAS30981 template SAM features loaded successfully.\n")

#     # 2. 读取移动测试图像列表
#     test_img_dir = os.path.join(args.data_dir, 'image')
#     test_label_dir = os.path.join(args.data_dir, 'label')

#     test_file_lst = sorted(glob.glob(os.path.join(test_img_dir, "*.nii.gz")) + glob.glob(os.path.join(test_img_dir, "*.nii")))
#     test_file_lst = [f for f in test_file_lst if fixed_name not in os.path.basename(f)]

#     if args.num_test > 0:
#         test_file_lst = test_file_lst[:args.num_test]

#     total_imgs = len(test_file_lst)
#     print(f"检测到有效待测移动图像: {total_imgs} 张 (总测试对数: {total_imgs} pairs)\n")

#     model_num = len(get_models)
#     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)) if re.search(r'/(\d+)\.pth$', x) else 0)
#     img_size = (160, 192, 160)

#     for a in range(0, model_num):
#         current_model = sorted_models[a]
#         print('='*70)
#         print('Current evaluating model (RDP SAM on OASIS-3): ', current_model)
#         print('='*70)

#         # 实例化网络并加载权重
#         model = RDP(img_size, channels=16, use_checkpoint=False)
#         ckpt = torch.load(current_model, map_location=device)
#         state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
#         model.load_state_dict(state_dict, strict=False)
#         model.to(device)
#         model.eval()

#         STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device).eval()

#         Dice_result, csf_result, gm_result, wm_result = [], [], [], []
#         NJD_result, Runtime_result = [], []
#         hcsf, hgm, hwm, ASSD_all = [], [], [], []

#         # 3. 单循环逐一配准测试移动样本
#         for idx, mov_file in enumerate(test_file_lst):
#             mov_name = os.path.basename(mov_file)
#             mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

#             # 动态匹配 Moving 标签
#             matched_labels = glob.glob(os.path.join(test_label_dir, mov_clean + "*"))
#             if len(matched_labels) == 0:
#                 print(f"⚠️ 找不到 Moving 标签，跳过: {mov_clean}")
#                 continue

#             mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_file))[np.newaxis, np.newaxis, ...]).to(device).float()
#             mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(matched_labels[0]))[np.newaxis, np.newaxis, ...]).to(device).float()

#             # 动态载入当前 Moving 图像的 SAM 特征
#             mov_sam_feats = load_single_subject_sam(args.feature_dir, mov_name, device)

#             # 前向推理
#             t_start = time.time()
#             with torch.no_grad():
#                 flow_1, warped = model(mov_img, fix_img, mov_sam_feats, fix_sam_feats)
#             Runtime_val = time.time() - t_start

#             # 标签变换
#             warp_seg1 = STN_label(mov_seg, flow_1)
#             warp_seg = warp_seg1.detach().cpu().numpy().squeeze()

#             # 1. 计算 Dice
#             Dice_val = Dice(warp_seg, fix_label, labels=[1, 2, 3])
#             dice_mean = np.mean(Dice_val) * 100

#             # 2. 计算 ASSD
#             mean_pair_assd = 0.0
#             try:
#                 h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
#                 hcsf.append(h[0][0])
#                 hgm.append(h[0][1])
#                 hwm.append(h[0][2])
#                 mean_pair_assd = np.mean([h[0][0], h[0][1], h[0][2]])
#                 ASSD_all.append(mean_pair_assd)
#             except Exception:
#                 hcsf.append(0.0)
#                 hgm.append(0.0)
#                 hwm.append(0.0)
#                 ASSD_all.append(0.0)

#             # 3. 计算折叠率 NJD (%)
#             flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#             try:
#                 NJD_val = float(losses_my.Get_Ja(flow)) * 100.0
#             except Exception:
#                 NJD_val = float(losses_my.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1)).item()) * 100.0

#             Dice_result.append(dice_mean)
#             csf_result.append(Dice_val[0] * 100)
#             gm_result.append(Dice_val[1] * 100)
#             wm_result.append(Dice_val[2] * 100)
#             NJD_result.append(NJD_val)
#             Runtime_result.append(Runtime_val)

#             # 实时进度打印
#             print(f"[{idx+1:02d}/{total_imgs:02d}] {mov_clean[:12]} -> OAS30981 | "
#                   f"Dice: {dice_mean:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | "
#                   f"ASSD: {mean_pair_assd:.4f} | 🌟 NJD: {NJD_val:.4f}% | Time: {Runtime_val:.3f}s", flush=True)

#             del mov_img, mov_seg, mov_sam_feats, flow_1, warped, warp_seg1
#             torch.cuda.empty_cache()

#         del fix_img, fix_seg, fix_sam_feats
#         torch.cuda.empty_cache()

#         # 4. 计算全局均值与标准差
#         mean_all_assd = np.mean(ASSD_all) if len(ASSD_all) > 0 else 0.0
#         std_all_assd = np.std(ASSD_all) if len(ASSD_all) > 0 else 0.0

#         print('\n' + '='*70)
#         print(f"【OASIS-3 泛化评测汇总】 模型: {os.path.basename(current_model)}")
#         print(f"Overall Dice : {np.mean(Dice_result):.2f}% (±{np.std(Dice_result):.2f}%)")
#         print(f"CSF Dice     : {np.mean(csf_result):.2f}% (±{np.std(csf_result):.2f}%)")
#         print(f"GM  Dice     : {np.mean(gm_result):.2f}% (±{np.std(gm_result):.2f}%)")
#         print(f"WM  Dice     : {np.mean(wm_result):.2f}% (±{np.std(wm_result):.2f}%)")
#         print('-'*70)
#         print(f"Overall ASSD : {mean_all_assd:.4f} (±{std_all_assd:.4f})")
#         print(f"CSF ASSD     : {np.mean(hcsf):.4f} (±{np.std(hcsf):.4f})")
#         print(f"GM  ASSD     : {np.mean(hgm):.4f} (±{np.std(hgm):.4f})")
#         print(f"WM  ASSD     : {np.mean(hwm):.4f} (±{np.std(hwm):.4f})")
#         print('-'*70)
#         print(f"Average NJD  : {np.mean(NJD_result):.4f}% (±{np.std(NJD_result):.4f}%)")
#         print(f"Average Time : {np.mean(Runtime_result[1:] if len(Runtime_result)>1 else Runtime_result):.4f}s")
#         print('='*70 + '\n')

#         # 5. 写入汇总 Excel
#         b = [[
#             os.path.basename(current_model),
#             np.mean(Dice_result), np.std(Dice_result),
#             np.mean(csf_result), np.std(csf_result),
#             np.mean(gm_result), np.std(gm_result),
#             np.mean(wm_result), np.std(wm_result),
#             mean_all_assd, std_all_assd,
#             np.mean(hcsf), np.std(hcsf),
#             np.mean(hgm), np.std(hgm),
#             np.mean(hwm), np.std(hwm),
#             np.mean(NJD_result), np.std(NJD_result),
#             np.mean(Runtime_result), np.std(Runtime_result)
#         ]]

#         excel_path = os.path.join(args.test_result, 'OASIS3_RDP_SAM_Generalization.xlsx')
#         try:
#             safe_write_excel_append(excel_path, b)
#             print(f"Results successfully appended to: {excel_path}\n")
#         except Exception as e:
#             print(f"⚠️ 写入 Excel 出错: {e}")


# # =====================================================================
# # 3. 参数配置入口
# # =====================================================================
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Evaluate RDP-SAM Zero-Shot Generalization on OASIS-3")
#     # 默认切为 0 卡
#     parser.add_argument("--gpu", type=str, dest="gpu", default='0', help="GPU id")
#     parser.add_argument("--num_test", type=int, dest="num_test", default=-1, help="测试样本数, -1为全部")

#     # 路径严格匹配当前 /data_10T 真实结构
#     parser.add_argument("--model_dir", type=str, dest="model_dir", 
#                         default="model/OASIS1_sam_RDP/300.pth", 
#                         help="权重路径")
#     parser.add_argument("--data_dir", type=str, dest="data_dir", 
#                         default="/data_10T/dcy/data/OASIS3/", 
#                         help="OASIS-3 根目录 (含 OAS30981 模板与 image/label 文件夹)")
#     parser.add_argument("--feature_dir", type=str, dest="feature_dir", 
#                         default="/data_10T/dcy/data/OASIS3/OASIS3_Features/", 
#                         help="SAM 特征存储目录")
#     parser.add_argument("--test_result", type=str, dest="test_result", 
#                         default="excel/", 
#                         help="Excel 导出目录")

#     args = parser.parse_args()

#     get_models = glob.glob(args.model_dir)
#     if len(get_models) == 0:
#         if os.path.exists(args.model_dir):
#             get_models = [args.model_dir]
#         else:
#             raise FileNotFoundError(f"❌ 未找到匹配的模型权重: {args.model_dir}")

#     test_oasis3_generalization(get_models, args)
# -*- coding: utf-8 -*-
import os
import glob
import time
import argparse
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import numpy as np

for _alias, _type in [('bool', bool), ('int', int), ('float', float)]:
    if not hasattr(np, _alias):
        try:
            setattr(np, _alias, _type)
        except Exception:
            pass

import losses_my
from models_sam import RDP, SpatialTransformer


def Dice(vol1, vol2, labels=[1, 2, 3]):
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = (vol1 == lab)
        vol2l = (vol2 == lab)
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.maximum(np.sum(vol1l) + np.sum(vol2l), np.finfo(float).eps)
        dicem[idx] = top / bottom
    return dicem


def process_sam_feat(feat_pt, target_size):
    feat_pt = feat_pt.float()
    if feat_pt.dim() == 6:
        feat_pt = feat_pt.squeeze(0)
    feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
    feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
    feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
    return feat_pytorch.unsqueeze(0)


def load_single_subject_sam(feature_dir, file_name, device):
    base_prefix = file_name.replace('.nii.gz', '').replace('.nii', '')
    path_128 = os.path.join(feature_dir, f"{base_prefix}_fused_128.pt")
    path_64  = os.path.join(feature_dir, f"{base_prefix}_fused_64.pt")
    path_32  = os.path.join(feature_dir, f"{base_prefix}_src_32.pt")

    if not (os.path.exists(path_128) and os.path.exists(path_64) and os.path.exists(path_32)):
        raise FileNotFoundError(f"找不到特征文件:\n{path_128}\n{path_64}\n{path_32}")

    feat_128 = torch.load(path_128, map_location='cpu').to(device)
    feat_64  = torch.load(path_64,  map_location='cpu').to(device)
    feat_32  = torch.load(path_32,  map_location='cpu').to(device)

    f_128 = process_sam_feat(feat_128, [80, 96, 80])
    f_64  = process_sam_feat(feat_64,  [40, 48, 40])
    f_32  = process_sam_feat(feat_32,  [20, 24, 20])

    del feat_128, feat_64, feat_32
    return (f_128, f_64, f_32)


def main(args):
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"👉 当前激活计算设备: {device}")

    # 1. 加载固定模板 OAS30981_MR_d0074
    fixed_name = "OAS30981_MR_d0074-reorient-n3-stripped-n3"
    fixed_path = os.path.join(args.data_dir, f"{fixed_name}.nii.gz")
    fixed_seg_path = os.path.join(args.data_dir, f"{fixed_name}_fseg.nii.gz")

    f_img_sitk = sitk.ReadImage(fixed_path)
    fix_img = torch.from_numpy(sitk.GetArrayFromImage(f_img_sitk)[np.newaxis, np.newaxis, ...]).to(device).float()
    fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fixed_seg_path))[np.newaxis, np.newaxis, ...]).to(device).float()
    fix_label = fix_seg.detach().cpu().numpy().squeeze()
    fix_sam_feats = load_single_subject_sam(args.feature_dir, fixed_name, device)

    # 2. 精准定位目标 Moving 样本 (d1267)
    mov_matches = glob.glob(os.path.join(args.data_dir, 'image', f"*{args.target_sub}*.nii.gz"))
    if not mov_matches:
        raise FileNotFoundError(f"❌ 未在 {args.data_dir}/image 中找到包含 '{args.target_sub}' 的图像")
    mov_file = mov_matches[0]
    mov_name = os.path.basename(mov_file)
    mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

    mov_seg_path = os.path.join(args.data_dir, 'label', mov_name)
    if not os.path.exists(mov_seg_path):
        mov_seg_path = os.path.join(args.data_dir, 'label', f"{mov_clean}_fseg.nii.gz")

    mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_file))[np.newaxis, np.newaxis, ...]).to(device).float()
    mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_path))[np.newaxis, np.newaxis, ...]).to(device).float()
    mov_sam_feats = load_single_subject_sam(args.feature_dir, mov_name, device)

    # 3. 加载 RDP 模型并推理
    img_size = (160, 192, 160)
    model = RDP(img_size, channels=16, use_checkpoint=False)
    ckpt = torch.load(args.model_path, map_location=device)
    state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()

    STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device).eval()

    t_start = time.time()
    with torch.no_grad():
        flow_1, warped = model(mov_img, fix_img, mov_sam_feats, fix_sam_feats)
    runtime = time.time() - t_start

    warp_seg1 = STN_label(mov_seg, flow_1)
    warp_seg_np = warp_seg1.detach().cpu().numpy().squeeze()
    warped_np = warped.detach().cpu().numpy().squeeze()

    # 4. 保存 3 个标准可视化文件
    warp_sitk = sitk.GetImageFromArray(warped_np.astype(np.float32))
    warp_sitk.CopyInformation(f_img_sitk)
    sitk.WriteImage(warp_sitk, os.path.join(args.save_dir, f"RDP_{mov_clean}_warped.nii.gz"))

    label_sitk = sitk.GetImageFromArray(warp_seg_np.astype(np.int16))
    label_sitk.CopyInformation(f_img_sitk)
    sitk.WriteImage(label_sitk, os.path.join(args.save_dir, f"RDP_{mov_clean}_warped_label.nii.gz"))

    flow_np = flow_1.detach().cpu().squeeze(0).permute(1, 2, 3, 0).numpy().astype(np.float32)
    brain_mask = (sitk.GetArrayFromImage(f_img_sitk) > 0)
    flow_np[~brain_mask] = 0.0
    flow_sitk = sitk.GetImageFromArray(flow_np, isVector=True)
    flow_sitk.CopyInformation(f_img_sitk)
    sitk.WriteImage(flow_sitk, os.path.join(args.save_dir, f"RDP_{mov_clean}_flow.nii.gz"))

    # 5. 计算并打印评测指标
    Dice_val = Dice(warp_seg_np, fix_label, labels=[1, 2, 3])
    dice_mean = np.mean(Dice_val) * 100

    try:
        h = losses_my.mutil_ASSD(warp_seg_np, fix_label)
        assd_c, assd_g, assd_w = h[0][0], h[0][1], h[0][2]
        assd_mean = np.mean([assd_c, assd_g, assd_w])
    except Exception:
        assd_c, assd_g, assd_w, assd_mean = 0.0, 0.0, 0.0, 0.0

    flow_eval = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
    try:
        njd_val = float(losses_my.Get_Ja(flow_eval)) * 100.0
    except Exception:
        njd_val = float(losses_my.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1)).item()) * 100.0

    print('=' * 65)
    print(f"【RDP-SAM】 {mov_name} -> {fixed_name}.nii.gz")
    print(f"DSC  : Mean = {dice_mean:.2f}% | CSF = {Dice_val[0]*100:.2f}%, GM = {Dice_val[1]*100:.2f}%, WM = {Dice_val[2]*100:.2f}%")
    print(f"ASSD : Mean = {assd_mean:.4f} mm | CSF = {assd_c:.4f}, GM = {assd_g:.4f}, WM = {assd_w:.4f}")
    print(f"NJD  : {njd_val:.4f}% | Runtime = {runtime:.4f}s")
    print(f"结果已保存至: {args.save_dir}")
    print('=' * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default='0')
    parser.add_argument("--target_sub", type=str, default="d1267")
    parser.add_argument("--model_path", type=str, default="model/OASIS1_sam_RDP/300.pth")
    parser.add_argument("--data_dir", type=str, default="/data_10T/dcy/data/OASIS3/")
    parser.add_argument("--feature_dir", type=str, default="/data_10T/dcy/data/OASIS3/OASIS3_Features/")
    parser.add_argument("--save_dir", type=str, default="/data_10T/dcy/data/OASIS3/vis_results/RDP/")

    args = parser.parse_args()
    main(args)