# # -*- coding: utf-8 -*-
# """
# OASIS-1 固定 Atlas 图谱配准评估脚本 (PyTorch 版 - 模型权重筛选专版)
# 功能：批量评估 model_dir 下的所有 .pth 权重，计算 Atlas 配准各项指标，导出 Excel 以筛选最优 checkpoint。
# """

# # =====================================================================
# # NumPy 1.24+ 兼容性热补丁：修复第三方库 np.bool 移除报错
# # =====================================================================
# import numpy as np
# if not hasattr(np, 'bool'):
#     np.bool = bool
# if not hasattr(np, 'int'):
#     np.int = int
# if not hasattr(np, 'float'):
#     np.float = float

# import os
# import sys
# import glob
# import gc
# import inspect
# import time
# import re
# from argparse import ArgumentParser

# import SimpleITK as sitk
# import torch
# import torch.nn.functional as F

# # project imports
# sys.path.append('ext/medipy-lib')
# from medipy.metrics import dice, Get_Jac
# from metrics import mutil_ASSD as assd

# import write_excel

# # 对 HD95 评估进行安全导入与容错保护
# try:
#     from metrics import mutil_hd95 as hd95
#     has_hd95 = True
# except ModuleNotFoundError:
#     has_hd95 = False
#     print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。")

# # 引入 PyTorch 版 NICENET 模型
# from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer


# # =====================================================================
# # 🌟 安全写入 Excel 辅助函数
# # =====================================================================
# def safe_write_excel_append(path, value, sheet_name="sheet1"):
#     dir_name = os.path.dirname(path)
#     if dir_name and not os.path.exists(dir_name):
#         os.makedirs(dir_name, exist_ok=True)
        
#     if not os.path.exists(path):
#         write_excel.write_excel_xls(path, sheet_name, value)
#     else:
#         write_excel.write_excel_xls_append(path, value)


# # =====================================================================
# # 大模型多尺度特征的读取和 CPU 高性能插值缩放（纯 Float32 高精度）
# # =====================================================================
# def load_sam_features(feature_dir, sub_name, level, device):
#     if level == 128:
#         file_suffix = '_fused_128.pt'
#         target_size = [80, 96, 80]    # Scale 1/2
#         c_dim = 32
#     elif level == 64:
#         file_suffix = '_fused_64.pt'
#         target_size = [40, 48, 40]    # Scale 1/4
#         c_dim = 64
#     else:
#         file_suffix = '_src_32.pt'
#         target_size = [20, 24, 20]    # Scale 1/8
#         c_dim = 256
        
#     try:
#         feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
#         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
#         feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
#         feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
#     except Exception as e:
#         feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float)
#         print(f"⚠️ 警告: 无法为 {sub_name} (Level {level}) 加载 SAM 特征，使用全零矩阵填充。错误: {e}")
        
#     return feat_pytorch


# def get_spatial_transformer(vol_size, mode, device):
#     init_params = inspect.signature(SpatialTransformer.__init__).parameters
#     params = [p for p in init_params if p != 'self']
    
#     if len(params) > 0 and params[0] == 'size':
#         return SpatialTransformer(vol_size, mode=mode).to(device)
#     elif 'size' in params:
#         return SpatialTransformer(size=vol_size, mode=mode).to(device)
#     else:
#         return SpatialTransformer(mode=mode).to(device)


# def test_atlas(gpu_id, data_dir, feature_dir, atlas_prefix, model_path, excel_final_name, vol_size=(160, 192, 160)):
#     device = torch.device('cuda:{}'.format(gpu_id) if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")

#     # 劫持 STN 的 forward，保持 float32 运算安全性
#     original_stn_forward = SpatialTransformer.forward
#     def patched_stn_forward(self, src, flow):
#         return original_stn_forward(self, src.float(), flow.float())
#     SpatialTransformer.forward = patched_stn_forward

#     # 1. 寻找测试集图像与标签路径
#     test_img_dir = os.path.join(data_dir, 'test', 'image')
#     test_label_dir = os.path.join(data_dir, 'test', 'label')
    
#     test_file_lst = glob.glob(os.path.join(test_img_dir, "*.nii.gz"))
#     if len(test_file_lst) == 0:
#         test_file_lst = glob.glob(os.path.join(test_img_dir, "*.nii"))
#     test_file_lst = sorted(test_file_lst)
#     num_subjects = len(test_file_lst)
#     print(f"Total test images found: {num_subjects}")

#     # 2. 载入固定 Atlas 图谱图像与标签 (OAS1_0457)
#     atlas_img_path = os.path.join(data_dir, 'test', f"{atlas_prefix}.nii.gz")
#     atlas_seg_path = os.path.join(data_dir, 'test', f"{atlas_prefix}_fseg.nii.gz")
    
#     if not os.path.exists(atlas_img_path):
#         atlas_img_path = os.path.join(data_dir, 'test', f"{atlas_prefix}.nii")
#     if not os.path.exists(atlas_seg_path):
#         atlas_seg_path = os.path.join(data_dir, 'test', f"{atlas_prefix}_fseg.nii")

#     print(f"Loading Fixed Atlas Image: {atlas_img_path}")
#     atlas_img_data = sitk.GetArrayFromImage(sitk.ReadImage(atlas_img_path))
#     input_fixed = torch.from_numpy(atlas_img_data).unsqueeze(0).unsqueeze(0).to(device).float()

#     atlas_seg_data = sitk.GetArrayFromImage(sitk.ReadImage(atlas_seg_path))
    
#     # 动态捕获 Atlas 解剖标签 (排除 0 背景)
#     eval_labels = np.unique(atlas_seg_data)
#     eval_labels = eval_labels[eval_labels != 0]

#     # 🌟 预先载入固定 Atlas 的 SAM 大模型特征 (循环外载入，节省时间)
#     print("Loading fixed atlas SAM large-model features...")
#     f_128 = load_sam_features(feature_dir, atlas_prefix, 128, device)
#     f_64  = load_sam_features(feature_dir, atlas_prefix, 64, device)
#     f_32  = load_sam_features(feature_dir, atlas_prefix, 32, device)
#     fixed_feats = (f_128, f_64, f_32)

#     # 3. 载入网络模型
#     model = RegistrationNet(dim=3, vol_size=vol_size).to(device)
#     model.load_state_dict(torch.load(model_path, map_location=device))
#     model.eval()
    
#     model_basename = os.path.basename(model_path)
#     print(f"\n==================== Evaluating Model Checkpoint: {model_basename} ====================")

#     stn_nearest = get_spatial_transformer(vol_size, mode='nearest', device=device)

#     Dice_result = [] 
#     csf, gm, wm = [], [], []
#     NJD_result = []
    
#     hcsf, hgm, hwm = [], [], []
#     ASSD_all = []

#     hd_csf, hd_gm, hd_wm = [], [], []
#     HD95_all = []
#     Runtime_result = []

#     # 4. 遍历测试集中的每一张移动图像 (Moving)
#     for idx, file_j in enumerate(test_file_lst):
#         mov_name = os.path.split(file_j)[1]
#         base_name_mov = mov_name.replace('.nii.gz', '').replace('.nii', '')

#         # 读取 Moving 图像
#         mov_img_data = sitk.GetArrayFromImage(sitk.ReadImage(file_j))
#         input_moving = torch.from_numpy(mov_img_data).unsqueeze(0).unsqueeze(0).to(device).float()

#         # 读取 Moving 标签
#         matched_mov_labels = glob.glob(os.path.join(test_label_dir, base_name_mov + "*"))
#         if len(matched_mov_labels) == 0:
#             mov_sub_prefix = base_name_mov.split('.')[0].split('_')[0]
#             matched_mov_labels = glob.glob(os.path.join(test_label_dir, mov_sub_prefix + "*"))
        
#         if len(matched_mov_labels) == 0:
#             print(f"⚠️ 警告: 无法为 {mov_name} 找到对应的 Label 文件，跳过此例。")
#             continue
            
#         mov_seg_path = matched_mov_labels[0]
#         mov_seg = sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_path))
#         input_mov_seg = torch.from_numpy(mov_seg).unsqueeze(0).unsqueeze(0).to(device).float()

#         # GPU 多尺度下采样
#         mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
#         mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
#         mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)

#         # 载入 Moving 样本的 SAM 多尺度特征
#         m_128 = load_sam_features(feature_dir, base_name_mov, 128, device)
#         m_64  = load_sam_features(feature_dir, base_name_mov, 64, device)
#         m_32  = load_sam_features(feature_dir, base_name_mov, 32, device)
#         moving_feats = (m_128, m_64, m_32)

#         # 执行配准推理
#         t_start = time.time()
#         with torch.no_grad():
#             outputs = model(
#                 input_moving, input_fixed, 
#                 moving_feats=moving_feats, fixed_feats=fixed_feats,
#                 mov_down_2=mov_down_2, mov_down_4=mov_down_4, mov_down_8=mov_down_8
#             )
#             outputs = [x.float() for x in outputs]
#             flow_1 = outputs[0]
#             t_end = time.time() - t_start

#             warp_seg_torch = stn_nearest(input_mov_seg, flow_1)
#             warp_seg = warp_seg_torch.squeeze().cpu().numpy()

#         # 1. 计算 Dice
#         Dice_val, _ = dice(warp_seg, atlas_seg_data, eval_labels, nargout=2)
#         dice_mean = np.mean(Dice_val)

#         # 2. 计算 NJD
#         flow_numpy = flow_1.permute(0, 2, 3, 4, 1).cpu().numpy()
#         NJD_val = Get_Jac(flow_numpy)

#         # 3. 计算 ASSD
#         try:
#             h = assd(warp_seg, atlas_seg_data)
#             assd_mean = np.mean([h[0][i] for i in range(len(h[0]))])
#             h_csf_v = h[0][0] if len(h[0]) > 0 else assd_mean
#             h_gm_v  = h[0][1] if len(h[0]) > 1 else assd_mean
#             h_wm_v  = h[0][2] if len(h[0]) > 2 else assd_mean
#         except Exception:
#             h = [[0.0, 0.0, 0.0]]
#             assd_mean, h_csf_v, h_gm_v, h_wm_v = 0.0, 0.0, 0.0, 0.0

#         # 4. 计算 HD95
#         if has_hd95:
#             try:
#                 hd_res = hd95(warp_seg, atlas_seg_data)
#                 hd_mean = np.mean([hd_res[0][i] for i in range(len(hd_res[0]))])
#                 hd_csf_v = hd_res[0][0] if len(hd_res[0]) > 0 else hd_mean
#                 hd_gm_v  = hd_res[0][1] if len(hd_res[0]) > 1 else hd_mean
#                 hd_wm_v  = hd_res[0][2] if len(hd_res[0]) > 2 else hd_mean
#             except Exception:
#                 hd_res = [[0.0, 0.0, 0.0]]
#                 hd_mean, hd_csf_v, hd_gm_v, hd_wm_v = 0.0, 0.0, 0.0, 0.0
#         else:
#             hd_res = [[0.0, 0.0, 0.0]]
#             hd_mean, hd_csf_v, hd_gm_v, hd_wm_v = 0.0, 0.0, 0.0, 0.0

#         print(f"[{idx+1:03d}/{num_subjects}] Image: {base_name_mov} ---> Atlas | "
#               f"Dice: {dice_mean:.4f} | ASSD: {assd_mean:.4f} | HD95: {hd_mean:.3f}mm | "
#               f"NJD: {NJD_val:.6f} | Time: {t_end:.3f}s")

#         # 收集案例指标
#         Dice_result.append(dice_mean)
#         csf.append(Dice_val[0] if len(Dice_val) > 0 else dice_mean)
#         gm.append(Dice_val[1] if len(Dice_val) > 1 else dice_mean)
#         wm.append(Dice_val[2] if len(Dice_val) > 2 else dice_mean)

#         NJD_result.append(NJD_val)
#         hcsf.append(h_csf_v)
#         hgm.append(h_gm_v)
#         hwm.append(h_wm_v)
#         ASSD_all.append(assd_mean)

#         hd_csf.append(hd_csf_v)
#         hd_gm.append(hd_gm_v)
#         hd_wm.append(hd_wm_v)
#         HD95_all.append(hd_mean)

#         Runtime_result.append(t_end)

#         # 即时清理显存
#         del input_moving, m_128, m_64, m_32, input_mov_seg, warp_seg_torch
#         torch.cuda.empty_cache()
#         gc.collect()

#     # 🌟 5. 计算当前模型权重的全局平均成绩并追加写入 Excel
#     excel_row = [[
#         model_basename, 
#         np.mean(Dice_result), np.std(Dice_result),
#         np.mean(csf), np.std(csf),
#         np.mean(gm), np.std(gm),
#         np.mean(wm), np.std(wm),                    
#         np.mean(ASSD_all), np.std(ASSD_all),
#         np.mean(hcsf), np.std(hcsf),
#         np.mean(hgm), np.std(hgm),
#         np.mean(hwm), np.std(hwm),
#         np.mean(HD95_all), np.std(HD95_all),
#         np.mean(hd_csf), np.std(hd_csf),
#         np.mean(hd_gm), np.std(hd_gm),
#         np.mean(hd_wm), np.std(hd_wm),
#         np.mean(NJD_result), np.std(NJD_result),
#         np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])
#     ]]            

#     safe_write_excel_append(excel_final_name, excel_row)

#     # 🌟 6. 终端控制台打印汇总
#     print('\n' + '='*25 + f' [{model_basename}] Atlas Summary Statistics ' + '='*25)
#     print('Overall DSC  : {:.4f} ({:.4f})'.format(np.mean(Dice_result), np.std(Dice_result)))
#     print('Overall ASSD : {:.4f} ({:.4f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
#     if has_hd95:
#         print('Overall HD95 : {:.4f} ({:.4f})'.format(np.mean(HD95_all), np.std(HD95_all)))
#     print('-'*70)
#     print('DSC      -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
#         np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)))
#     print('ASSD     -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
#         np.mean(hcsf), np.std(hcsf), np.mean(hgm), np.std(hgm), np.mean(hwm), np.std(hwm)))
#     if has_hd95:
#         print('HD95     -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
#             np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)))
#     print('NJD      -> Mean: {:.6f} ({:.6f})'.format(np.mean(NJD_result), np.std(NJD_result)))
#     print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
#     print('='*80 + '\n')

#     # 清理 Fixed 图像显存
#     del input_fixed, f_128, f_64, f_32
#     torch.cuda.empty_cache()
#     gc.collect()


# if __name__ == "__main__":
#     parser = ArgumentParser()
#     parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    
#     # 路径参数
#     parser.add_argument("--data_dir", type=str, default="/data_10T/dcy/data/OASIS11/", help="OASIS-1 base data folder")
#     parser.add_argument("--feature_dir", type=str, default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/", help="Pre-extracted SAM feature folder")
#     parser.add_argument("--atlas_prefix", type=str, default="OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc", help="Atlas file prefix")
    
#     # 支持通配符匹配所有权重 (用于筛选最佳权重，例如 *.pth 或者 200_Regmodel.pth)
#     parser.add_argument("--model_path", type=str, default="model_result/OASIS1_NICENET-1e-5s_qupinghua/*.pth", help="Model checkpoint path or wildcard pattern")
#     parser.add_argument("--excel_final_name", type=str, default="excel/OASIS1_Atlas_Summary.xlsx", help="Excel output path")

#     args = parser.parse_args()

#     get_models = glob.glob(args.model_path)
#     if len(get_models) == 0:
#         if os.path.isdir(args.model_path):
#             get_models = glob.glob(os.path.join(args.model_path, "*.pth"))
#         elif os.path.exists(args.model_path):
#             get_models = [args.model_path]

#     if len(get_models) == 0:
#         raise FileNotFoundError(f"❌ 未找到任何匹配的权重文件，请检查您的 --model_path 参数: {args.model_path}")

#     def get_epoch_num(path):
#         filename = os.path.basename(path)
#         match = re.search(r'(\d+)', filename)
#         return int(match.group(1)) if match else 0

#     sorted_models = sorted(get_models, key=get_epoch_num)
#     print(f"\nFound {len(sorted_models)} OASIS-1 model checkpoints to evaluate. Sorted list:\n", "\n".join(sorted_models))

#     for current_model in sorted_models:
#         test_atlas(
#             gpu_id=args.gpu,
#             data_dir=args.data_dir,
#             feature_dir=args.feature_dir,
#             atlas_prefix=args.atlas_prefix,
#             model_path=current_model,
#             excel_final_name=args.excel_final_name
#         )


import SimpleITK as sitk
import numpy as np

# 随意挑一张你的 OASIS1 训练图
img_path = "/data_10T/dcy/data/OASIS11/train/OAS1_0002_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz" # 换成你实际的文件名
img = sitk.GetArrayFromImage(sitk.ReadImage(img_path))

print("数据类型 (dtype):", img.dtype)
print("最小值 (Min)    :", np.min(img))
print("最大值 (Max)    :", np.max(img))