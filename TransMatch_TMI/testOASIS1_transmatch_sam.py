# import warnings
# warnings.filterwarnings("ignore", category=UserWarning)
# import numpy as np
# np.bool = bool 

# # python imports
# import os
# import glob
# import sys
# import argparse
# import re
# import time 

# # external imports
# import torch
# import SimpleITK as sitk

# # internal imports
# from write_excel import *
# from utils import losses
# # 🌟 载入计算 HD95 距离的库
# try:
#     from metrics import mutil_hd95 as hd95
# except ImportError:
#     hd95 = None

# # 载入兼容的 TransMatch 与 STN
# from Models.TransMatch_sam import TransMatch
# from Models.STN import SpatialTransformer

# # ==========================================
# # 安全写入辅助函数
# # ==========================================
# def safe_write_excel_append(path, value, sheet_name="sheet1"):
#     dir_name = os.path.dirname(path)
#     if dir_name and not os.path.exists(dir_name):
#         os.makedirs(dir_name, exist_ok=True)
        
#     if not os.path.exists(path):
#         write_excel_xls(path, sheet_name, value)
#     else:
#         write_excel_xls_append(path, value)

# # ==========================================
# # 指标评测函数（OASIS1 的 fseg 标签通常为 1:CSF, 2:GM, 3:WM）
# # ==========================================
# def compute_label_dice(gt, pred):
#     cls_lst = [1, 2, 3]   # 1:脑脊液, 2:脑灰质, 3:脑白质
#     dice_lst = []
#     for cls in cls_lst:
#         dice = losses.DSC(gt == cls, pred == cls)
#         dice_lst.append(dice)
#     return dice_lst

# def Dice(vol1, vol2, labels=[1, 2, 3]):
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))

#     if len(labels) == 0:
#         return [0.0]
        
#     dicem = []
#     for lab in labels:
#         vol1l = (vol1 == lab)
#         vol2l = (vol2 == lab)
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)
#         dicem.append(top / bottom)
#     return dicem

# def NJD(flow):
#     # flow shape: [1, H, W, D, 3]
#     D_y = (flow[:, 1:, :-1, :-1, :] - flow[:, :-1, :-1, :-1, :])
#     D_x = (flow[:, :-1, 1:, :-1, :] - flow[:, :-1, :-1, :-1, :])
#     D_z = (flow[:, :-1, :-1, 1:, :] - flow[:, :-1, :-1, :-1, :])
#     D1 = (D_x[..., 0] + 1) * ((D_y[..., 1] + 1) * (D_z[..., 2] + 1) - D_z[..., 1] * D_y[..., 2])
#     D2 = (D_x[..., 1]) * (D_y[..., 0] * (D_z[..., 2] + 1) - D_y[..., 2] * D_x[..., 0])
#     D3 = (D_x[..., 2]) * (D_y[..., 0] * D_z[..., 1] - (D_y[..., 1] + 1) * D_z[..., 0])
#     D = D1 - D2 + D3
#     a = np.minimum(D, 0)
#     b = len(a.nonzero()[0]) 
#     return b / (1 * 160 * 192 * 160)

# def make_dirs(test_result_dir):
#     if not os.path.exists(test_result_dir):
#         os.makedirs(test_result_dir, exist_ok=True)

# def test(get_models, args):
#     make_dirs(args.test_result)
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
#     # 🌟 1. 精准对齐截图：载入 Fixed 模板及 fseg 标签
#     fixed_path = os.path.join(args.test_dir, "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
#     fixed_seg_path = os.path.join(args.test_dir, "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc_fseg.nii.gz")
    
#     print("Loading fixed atlas: ", fixed_path)
#     if not os.path.exists(fixed_path) or not os.path.exists(fixed_seg_path):
#         raise FileNotFoundError(f"未找到固定模板或标签，请检查路径: {fixed_path}")
        
#     f_img = sitk.ReadImage(fixed_path)
#     input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
#     input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
#     f_seg = sitk.ReadImage(fixed_seg_path)
#     fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
#     fixed_label = torch.from_numpy(fixed_label).to(device).float()
#     fixed_label_np = fixed_label.cpu().numpy()

#     # 🌟 2. 载入 Fixed 的 SAM 离线多级特征（与训练完全对齐）
#     fixed_feats = None
#     if args.use_sam:
#         print("Loading fixed atlas SAM features...")
#         fixed_sub_name = "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc"
#         fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
#         fixed_feat_64_path  = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
#         fixed_feat_32_path  = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

#         fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
#         fixed_feat_64  = torch.load(fixed_feat_64_path, map_location='cpu')
#         fixed_feat_32  = torch.load(fixed_feat_32_path, map_location='cpu')

#         # 维度校验与纠偏：降回 5 维 [D, S, C, H, W] 再扩维 batch
#         if fixed_feat_128.dim() == 6: fixed_feat_128 = fixed_feat_128.squeeze(0)
#         if fixed_feat_64.dim() == 6:  fixed_feat_64  = fixed_feat_64.squeeze(0)
#         if fixed_feat_32.dim() == 6:  fixed_feat_32  = fixed_feat_32.squeeze(0)

#         fixed_feat_128 = fixed_feat_128.unsqueeze(0).to(device).float()
#         fixed_feat_64  = fixed_feat_64.unsqueeze(0).to(device).float()
#         fixed_feat_32  = fixed_feat_32.unsqueeze(0).to(device).float()
#         fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

#     # 🌟 3. 精准对齐截图：读取 test/image 文件夹下的所有 Moving 图像
#     test_file_lst = sorted(glob.glob(os.path.join(args.test_dir, 'image', '*.nii.gz')))
#     print("The number of test data: ", len(test_file_lst))
    
#     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)) if re.search(r'/(\d+)\.pth$', x) else 0)
    
#     for a in range(len(sorted_models)):
#         current_model = sorted_models[a]
#         print('\n' + '='*50)
#         print('Current model: ', current_model)
#         print('='*50)
        
#         model = TransMatch(args).to(device)
#         model.load_state_dict(torch.load(current_model, map_location=device), strict=False)
#         model.eval()
        
#         STN_img = SpatialTransformer(mode='bilinear').to(device).eval()
#         STN_label = SpatialTransformer(mode='nearest').to(device).eval()
        
#         # 指标统计池
#         DSC_all, csf, gm, wm = [], [], [], []
#         ASSD_all, assd_csf, assd_gm, assd_wm = [], [], [], []
#         HD95_all, hd_csf, hd_gm, hd_wm = [], [], [], []
#         jacob, Runtime_result = [], []
        
#         for file in test_file_lst:
#             name = os.path.basename(file)
#             base_name_clean = name.replace('.nii.gz', '').replace('.nii', '')
            
#             # 读 Moving 图像
#             input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
#             input_moving = torch.from_numpy(input_moving).to(device).float()
            
#             # 🌟 4. 精准对齐截图：查找 test/label 文件夹下对应的 _fseg.nii.gz 标签
#             label_file = os.path.join(args.test_dir, 'label', base_name_clean + '_fseg.nii.gz')
#             if not os.path.exists(label_file):
#                 print(f"Warning: Label not found: {label_file}, skipping.")
#                 continue
                
#             input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
#             input_label = torch.from_numpy(input_label).to(device).float()   
            
#             # 🌟 5. 载入 Moving 对应的 SAM 多级特征
#             moving_feats = None
#             if args.use_sam:
#                 m_feat_128_path = os.path.join(args.feature_dir, base_name_clean + '_fused_128.pt')
#                 m_feat_64_path  = os.path.join(args.feature_dir, base_name_clean + '_fused_64.pt')
#                 m_feat_32_path  = os.path.join(args.feature_dir, base_name_clean + '_src_32.pt')

#                 m_feat_128 = torch.load(m_feat_128_path, map_location='cpu')
#                 m_feat_64  = torch.load(m_feat_64_path, map_location='cpu')
#                 m_feat_32  = torch.load(m_feat_32_path, map_location='cpu')

#                 if m_feat_128.dim() == 6: m_feat_128 = m_feat_128.squeeze(0)
#                 if m_feat_64.dim() == 6:  m_feat_64  = m_feat_64.squeeze(0)
#                 if m_feat_32.dim() == 6:  m_feat_32  = m_feat_32.squeeze(0)

#                 m_feat_128 = m_feat_128.unsqueeze(0).to(device).float()
#                 m_feat_64  = m_feat_64.unsqueeze(0).to(device).float()
#                 m_feat_32  = m_feat_32.unsqueeze(0).to(device).float()
#                 moving_feats = (m_feat_128, m_feat_64, m_feat_32)
            
#             # 推理变形场
#             t = time.time()
#             with torch.no_grad():
#                 if args.use_sam:
#                     flow1 = model(input_moving, input_fixed, moving_feats, fixed_feats)
#                 else:
#                     flow1 = model(input_moving, input_fixed)
#             Runtime_val = time.time() - t
            
#             # 变形配准标签
#             warp_seg = STN_label(input_label, flow1)
#             warp_seg_np = warp_seg.detach().cpu().numpy().squeeze()
#             fix_seg_np = fixed_label.detach().cpu().numpy().squeeze()
           
#             # 1. 计算 DSC (%)
#             Dice_val = Dice(warp_seg_np, fix_seg_np, labels=[1, 2, 3])
#             Dice_val_pct = [d * 100 for d in Dice_val]
#             dice_mean = np.mean(Dice_val_pct)
            
#             # 2. 计算 ASSD
#             assd_c, assd_g, assd_w, a_mean = 0.0, 0.0, 0.0, 0.0
#             try:
#                 assd_res = losses.mutil_ASSD(fixed_label_np[0, 0, ...], warp_seg_np)
#                 if len(assd_res[0]) >= 4:
#                     assd_c, assd_g, assd_w, a_mean = assd_res[0][0], assd_res[0][1], assd_res[0][2], assd_res[0][3]
#                 else:
#                     a_mean = np.mean(assd_res[0])
#             except Exception as e:
#                 pass
            
#             # 3. 计算 HD95
#             hd_c, hd_g, hd_w, h_mean = 0.0, 0.0, 0.0, 0.0
#             try:
#                 if hd95 is not None:
#                     hd_res = hd95(warp_seg_np, fixed_label_np[0, 0, ...])
#                     if len(hd_res[0]) >= 4:
#                         hd_c, hd_g, hd_w, h_mean = hd_res[0][0], hd_res[0][1], hd_res[0][2], hd_res[0][3]
#                     else:
#                         h_mean = np.mean(hd_res[0])
#             except Exception as e:
#                 pass
            
#             # 4. 计算 NJD (%)
#             flow = flow1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#             NJD_val = NJD(flow) * 100
            
#             print("name: {}, Mean DSC: {:.2f}%, CSF: {:.2f}%, GM: {:.2f}%, WM: {:.2f}%, "
#                   "Mean ASSD: {:.4f}, Mean HD95: {:.3f}mm, NJD: {:.4f}%, Time: {:.4f}s".format(
#                   name, dice_mean, Dice_val_pct[0], Dice_val_pct[1], Dice_val_pct[2],
#                   a_mean, h_mean, NJD_val, Runtime_val), flush=True)
            
#             DSC_all.append(dice_mean)
#             csf.append(Dice_val_pct[0])
#             gm.append(Dice_val_pct[1])
#             wm.append(Dice_val_pct[2])
            
#             ASSD_all.append(a_mean)
#             assd_csf.append(assd_c)
#             assd_gm.append(assd_g)
#             assd_wm.append(assd_w)
            
#             HD95_all.append(h_mean)
#             hd_csf.append(hd_c)
#             hd_gm.append(hd_g)
#             hd_wm.append(hd_w)
            
#             jacob.append(NJD_val)
#             Runtime_result.append(Runtime_val)
            
#             safe_write_excel_append(args.excel_tmp_name, [[current_model, np.mean(DSC_all), np.std(DSC_all)]])
            
#         final_row = [[
#             current_model,
#             np.mean(DSC_all), np.std(DSC_all),
#             np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm),
#             np.mean(ASSD_all), np.std(ASSD_all),
#             np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm),
#             np.mean(HD95_all), np.std(HD95_all),
#             np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm),
#             np.mean(jacob), np.std(jacob),
#             np.mean(Runtime_result[1:] if len(Runtime_result) > 1 else Runtime_result),
#             np.std(Runtime_result[1:] if len(Runtime_result) > 1 else Runtime_result)
#         ]]
#         safe_write_excel_append(args.excel_final_name, final_row)
        
#         print('\n' + '-'*30 + ' OASIS1 Summary Statistics ' + '-'*30)
#         print('Overall DSC  : {:.2f}% ({:.2f}%)'.format(np.mean(DSC_all), np.std(DSC_all)))
#         print('Overall ASSD : {:.4f} ({:.4f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
#         print('Overall HD95 : {:.3f}mm ({:.3f}mm)'.format(np.mean(HD95_all), np.std(HD95_all)))
#         print('-'*70)
#         print('DSC (%)  -> CSF: {:.2f} ({:.2f}) | GM: {:.2f} ({:.2f}) | WM: {:.2f} ({:.2f})'.format(
#             np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)))
#         print('ASSD     -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
#             np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm)))
#         print('HD95     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
#             np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)))
#         print('-'*70)
#         print('NJD (%)  -> Mean: {:.4f}% ({:.4f}%)'.format(np.mean(jacob), np.std(jacob)))
#         print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(
#             np.mean(Runtime_result[1:] if len(Runtime_result) > 1 else Runtime_result),
#             np.std(Runtime_result[1:] if len(Runtime_result) > 1 else Runtime_result)))
#         print('-'*80 + '\n')

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--use_sam", type=bool, help="whether to use SAM", dest="use_sam", default=True)
#     parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
    
#     # 🌟 路径与截图100%对齐
#     parser.add_argument("--test_dir", type=str, dest="test_dir", 
#                         default="/home/chaosuan/dcy/data/OASIS1/test/")
#     parser.add_argument("--feature_dir", type=str, dest="feature_dir", 
#                         default="/home/chaosuan/dcy/data/OASIS1/OASIS1_Inference_Results/")
#     parser.add_argument("--model_dir", type=str, dest="model_dir", 
#                         default="model/TransMatch_with_SAM/OASIS1_Atlas/")
    
#     parser.add_argument("--test_result", type=str, dest="test_result", default="img/OASIS1/")
#     parser.add_argument("--excel_tmp_name", type=str, dest="excel_tmp_name", default="OASIS1_Transmatch_tmp.xlsx")
#     parser.add_argument("--excel_final_name", type=str, dest="excel_final_name", 
#                         default="/home/chaosuan/dcy/data/OASIS1/excel/OASIS1_transmatch_final.xlsx")
#     parser.add_argument("--sim_loss", type=str, dest="sim_loss", default='ncc')

#     args = parser.parse_args()
    
#     # 查找模型权重：支持指定 400.pth 或遍历 model_dir 下的所有 pth
#     get_models = glob.glob(os.path.join(args.model_dir, '290.pth'))
#     if len(get_models) == 0:
#         get_models = glob.glob(os.path.join(args.model_dir, '*.pth'))
        
#     test(get_models, args)
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
np.bool = bool

import os
import glob
import time
import argparse
import torch
import SimpleITK as sitk

from utils import losses
try:
    from metrics import mutil_hd95 as hd95
except ImportError:
    hd95 = None

from Models.TransMatch_sam import TransMatch
from Models.STN import SpatialTransformer


def str2bool(v):
    return str(v).lower() in ('yes', 'true', 't', '1')


def Dice(vol1, vol2, labels=[1, 2, 3]):
    dicem = []
    for lab in labels:
        vol1l = (vol1 == lab)
        vol2l = (vol2 == lab)
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.maximum(np.sum(vol1l) + np.sum(vol2l), np.finfo(float).eps)
        dicem.append(top / bottom)
    return dicem


def NJD(flow):
    # flow shape: [1, H, W, D, 3]
    D_y = (flow[:, 1:, :-1, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_x = (flow[:, :-1, 1:, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_z = (flow[:, :-1, :-1, 1:, :] - flow[:, :-1, :-1, :-1, :])
    D1 = (D_x[..., 0] + 1) * ((D_y[..., 1] + 1) * (D_z[..., 2] + 1) - D_z[..., 1] * D_y[..., 2])
    D2 = (D_x[..., 1]) * (D_y[..., 0] * (D_z[..., 2] + 1) - D_y[..., 2] * D_x[..., 0])
    D3 = (D_x[..., 2]) * (D_y[..., 0] * D_z[..., 1] - (D_y[..., 1] + 1) * D_z[..., 0])
    D = D1 - D2 + D3
    a = np.minimum(D, 0)
    return len(a.nonzero()[0]) / (1 * 160 * 192 * 160)


def load_sam_feats(feature_dir, sub_name, device):
    f128 = torch.load(os.path.join(feature_dir, f"{sub_name}_fused_128.pt"), map_location='cpu')
    f64  = torch.load(os.path.join(feature_dir, f"{sub_name}_fused_64.pt"), map_location='cpu')
    f32  = torch.load(os.path.join(feature_dir, f"{sub_name}_src_32.pt"), map_location='cpu')

    if f128.dim() == 6: f128 = f128.squeeze(0)
    if f64.dim() == 6:  f64  = f64.squeeze(0)
    if f32.dim() == 6:  f32  = f32.squeeze(0)

    return (
        f128.unsqueeze(0).to(device).float(),
        f64.unsqueeze(0).to(device).float(),
        f32.unsqueeze(0).to(device).float()
    )


def main(args):
    os.makedirs(args.test_result, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    # 1. 加载固定模板 OAS30981_MR_d0074 及标签
    fixed_name = "OAS30981_MR_d0074-reorient-n3-stripped-n3"
    fixed_path = os.path.join(args.test_dir, f"{fixed_name}.nii.gz")
    fixed_seg_path = os.path.join(args.test_dir, f"{fixed_name}_fseg.nii.gz")

    f_img = sitk.ReadImage(fixed_path)
    input_fixed = torch.from_numpy(sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]).to(device).float()
    fix_seg_np = sitk.GetArrayFromImage(sitk.ReadImage(fixed_seg_path))

    # 2. 精准定位目标移动图像及标签 (OAS31142_MR_d1267)
    mov_matches = glob.glob(os.path.join(args.test_dir, 'image', f"*{args.target_sub}*.nii.gz"))
    if not mov_matches:
        raise FileNotFoundError(f"未找到包含 {args.target_sub} 的移动图像")
    mov_path = mov_matches[0]
    mov_file = os.path.basename(mov_path)
    mov_name = mov_file.replace('.nii.gz', '').replace('.nii', '')

    mov_label_path = os.path.join(args.test_dir, 'label', mov_file)
    if not os.path.exists(mov_label_path):
        mov_label_path = os.path.join(args.test_dir, 'label', f"{mov_name}_fseg.nii.gz")

    input_moving = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_path))[np.newaxis, np.newaxis, ...]).to(device).float()
    input_label  = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_label_path))[np.newaxis, np.newaxis, ...]).to(device).float()

    # 3. 加载 SAM 特征（如果启用）
    fixed_feats, moving_feats = None, None
    if args.use_sam:
        fixed_feats  = load_sam_feats(args.feature_dir, fixed_name, device)
        moving_feats = load_sam_feats(args.feature_dir, mov_name, device)

    # 4. 加载模型并单次推理
    model = TransMatch(args).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device), strict=False)
    model.eval()

    STN_img   = SpatialTransformer(mode='bilinear').to(device).eval()
    STN_label = SpatialTransformer(mode='nearest').to(device).eval()

    t0 = time.time()
    with torch.no_grad():
        if args.use_sam:
            flow = model(input_moving, input_fixed, moving_feats, fixed_feats)
        else:
            flow = model(input_moving, input_fixed)
    runtime = time.time() - t0

    warp_img = STN_img(input_moving, flow)
    warp_seg = STN_label(input_label, flow)

    warp_img_np = warp_img.cpu().numpy().squeeze()
    warp_seg_np = warp_seg.cpu().numpy().squeeze()

    # 5. 保存 3 个输出文件
    tag = "with_SFF" if args.use_sam else "baseline"

    out_img = sitk.GetImageFromArray(warp_img_np.astype(np.float32))
    out_img.CopyInformation(f_img)
    sitk.WriteImage(out_img, os.path.join(args.test_result, f"TransMatch_{tag}_{mov_name}_warped_img.nii.gz"))

    out_seg = sitk.GetImageFromArray(warp_seg_np.astype(np.uint8))
    out_seg.CopyInformation(f_img)
    sitk.WriteImage(out_seg, os.path.join(args.test_result, f"TransMatch_{tag}_{mov_name}_warped_seg.nii.gz"))

    flow_np = flow.cpu().squeeze(0).permute(1, 2, 3, 0).numpy().astype(np.float32)
    out_flow = sitk.GetImageFromArray(flow_np, isVector=True)
    out_flow.CopyInformation(f_img)
    sitk.WriteImage(out_flow, os.path.join(args.test_result, f"TransMatch_{tag}_{mov_name}_flow.nii.gz"))

    # 6. 计算并打印该样本评测指标
    dsc_pct = [d * 100 for d in Dice(warp_seg_np, fix_seg_np, labels=[1, 2, 3])]
    dsc_mean = np.mean(dsc_pct)

    assd_c, assd_g, assd_w, assd_mean = 0.0, 0.0, 0.0, 0.0
    try:
        assd_res = losses.mutil_ASSD(fix_seg_np, warp_seg_np)
        if len(assd_res[0]) >= 4:
            assd_c, assd_g, assd_w, assd_mean = assd_res[0][0], assd_res[0][1], assd_res[0][2], assd_res[0][3]
        else:
            assd_mean = np.mean(assd_res[0])
    except Exception:
        pass

    hd_c, hd_g, hd_w, hd_mean = 0.0, 0.0, 0.0, 0.0
    try:
        if hd95 is not None:
            hd_res = hd95(warp_seg_np, fix_seg_np)
            if len(hd_res[0]) >= 4:
                hd_c, hd_g, hd_w, hd_mean = hd_res[0][0], hd_res[0][1], hd_res[0][2], hd_res[0][3]
            else:
                hd_mean = np.mean(hd_res[0])
    except Exception:
        pass

    njd_pct = NJD(flow.cpu().permute(0, 2, 3, 4, 1).numpy()) * 100

    print('=' * 60)
    print(f"样本: {mov_file} -> {fixed_name}.nii.gz ({tag})")
    print(f"DSC  : Mean = {dsc_mean:.2f}% | CSF = {dsc_pct[0]:.2f}%, GM = {dsc_pct[1]:.2f}%, WM = {dsc_pct[2]:.2f}%")
    print(f"ASSD : Mean = {assd_mean:.4f} mm | CSF = {assd_c:.4f}, GM = {assd_g:.4f}, WM = {assd_w:.4f}")
    print(f"HD95 : Mean = {hd_mean:.3f} mm | CSF = {hd_c:.3f}, GM = {hd_g:.3f}, WM = {hd_w:.3f}")
    print(f"NJD  : {njd_pct:.4f}% | Runtime: {runtime:.4f}s")
    print(f"输出目录: {args.test_result}")
    print('=' * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_sam", type=str2bool, default=True)
    parser.add_argument("--gpu", type=str, default='1')
    parser.add_argument("--target_sub", type=str, default="d1267")
    parser.add_argument("--test_dir", type=str, default="/home/chaosuan/dcy/data/OASIS3/")
    parser.add_argument("--feature_dir", type=str, default="/home/chaosuan/dcy/data/OASIS3/OASIS3_Features/")
    parser.add_argument("--model_path", type=str, default="model/TransMatch_with_SAM/OASIS1_Atlas/280.pth")
    parser.add_argument("--test_result", type=str, default="img/OASIS3/")
    parser.add_argument("--sim_loss", type=str, default='ncc')

    args = parser.parse_args()
    main(args)