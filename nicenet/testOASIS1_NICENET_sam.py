# # -*- coding: utf-8 -*-
# """
# 动态LSDF (NICENET - OASIS1 真实特征评估与切片导出脚本)
# 1. 真实特征路径: /data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results
# 2. 评估范围: 严格针对 CSF(1), GM(2), WM(3)
# 3. 自动导出 OAS1_0003 的 ITK-SNAP 3 标准文件 (isVector=True, 背景置零)
# """

# import os
# import sys
# import glob
# import inspect
# import time
# import warnings
# warnings.filterwarnings("ignore")

# import numpy as np
# if not hasattr(np, 'bool'):
#     np.bool = bool
# if not hasattr(np, 'int'):
#     np.int = int
# if not hasattr(np, 'float'):
#     np.float = float

# import SimpleITK as sitk
# import torch
# import torch.nn.functional as F
# from argparse import ArgumentParser

# # project imports
# sys.path.append('ext/medipy-lib')
# from medipy.metrics import dice, Get_Jac
# from metrics import mutil_ASSD as assd

# import write_excel

# try:
#     from metrics import mutil_hd95 as hd95
#     has_hd95 = True
# except ModuleNotFoundError:
#     has_hd95 = False

# from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer


# def safe_write_excel_append(path, value, sheet_name="sheet1"):
#     dir_name = os.path.dirname(path)
#     if dir_name and not os.path.exists(dir_name):
#         os.makedirs(dir_name, exist_ok=True)
#     if not os.path.exists(path):
#         write_excel.write_excel_xls(path, sheet_name, value)
#     else:
#         write_excel.write_excel_xls_append(path, value)


# def save_visualization_files(warp_tensor, pred_label_tensor, flow_tensor, ref_img_sitk, save_dir, prefix):
#     os.makedirs(save_dir, exist_ok=True)

#     # 1. 保存配准后灰度图
#     warp_np = warp_tensor.detach().cpu().squeeze().numpy().astype(np.float32)
#     warp_sitk = sitk.GetImageFromArray(warp_np)
#     warp_sitk.CopyInformation(ref_img_sitk)
#     warp_path = os.path.join(save_dir, f"{prefix}_warped.nii.gz")
#     sitk.WriteImage(warp_sitk, warp_path)

#     # 2. 保存配准后标签图
#     label_np = pred_label_tensor.detach().cpu().squeeze().numpy().astype(np.int16)
#     label_sitk = sitk.GetImageFromArray(label_np)
#     label_sitk.CopyInformation(ref_img_sitk)
#     label_path = os.path.join(save_dir, f"{prefix}_warped_label.nii.gz")
#     sitk.WriteImage(label_sitk, label_path)

#     # 3. 保存矢量位移场 (置零背景防偏色，isVector=True 激活 Multi-Component)
#     flow_np = flow_tensor.detach().cpu().squeeze(0).permute(1, 2, 3, 0).numpy().astype(np.float32)

#     fixed_arr = sitk.GetArrayFromImage(ref_img_sitk)
#     brain_mask = (fixed_arr > 0)
#     flow_np[~brain_mask] = 0.0

#     flow_sitk = sitk.GetImageFromArray(flow_np, isVector=True)
#     flow_sitk.CopyInformation(ref_img_sitk)
#     flow_path = os.path.join(save_dir, f"{prefix}_flow.nii.gz")
#     sitk.WriteImage(flow_sitk, flow_path)

#     print(f"\n🎉 [可视化保存成功] 样本 {prefix} 的 3 个标准切片文件已保存至:\n   {save_dir}\n")


# def load_sam_features(feature_dir, sub_name, level, device):
#     """载入 SAM 特征，若路径或文件缺失将明确报错，杜绝静默填 0"""
#     if level == 128:
#         file_suffix = '_fused_128.pt'
#         target_size = [80, 96, 80]
#     elif level == 64:
#         file_suffix = '_fused_64.pt'
#         target_size = [40, 48, 40]
#     else:
#         file_suffix = '_src_32.pt'
#         target_size = [20, 24, 20]
        
#     feat_path = os.path.join(feature_dir, sub_name + file_suffix)
#     if not os.path.exists(feat_path):
#         # 兼容去除可能带有的扩展名后缀
#         clean_name = sub_name.replace('.nii.gz', '').replace('.nii', '')
#         feat_path = os.path.join(feature_dir, clean_name + file_suffix)

#     if not os.path.exists(feat_path):
#         raise FileNotFoundError(f"❌ 严重错误：未找到真实的 SAM 特征文件: {feat_path}")

#     feat_pt = torch.load(feat_path, map_location='cpu').float()
#     if feat_pt.dim() == 6:
#         feat_pt = feat_pt.squeeze(0)
#     feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
#     feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
#     feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
        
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


# def test_oasis1(gpu_id, oasis1_root, feature_dir, model_path, excel_final_name, skip_distance=False, vol_size=(160, 192, 160)):
#     device = torch.device('cuda:{}'.format(gpu_id) if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")
#     print(f"Target Feature Pool: {feature_dir}")

#     original_stn_forward = SpatialTransformer.forward
#     def patched_stn_forward(self, src, flow):
#         return original_stn_forward(self, src.float(), flow.float())
#     SpatialTransformer.forward = patched_stn_forward

#     test_img_dir = os.path.join(oasis1_root, "image1") if os.path.exists(os.path.join(oasis1_root, "image1")) else os.path.join(oasis1_root, "image")
#     test_label_dir = os.path.join(oasis1_root, "label1") if os.path.exists(os.path.join(oasis1_root, "label1")) else os.path.join(oasis1_root, "label")

#     # 1. 查找移动测试图像
#     test_file_lst = sorted(glob.glob(os.path.join(test_img_dir, "*.nii.gz")) + glob.glob(os.path.join(test_img_dir, "*.nii")))
#     print("Total moving test images found: ", len(test_file_lst))
#     if len(test_file_lst) == 0:
#         raise FileNotFoundError(f"❌ 未在 {test_img_dir} 中找到测试图像！")

#     # 2. 定位固定参考模板 (OAS1_0457)
#     fixed_name = "OAS1_0457_MR1_mpr_n3_anon_111_t88_masked_gfc"
#     fixed_path = os.path.join(oasis1_root, fixed_name + ".nii.gz")
    
#     # 优先匹配带三分类的标签
#     fixed_seg_candidates = [
#         os.path.join(oasis1_root, "label1", fixed_name + "_fseg.nii.gz"),
#         os.path.join(oasis1_root, "label1", fixed_name + ".nii.gz"),
#         os.path.join(oasis1_root, fixed_name + "_fseg.nii.gz"),
#         os.path.join(test_label_dir, fixed_name + "_fseg.nii.gz")
#     ]
#     fixed_seg_path = next((p for p in fixed_seg_candidates if os.path.exists(p)), None)

#     if not os.path.exists(fixed_path) or fixed_seg_path is None:
#         raise FileNotFoundError(f"❌ 未找到固定模板图像或其标签：{fixed_path}")

#     print(f"Fixed Image : {fixed_path}")
#     print(f"Fixed Label : {fixed_seg_path}")

#     fixed_ref_sitk = sitk.ReadImage(fixed_path)
#     fixed_img_data = sitk.GetArrayFromImage(fixed_ref_sitk)
#     input_fixed = torch.from_numpy(fixed_img_data).unsqueeze(0).unsqueeze(0).to(device).float()
    
#     fix_seg = sitk.GetArrayFromImage(sitk.ReadImage(fixed_seg_path))
    
#     # 严格统一评估标准为 1, 2, 3 (CSF, GM, WM)
#     eval_labels = np.array([1, 2, 3])

#     # 预载入 Fixed SAM 特征
#     f_128 = load_sam_features(feature_dir, fixed_name, 128, device)
#     f_64  = load_sam_features(feature_dir, fixed_name, 64, device)
#     f_32  = load_sam_features(feature_dir, fixed_name, 32, device)
#     fixed_feats = (f_128, f_64, f_32)

#     # 3. 载入模型
#     model = RegistrationNet(dim=3, vol_size=vol_size).to(device)
#     ckpt = torch.load(model_path, map_location=device)
#     model.load_state_dict(ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt, strict=False)
#     model.eval()
#     print('Successfully loaded PyTorch model: ', model_path)

#     stn_bilinear = get_spatial_transformer(vol_size, mode='bilinear', device=device)
#     stn_nearest = get_spatial_transformer(vol_size, mode='nearest', device=device)

#     Dice_result, csf, gm, wm = [], [], [], []
#     NJD_result = []
#     hcsf, hgm, hwm, ASSD_all = [], [], [], []
#     Runtime_result = []

#     # 4. 循环测试
#     for idx, file_j in enumerate(test_file_lst):
#         mov_name = os.path.basename(file_j)
#         base_name_mov = mov_name.replace('.nii.gz', '').replace('.nii', '')
#         if base_name_mov == fixed_name:
#             continue

#         mov_img_data = sitk.GetArrayFromImage(sitk.ReadImage(file_j))
#         input_moving = torch.from_numpy(mov_img_data).unsqueeze(0).unsqueeze(0).to(device).float()

#         # 查找移动图像对应标签
#         matched_mov_labels = glob.glob(os.path.join(test_label_dir, base_name_mov + "*"))
#         if len(matched_mov_labels) == 0:
#             # 兼容前缀匹配
#             matched_mov_labels = glob.glob(os.path.join(test_label_dir, base_name_mov[:12] + "*"))
#         if len(matched_mov_labels) == 0:
#             print(f"⚠️ 找不到 Moving 标签，跳过: {base_name_mov}")
#             continue

#         mov_seg = sitk.GetArrayFromImage(sitk.ReadImage(matched_mov_labels[0]))
#         input_mov_seg = torch.from_numpy(mov_seg).unsqueeze(0).unsqueeze(0).to(device).float()

#         mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
#         mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
#         mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)

#         m_128 = load_sam_features(feature_dir, base_name_mov, 128, device)
#         m_64  = load_sam_features(feature_dir, base_name_mov, 64, device)
#         m_32  = load_sam_features(feature_dir, base_name_mov, 32, device)
#         moving_feats = (m_128, m_64, m_32)

#         t_start = time.time()
#         with torch.no_grad():
#             outputs = model(
#                 input_moving, input_fixed,
#                 moving_feats=moving_feats, fixed_feats=fixed_feats,
#                 mov_down_2=mov_down_2, mov_down_4=mov_down_4, mov_down_8=mov_down_8
#             )
#             flow_1 = outputs[0].float()
#             t_end = time.time() - t_start

#             warp_img_torch = stn_bilinear(input_moving, flow_1)
#             warp_seg_torch = stn_nearest(input_mov_seg, flow_1)
#             warp_seg = warp_seg_torch.squeeze().cpu().numpy()

#             # 🌟 遇到 OAS1_0003，自动导出符合 ITK-SNAP 规范的 3 个切片文件
#             if "0003" in base_name_mov:
#                 vis_save_dir = "/home/data_10T/dcy/data/VMSAM_LPBA/baseline/OASIS1_NICENET_vis"
#                 save_visualization_files(
#                     warp_tensor=warp_img_torch,
#                     pred_label_tensor=warp_seg_torch,
#                     flow_tensor=flow_1,
#                     ref_img_sitk=fixed_ref_sitk,
#                     save_dir=vis_save_dir,
#                     prefix="OAS1_0003"
#                 )

#         # 1. 计算 Dice
#         Dice_val, _ = dice(warp_seg, fix_seg, eval_labels, nargout=2)
#         dice_mean = np.mean(Dice_val) * 100

#         # 2. 计算折叠率
#         flow_numpy = flow_1.permute(0, 2, 3, 4, 1).cpu().numpy()
#         njd_val = float(Get_Jac(flow_numpy)) * 100

#         # 3. 计算 ASSD（可选）
#         assd_mean = 0.0
#         if not skip_distance:
#             try:
#                 h = assd(warp_seg, fix_seg)
#                 assd_mean = np.mean([h[0][i] for i in range(len(h[0]))])
#                 hcsf.append(h[0][0]); hgm.append(h[0][1]); hwm.append(h[0][2])
#                 ASSD_all.append(assd_mean)
#             except Exception:
#                 pass

#         if not skip_distance and len(ASSD_all) > 0:
#             print(f"[{idx+1:02d}/{len(test_file_lst)}] {base_name_mov[:12]} -> {fixed_name[:12]} | "
#                   f"Dice: {dice_mean:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | "
#                   f"ASSD: {assd_mean:.4f} | 🌟 NJD: {njd_val:.4f}% | Time: {t_end:.3f}s", flush=True)
#         else:
#             print(f"[{idx+1:02d}/{len(test_file_lst)}] {base_name_mov[:12]} -> {fixed_name[:12]} | "
#                   f"Dice: {dice_mean:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | "
#                   f"🌟 NJD: {njd_val:.4f}% | Time: {t_end:.3f}s", flush=True)

#         Dice_result.append(dice_mean)
#         csf.append(Dice_val[0] * 100)
#         gm.append(Dice_val[1] * 100)
#         wm.append(Dice_val[2] * 100)
#         NJD_result.append(njd_val)
#         Runtime_result.append(t_end)

#         del input_moving, m_128, m_64, m_32, input_mov_seg, warp_seg_torch, flow_1
#         torch.cuda.empty_cache()

#     print('\n' + '='*35 + ' OASIS-1 测试汇总 ' + '='*35)
#     print(f'Overall DSC      : {np.mean(Dice_result):.2f}% (±{np.std(Dice_result):.2f}%)')
#     if not skip_distance and len(ASSD_all) > 0:
#         print(f'Overall ASSD     : {np.mean(ASSD_all):.4f} (±{np.std(ASSD_all):.4f})')
#     print('-'*80)
#     print(f'DSC (%)  -> CSF: {np.mean(csf):.2f}% | GM: {np.mean(gm):.2f}% | WM: {np.mean(wm):.2f}%')
#     print(f'🌟 NJD (%) -> Mean: {np.mean(NJD_result):.4f}% (±{np.std(NJD_result):.4f}%)')
#     print('='*85 + '\n')

#     b = [[
#         model_path,
#         np.mean(Dice_result), np.std(Dice_result),
#         np.mean(csf), np.std(csf),
#         np.mean(gm), np.std(gm),
#         np.mean(wm), np.std(wm),
#         np.mean(ASSD_all) if len(ASSD_all) > 0 else 0.0, np.std(ASSD_all) if len(ASSD_all) > 0 else 0.0,
#         np.mean(hcsf) if len(hcsf) > 0 else 0.0, np.std(hcsf) if len(hcsf) > 0 else 0.0,
#         np.mean(hgm) if len(hgm) > 0 else 0.0, np.std(hgm) if len(hgm) > 0 else 0.0,
#         np.mean(hwm) if len(hwm) > 0 else 0.0, np.std(hwm) if len(hwm) > 0 else 0.0,
#         0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
#         np.mean(NJD_result), np.std(NJD_result),
#         np.mean(Runtime_result), np.std(Runtime_result)
#     ]]

#     try:
#         safe_write_excel_append(excel_final_name, b)
#         print(f"Results appended to: {excel_final_name}")
#     except Exception as e:
#         print(f"⚠️ 写入 Excel 出错: {e}")


# if __name__ == "__main__":
#     parser = ArgumentParser()
#     parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
#     parser.add_argument("--oasis1_root", type=str, default="/data_10T/dcy/data/OASIS1_MY/test", help="OASIS-1 test 目录")
#     # 🌟 指向你的 MedSAM2 特征池
#     parser.add_argument("--feature_dir", type=str, default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results", help="真实大模型特征路径")
#     parser.add_argument("--model_path", type=str, default="model_result/OASIS1_NICENET-1e-5s_qupinghua/290_Regmodel.pth", help="模型权重")
#     parser.add_argument("--excel_final_name", type=str, default="/data_10T/dcy/VoxelMorph/new_excel/OASIS1_VM_SAM_Atlas_0457_FullModel.xlsx", help="Excel 路径")
#     parser.add_argument("--skip_distance", action="store_true", help="跳过 ASSD 快速验证")

#     args = parser.parse_args()

#     test_oasis1(
#         gpu_id=args.gpu,
#         oasis1_root=args.oasis1_root,
#         feature_dir=args.feature_dir,
#         model_path=args.model_path,
#         excel_final_name=args.excel_final_name,
#         skip_distance=args.skip_distance
#     )

# -*- coding: utf-8 -*-
import os
import sys
import glob
import inspect
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
for _alias, _type in [('bool', bool), ('int', int), ('float', float)]:
    if not hasattr(np, _alias):
        try:
            setattr(np, _alias, _type)
        except Exception:
            pass

import SimpleITK as sitk
import torch
import torch.nn.functional as F
from argparse import ArgumentParser

sys.path.append('ext/medipy-lib')
from medipy.metrics import dice, Get_Jac
from metrics import mutil_ASSD as assd
from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer


def save_visualization_files(warp_tensor, pred_label_tensor, flow_tensor, ref_img_sitk, save_dir, prefix):
    os.makedirs(save_dir, exist_ok=True)

    # 1. 保存配准后灰度图
    warp_np = warp_tensor.detach().cpu().squeeze().numpy().astype(np.float32)
    warp_sitk = sitk.GetImageFromArray(warp_np)
    warp_sitk.CopyInformation(ref_img_sitk)
    sitk.WriteImage(warp_sitk, os.path.join(save_dir, f"{prefix}_warped.nii.gz"))

    # 2. 保存配准后标签图
    label_np = pred_label_tensor.detach().cpu().squeeze().numpy().astype(np.int16)
    label_sitk = sitk.GetImageFromArray(label_np)
    label_sitk.CopyInformation(ref_img_sitk)
    sitk.WriteImage(label_sitk, os.path.join(save_dir, f"{prefix}_warped_label.nii.gz"))

    # 3. 保存矢量位移场 (置零背景防偏色，isVector=True)
    flow_np = flow_tensor.detach().cpu().squeeze(0).permute(1, 2, 3, 0).numpy().astype(np.float32)
    fixed_arr = sitk.GetArrayFromImage(ref_img_sitk)
    flow_np[~(fixed_arr > 0)] = 0.0

    flow_sitk = sitk.GetImageFromArray(flow_np, isVector=True)
    flow_sitk.CopyInformation(ref_img_sitk)
    sitk.WriteImage(flow_sitk, os.path.join(save_dir, f"{prefix}_flow.nii.gz"))


def load_sam_features(feature_dir, sub_name, level, device):
    if level == 128:
        file_suffix, target_size = '_fused_128.pt', [80, 96, 80]
    elif level == 64:
        file_suffix, target_size = '_fused_64.pt', [40, 48, 40]
    else:
        file_suffix, target_size = '_src_32.pt', [20, 24, 20]

    clean_name = sub_name.replace('.nii.gz', '').replace('.nii', '')
    feat_path = os.path.join(feature_dir, clean_name + file_suffix)
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"❌ 未找到真实的 SAM 特征文件: {feat_path}")

    feat_pt = torch.load(feat_path, map_location='cpu').float()
    if feat_pt.dim() == 6:
        feat_pt = feat_pt.squeeze(0)
    feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
    feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
    return feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()


def get_spatial_transformer(vol_size, mode, device):
    init_params = inspect.signature(SpatialTransformer.__init__).parameters
    params = [p for p in init_params if p != 'self']
    if len(params) > 0 and params[0] == 'size':
        return SpatialTransformer(vol_size, mode=mode).to(device)
    elif 'size' in params:
        return SpatialTransformer(size=vol_size, mode=mode).to(device)
    else:
        return SpatialTransformer(mode=mode).to(device)


def main(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    original_stn_forward = SpatialTransformer.forward
    def patched_stn_forward(self, src, flow):
        return original_stn_forward(self, src.float(), flow.float())
    SpatialTransformer.forward = patched_stn_forward

    # 1. 加载固定模板 OAS30981_MR_d0074
    fixed_name = "OAS30981_MR_d0074-reorient-n3-stripped-n3"
    fixed_path = os.path.join(args.data_dir, f"{fixed_name}.nii.gz")
    fixed_seg_path = os.path.join(args.data_dir, f"{fixed_name}_fseg.nii.gz")

    fixed_ref_sitk = sitk.ReadImage(fixed_path)
    input_fixed = torch.from_numpy(sitk.GetArrayFromImage(fixed_ref_sitk)).unsqueeze(0).unsqueeze(0).to(device).float()
    fix_seg = sitk.GetArrayFromImage(sitk.ReadImage(fixed_seg_path))

    fixed_feats = (
        load_sam_features(args.feature_dir, fixed_name, 128, device),
        load_sam_features(args.feature_dir, fixed_name, 64, device),
        load_sam_features(args.feature_dir, fixed_name, 32, device)
    )

    # 2. 精准定位目标 Moving 样本 (d1267)
    mov_matches = glob.glob(os.path.join(args.data_dir, 'image', f"*{args.target_sub}*.nii.gz"))
    if not mov_matches:
        raise FileNotFoundError(f"❌ 未在 {args.data_dir}/image 中找到包含 '{args.target_sub}' 的图像")
    file_j = mov_matches[0]
    mov_name = os.path.basename(file_j)
    base_name_mov = mov_name.replace('.nii.gz', '').replace('.nii', '')

    mov_seg_path = os.path.join(args.data_dir, 'label', mov_name)
    if not os.path.exists(mov_seg_path):
        mov_seg_path = os.path.join(args.data_dir, 'label', f"{base_name_mov}_fseg.nii.gz")

    input_moving = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))).unsqueeze(0).unsqueeze(0).to(device).float()
    input_mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_path))).unsqueeze(0).unsqueeze(0).to(device).float()

    mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
    mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
    mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)

    moving_feats = (
        load_sam_features(args.feature_dir, base_name_mov, 128, device),
        load_sam_features(args.feature_dir, base_name_mov, 64, device),
        load_sam_features(args.feature_dir, base_name_mov, 32, device)
    )

    # 3. 加载模型并单次推理
    vol_size = (160, 192, 160)
    model = RegistrationNet(dim=3, vol_size=vol_size).to(device)
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt, strict=False)
    model.eval()

    stn_bilinear = get_spatial_transformer(vol_size, mode='bilinear', device=device)
    stn_nearest = get_spatial_transformer(vol_size, mode='nearest', device=device)

    t_start = time.time()
    with torch.no_grad():
        outputs = model(
            input_moving, input_fixed,
            moving_feats=moving_feats, fixed_feats=fixed_feats,
            mov_down_2=mov_down_2, mov_down_4=mov_down_4, mov_down_8=mov_down_8
        )
        flow_1 = outputs[0].float()
        runtime = time.time() - t_start

        warp_img_torch = stn_bilinear(input_moving, flow_1)
        warp_seg_torch = stn_nearest(input_mov_seg, flow_1)
        warp_seg = warp_seg_torch.squeeze().cpu().numpy()

    # 4. 保存 3 个可视化文件
    save_visualization_files(
        warp_tensor=warp_img_torch,
        pred_label_tensor=warp_seg_torch,
        flow_tensor=flow_1,
        ref_img_sitk=fixed_ref_sitk,
        save_dir=args.save_dir,
        prefix=f"NICENet_{base_name_mov}"
    )

    # 5. 计算并打印评测指标
    eval_labels = np.array([1, 2, 3])
    Dice_val, _ = dice(warp_seg, fix_seg, eval_labels, nargout=2)
    dice_mean = np.mean(Dice_val) * 100

    flow_numpy = flow_1.permute(0, 2, 3, 4, 1).cpu().numpy()
    njd_val = float(Get_Jac(flow_numpy)) * 100

    try:
        h = assd(warp_seg, fix_seg)
        assd_c, assd_g, assd_w = h[0][0], h[0][1], h[0][2]
        assd_mean = np.mean([assd_c, assd_g, assd_w])
    except Exception:
        assd_c, assd_g, assd_w, assd_mean = 0.0, 0.0, 0.0, 0.0

    print('=' * 65)
    print(f"【NICE-Net-SAM】 {mov_name} -> {fixed_name}.nii.gz")
    print(f"DSC  : Mean = {dice_mean:.2f}% | CSF = {Dice_val[0]*100:.2f}%, GM = {Dice_val[1]*100:.2f}%, WM = {Dice_val[2]*100:.2f}%")
    print(f"ASSD : Mean = {assd_mean:.4f} mm | CSF = {assd_c:.4f}, GM = {assd_g:.4f}, WM = {assd_w:.4f}")
    print(f"NJD  : {njd_val:.4f}% | Runtime = {runtime:.4f}s")
    print(f"结果已保存至: {args.save_dir}")
    print('=' * 65)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--target_sub", type=str, default="d1267")
    parser.add_argument("--data_dir", type=str, default="/data_10T/dcy/data/OASIS3/")
    parser.add_argument("--feature_dir", type=str, default="/data_10T/dcy/data/OASIS3/OASIS3_Features/")
    parser.add_argument("--model_path", type=str, default="model_result/OASIS1_NICENET-1e-5s_qupinghua/290_Regmodel.pth")
    parser.add_argument("--save_dir", type=str, default="/data_10T/dcy/data/OASIS3/vis_results/NICENet/")

    args = parser.parse_args()
    main(args)