# -*- coding: utf-8 -*-
"""
NICENET 纯图像基线版 (无大模型特征) - OASIS-3 泛化测试脚本
1. 采用与基线统一的 Atlas-to-Subject 单模板配准评估 (49对，固定 OAS30981 模板)
2. 不加载任何 SAM 特征 (moving_feats=None, fixed_feats=None)
3. 准确输出折叠率 NJD (百分比形式)
4. 支持 --skip_distance 跳过耗时的 ASSD 距离变换
"""

import os
import sys
import glob
import gc
import inspect
import time
import re
from argparse import ArgumentParser

# NumPy 兼容性热补丁
import numpy as np
if not hasattr(np, 'bool'):
    np.bool = bool
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float

import SimpleITK as sitk
import torch
import torch.nn.functional as F

# project imports
sys.path.append('ext/medipy-lib')
from medipy.metrics import dice, Get_Jac
from metrics import mutil_ASSD as assd

import write_excel

try:
    from metrics import mutil_hd95 as hd95
    has_hd95 = True
except ModuleNotFoundError:
    has_hd95 = False

from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer


def safe_write_excel_append(path, value, sheet_name="sheet1"):
    dir_name = os.path.dirname(path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
    if not os.path.exists(path):
        write_excel.write_excel_xls(path, sheet_name, value)
    else:
        write_excel.write_excel_xls_append(path, value)


def get_spatial_transformer(vol_size, mode, device):
    init_params = inspect.signature(SpatialTransformer.__init__).parameters
    params = [p for p in init_params if p != 'self']
    if len(params) > 0 and params[0] == 'size':
        return SpatialTransformer(vol_size, mode=mode).to(device)
    elif 'size' in params:
        return SpatialTransformer(size=vol_size, mode=mode).to(device)
    else:
        return SpatialTransformer(mode=mode).to(device)


def test_oasis3_baseline(gpu_id, oasis3_root, model_path, excel_final_name, skip_distance=False, vol_size=(160, 192, 160)):
    device = torch.device('cuda:{}'.format(gpu_id) if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 劫持 STN 的 forward，保持 float32 运算安全性
    original_stn_forward = SpatialTransformer.forward
    def patched_stn_forward(self, src, flow):
        return original_stn_forward(self, src.float(), flow.float())
    SpatialTransformer.forward = patched_stn_forward

    test_img_dir = os.path.join(oasis3_root, "image")
    test_label_dir = os.path.join(oasis3_root, "label")

    # 1. 查找 OASIS-3 所有移动图像
    test_file_lst = sorted(glob.glob(os.path.join(test_img_dir, "*.nii.gz")) + glob.glob(os.path.join(test_img_dir, "*.nii")))
    print("Total moving test images found: ", len(test_file_lst))
    
    if len(test_file_lst) == 0:
        print(f"❌ 错误：未在 {test_img_dir} 中找到测试图像！")
        return

    # 2. 定位固定参考模板 (OAS30981)
    fixed_name = "OAS30981_MR_d0074-reorient-n3-stripped-n3"
    fixed_path = os.path.join(oasis3_root, fixed_name + ".nii.gz")
    fixed_seg_path = os.path.join(oasis3_root, fixed_name + "_fseg.nii.gz")

    if not os.path.exists(fixed_path):
        fixed_path = os.path.join(test_img_dir, fixed_name + ".nii.gz")
        fixed_seg_path = os.path.join(test_label_dir, fixed_name + "_fseg.nii.gz")

    if not os.path.exists(fixed_path) or not os.path.exists(fixed_seg_path):
        raise FileNotFoundError(f"❌ 未找到固定模板图像或其标签：{fixed_path}")

    print(f"Fixed Image : {fixed_path}")
    print(f"Fixed Label : {fixed_seg_path}")

    # 读取 Fixed 图像与标签
    fixed_img_data = sitk.GetArrayFromImage(sitk.ReadImage(fixed_path))
    input_fixed = torch.from_numpy(fixed_img_data).unsqueeze(0).unsqueeze(0).to(device).float()
    
    fix_seg = sitk.GetArrayFromImage(sitk.ReadImage(fixed_seg_path))
    eval_labels = np.unique(fix_seg)
    eval_labels = eval_labels[eval_labels != 0]

    # 3. 载入纯基线网络
    model = RegistrationNet(dim=3, vol_size=vol_size).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt, strict=False)
    model.eval()
    print('Successfully loaded PyTorch Baseline model: ', model_path)

    stn_nearest = get_spatial_transformer(vol_size, mode='nearest', device=device)

    # 指标收集池
    Dice_result, csf, gm, wm = [], [], [], []
    NJD_result = []
    hcsf, hgm, hwm, ASSD_all = [], [], [], []
    Runtime_result = []

    # 4. 遍历所有移动图像并与固定模板配准
    for idx, file_j in enumerate(test_file_lst):
        mov_name = os.path.basename(file_j)
        base_name_mov = mov_name.replace('.nii.gz', '').replace('.nii', '')
        if base_name_mov == fixed_name:
            continue

        mov_img_data = sitk.GetArrayFromImage(sitk.ReadImage(file_j))
        input_moving = torch.from_numpy(mov_img_data).unsqueeze(0).unsqueeze(0).to(device).float()

        # 查找移动图像对应的标签文件
        matched_mov_labels = glob.glob(os.path.join(test_label_dir, base_name_mov + "*"))
        if len(matched_mov_labels) == 0:
            print(f"⚠️ 找不到 Moving 标签，跳过: {base_name_mov}")
            continue

        mov_seg = sitk.GetArrayFromImage(sitk.ReadImage(matched_mov_labels[0]))
        input_mov_seg = torch.from_numpy(mov_seg).unsqueeze(0).unsqueeze(0).to(device).float()

        # 多尺度下采样输入
        mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
        mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
        mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)

        t_start = time.time()
        with torch.no_grad():
            # 🌟 核心：纯基线模式，完全不传入 SAM 特征 (moving_feats=None, fixed_feats=None)
            outputs = model(
                input_moving, input_fixed,
                moving_feats=None, fixed_feats=None,
                mov_down_2=mov_down_2, mov_down_4=mov_down_4, mov_down_8=mov_down_8
            )
            flow_1 = outputs[0].float()
            t_end = time.time() - t_start

            warp_seg_torch = stn_nearest(input_mov_seg, flow_1)
            warp_seg = warp_seg_torch.squeeze().cpu().numpy()

        # 1. 计算 Dice
        Dice_val, _ = dice(warp_seg, fix_seg, eval_labels, nargout=2)
        dice_mean = np.mean(Dice_val) * 100

        # 2. 计算折叠率 (NJD，转为百分比 %)
        flow_numpy = flow_1.permute(0, 2, 3, 4, 1).cpu().numpy()
        njd_val = float(Get_Jac(flow_numpy)) * 100

        # 3. 计算 ASSD（可选）
        assd_mean = 0.0
        if not skip_distance:
            try:
                h = assd(warp_seg, fix_seg)
                assd_mean = np.mean([h[0][i] for i in range(len(h[0]))])
                hcsf.append(h[0][0]); hgm.append(h[0][1]); hwm.append(h[0][2])
                ASSD_all.append(assd_mean)
            except Exception:
                pass

        if not skip_distance and len(ASSD_all) > 0:
            print(f"[{idx+1:02d}/{len(test_file_lst)}] {base_name_mov[:12]} -> {fixed_name[:12]} | "
                  f"Dice: {dice_mean:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | "
                  f"ASSD: {assd_mean:.4f} | 🌟 NJD: {njd_val:.4f}% | Time: {t_end:.3f}s", flush=True)
        else:
            print(f"[{idx+1:02d}/{len(test_file_lst)}] {base_name_mov[:12]} -> {fixed_name[:12]} | "
                  f"Dice: {dice_mean:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | "
                  f"🌟 NJD: {njd_val:.4f}% | Time: {t_end:.3f}s", flush=True)

        Dice_result.append(dice_mean)
        csf.append(Dice_val[0] * 100)
        gm.append(Dice_val[1] * 100)
        wm.append(Dice_val[2] * 100)
        NJD_result.append(njd_val)
        Runtime_result.append(t_end)

        del input_moving, input_mov_seg, warp_seg_torch, flow_1
        torch.cuda.empty_cache()

    # 5. 终端打印全局汇总统计
    print('\n' + '='*35 + ' OASIS-3 纯基线泛化测试汇总 ' + '='*35)
    print(f'Overall DSC      : {np.mean(Dice_result):.2f}% (±{np.std(Dice_result):.2f}%)')
    if not skip_distance and len(ASSD_all) > 0:
        print(f'Overall ASSD     : {np.mean(ASSD_all):.4f} (±{np.std(ASSD_all):.4f})')
    print('-'*80)
    print(f'DSC (%)  -> CSF: {np.mean(csf):.2f}% (±{np.std(csf):.2f}%) | GM: {np.mean(gm):.2f}% (±{np.std(gm):.2f}%) | WM: {np.mean(wm):.2f}% (±{np.std(wm):.2f}%)')
    if not skip_distance and len(hcsf) > 0:
        print(f'ASSD     -> CSF: {np.mean(hcsf):.4f} (±{np.std(hcsf):.4f}) | GM: {np.mean(hgm):.4f} (±{np.std(hgm):.4f}) | WM: {np.mean(hwm):.4f} (±{np.std(hwm):.4f})')
    print('-'*80)
    print(f'🌟 折叠率 NJD (%) -> Mean: {np.mean(NJD_result):.4f}% (±{np.std(NJD_result):.4f}%)')
    print(f'Runtime          -> Mean: {np.mean(Runtime_result):.4f}s (±{np.std(Runtime_result):.4f}s)')
    print('='*85 + '\n')

    # 6. 安全追加写入现存 Excel
    b = [[
        model_path,
        np.mean(Dice_result), np.std(Dice_result),
        np.mean(csf), np.std(csf),
        np.mean(gm), np.std(gm),
        np.mean(wm), np.std(wm),
        np.mean(ASSD_all) if len(ASSD_all) > 0 else 0.0, np.std(ASSD_all) if len(ASSD_all) > 0 else 0.0,
        np.mean(hcsf) if len(hcsf) > 0 else 0.0, np.std(hcsf) if len(hcsf) > 0 else 0.0,
        np.mean(hgm) if len(hgm) > 0 else 0.0, np.std(hgm) if len(hgm) > 0 else 0.0,
        np.mean(hwm) if len(hwm) > 0 else 0.0, np.std(hwm) if len(hwm) > 0 else 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        np.mean(NJD_result), np.std(NJD_result),
        np.mean(Runtime_result), np.std(Runtime_result)
    ]]

    try:
        safe_write_excel_append(excel_final_name, b)
        print(f"Results successfully appended to: {excel_final_name}")
    except Exception as e:
        print(f"⚠️ 写入 Excel 出错: {e}，但终端统计已完整展示。")


if __name__ == "__main__":
    parser = ArgumentParser(description="NICE-Net Baseline Generalization Evaluation on OASIS-3")
    parser.add_argument("--gpu", type=int, default=1, help="GPU ID")
    parser.add_argument("--oasis3_root", type=str, default="/data_10T/dcy/data/OASIS3", help="OASIS-3 根目录")
    
    # 指向你的纯基线权重
    parser.add_argument("--model_path", type=str, 
                        default="model_result/OASIS1_NICENET-1e-5s_jixian/270_Regmodel.pth", 
                        help="纯基线模型权重路径")
    
    # 追加到泛化结果 Excel 表
    parser.add_argument("--excel_final_name", type=str, 
                        default="/data_10T/dcy/VoxelMorph/new_excel/OASIS3_VM_SAM_Generalization.xlsx", 
                        help="输出 Excel 路径")
    
    parser.add_argument("--skip_distance", action="store_true", help="跳过 ASSD 计算以快速评估")

    args = parser.parse_args()

    test_oasis3_baseline(
        gpu_id=args.gpu,
        oasis3_root=args.oasis3_root,
        model_path=args.model_path,
        excel_final_name=args.excel_final_name,
        skip_distance=args.skip_distance
    )