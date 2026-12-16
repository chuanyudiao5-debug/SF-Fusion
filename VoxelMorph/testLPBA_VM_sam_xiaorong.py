# -*- coding: utf-8 -*-
"""
LPBA40 专用自适应测试评估脚本 (全面对齐训练脚本)
包含 S07 可视化 3 文件规范导出 (支持 ITK-SNAP Multi-Component 矢量网格)
"""
import argparse
import glob
import os
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np

np.bool = bool

# external imports
import SimpleITK as sitk
import torch
import loss_my
from models import VxmDense_2
from STN import SpatialTransformer

# internal imports
from write_excel import *

# 对 HD95 (metrics) 进行安全导入容错
try:
    from metrics import mutil_hd95 as hd95
    has_hd95 = True
except ModuleNotFoundError:
    has_hd95 = False
    print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。")


def Dice_local(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))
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


def make_dirs(test_result_dir):
    if not os.path.exists(test_result_dir):
        os.makedirs(test_result_dir, exist_ok=True)


def save_visualization_files(Warp, pred_label, Flow, f_img, save_dir, prefix="LPBA40_S07"):
    """
    保存符合 ITK-SNAP 规范的 3 个切片文件:
    1. warped.nii.gz
    2. warped_label.nii.gz
    3. flow.nii.gz (isVector=True 激活 Multi-Component 网格显示)
    """
    os.makedirs(save_dir, exist_ok=True)

    # 1. 保存配准灰度图
    warp_arr = Warp.detach().cpu().squeeze().numpy().astype(np.float32)
    warp_sitk = sitk.GetImageFromArray(warp_arr)
    warp_sitk.CopyInformation(f_img)
    sitk.WriteImage(warp_sitk, os.path.join(save_dir, f"{prefix}_warped.nii.gz"))

    # 2. 保存配准标签图
    label_arr = pred_label.detach().cpu().squeeze().numpy().astype(np.int16)
    label_sitk = sitk.GetImageFromArray(label_arr)
    label_sitk.CopyInformation(f_img)
    sitk.WriteImage(label_sitk, os.path.join(save_dir, f"{prefix}_warped_label.nii.gz"))

    # 3. 保存矢量位移场 (严格转换 SimpleITK VectorImage)
    flow_arr = Flow.detach().cpu().squeeze(0).permute(1, 2, 3, 0).numpy().astype(np.float32)
    flow_sitk = sitk.GetImageFromArray(flow_arr, isVector=True)
    flow_sitk.CopyInformation(f_img)
    sitk.WriteImage(flow_sitk, os.path.join(save_dir, f"{prefix}_flow.nii.gz"))
    print(f"\n🎉 成功导出 S07 可视化 3 文件至: {save_dir}\n")


def test(get_models, args):
    make_dirs(args.test_result)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 1. 物理定位固定参考模板图
    fixed_path = os.path.join(args.train_dir, "S01.delineation.skullstripped.nii.gz")
    if not os.path.exists(fixed_path):
        raise ValueError(f"错误：未能找到固定参考模板图: {fixed_path}")

    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    vol_size = input_fixed.shape[2:]

    # 2. 载入 Fixed 影像的大模型特征
    print("Loading fixed image large-model features...")
    fixed_sub_name = "S01.delineation.skullstripped"
    fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + "_fused_128.pt")
    fixed_feat_64_path  = os.path.join(args.feature_dir, fixed_sub_name + "_fused_64.pt")
    fixed_feat_32_path  = os.path.join(args.feature_dir, fixed_sub_name + "_src_32.pt")

    fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu').float().to(device)
    fixed_feat_64  = torch.load(fixed_feat_64_path, map_location='cpu').float().to(device)
    fixed_feat_32  = torch.load(fixed_feat_32_path, map_location='cpu').float().to(device)

    if fixed_feat_128.shape[0] == 1 and fixed_feat_128.dim() > 4: fixed_feat_128 = fixed_feat_128.squeeze(0)
    if fixed_feat_64.shape[0] == 1 and fixed_feat_64.dim() > 4:   fixed_feat_64 = fixed_feat_64.squeeze(0)
    if fixed_feat_32.shape[0] == 1 and fixed_feat_32.dim() > 4:   fixed_feat_32 = fixed_feat_32.squeeze(0)

    fixed_feat_128 = fixed_feat_128.unsqueeze(0)
    fixed_feat_64  = fixed_feat_64.unsqueeze(0)
    fixed_feat_32  = fixed_feat_32.unsqueeze(0)
    fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

    # 3. 读入测试数据集列表
    test_file_lst = glob.glob(os.path.join(args.train_dir, 'test/image1', "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    print("The number of test data: ", len(test_file_lst))

    fixed_label_path = os.path.join(args.train_dir, "S01.delineation.skullstripped_seg.nii.gz")
    if not os.path.exists(fixed_label_path):
        raise ValueError(f"错误：未能找到固定标签图: {fixed_label_path}")
    fixed_label = sitk.GetArrayFromImage(sitk.ReadImage(fixed_label_path))
    fixed_label_np = fixed_label[np.newaxis, np.newaxis, ...]

    with torch.no_grad():
        current_model = get_models[0]

        Registrationnet = VxmDense_2(
            vol_size,
            wo_FeatureAdapter3D=args.wo_FeatureAdapter3D,
            wo_CSRM0=args.wo_CSRM0,
            wo_CSRM1=args.wo_CSRM1,
            wo_APLB=args.wo_APLB,
        ).to(device)

        checkpoint = torch.load(current_model, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            Registrationnet.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            Registrationnet.load_state_dict(checkpoint, strict=False)

        STN_img = SpatialTransformer(mode='bilinear').to(device)
        STN_label = SpatialTransformer(mode='nearest').to(device)

        Registrationnet.eval()
        STN_img.eval()
        STN_label.eval()

        DSC, csf, gm, wm = [], [], [], []
        ASSD_all, assd_csf, assd_gm, assd_wm = [], [], [], []
        HD95_all, hd_csf, hd_gm, hd_wm = [], [], [], []
        jacob, Runtime_result = [], []

        for file in test_file_lst:
            name = os.path.split(file)[1]

            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()

            # 使用你原汁原味的标签查找方式，绝不报错
            label_matches = glob.glob(os.path.join(args.train_dir, 'test/label1', name[:3] + "*"))
            if len(label_matches) == 0:
                print(f"⚠️ 跳过未找到标签的样本: {name}")
                continue
            label_file = label_matches[0]

            input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()

            Start = file.rfind('/S')
            if Start != -1:
                sub_name = file[Start + 1 : -7]
            else:
                sub_name = name[:-7]

            m_feat_128_path = os.path.join(args.feature_dir, sub_name + '_fused_128.pt')
            m_feat_64_path  = os.path.join(args.feature_dir, sub_name + '_fused_64.pt')
            m_feat_32_path  = os.path.join(args.feature_dir, sub_name + '_src_32.pt')

            m_feat_128 = torch.load(m_feat_128_path, map_location='cpu').float().to(device)
            m_feat_64  = torch.load(m_feat_64_path, map_location='cpu').float().to(device)
            m_feat_32  = torch.load(m_feat_32_path, map_location='cpu').float().to(device)

            if m_feat_128.shape[0] == 1 and m_feat_128.dim() > 4: m_feat_128 = m_feat_128.squeeze(0)
            if m_feat_64.shape[0] == 1 and m_feat_64.dim() > 4:   m_feat_64 = m_feat_64.squeeze(0)
            if m_feat_32.shape[0] == 1 and m_feat_32.dim() > 4:   m_feat_32 = m_feat_32.squeeze(0)

            m_feat_128 = m_feat_128.unsqueeze(0)
            m_feat_64  = m_feat_64.unsqueeze(0)
            m_feat_32  = m_feat_32.unsqueeze(0)
            moving_feats = (m_feat_128, m_feat_64, m_feat_32)

            t_start = time.time()
            x_in = torch.cat((input_moving, input_fixed), dim=1)
            Warp, Flow = Registrationnet(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
            t_end = time.time() - t_start

            pred_label = STN_label(input_label, Flow)

            # 🌟 精确捕捉 S07 样本，导出可视化 3 文件
            if "S07" in name:
                vis_dir = os.path.join(args.test_result, "LPBA40_S07_vis")
                save_visualization_files(Warp, pred_label, Flow, f_img, vis_dir, prefix="LPBA40_S07")

            pred_label_np = pred_label[0, 0, ...].cpu().detach().numpy()

            dice_raw = Dice_local(fixed_label_np[0, 0, ...], pred_label_np, labels=[1, 2, 3])
            dice_pct = [d * 100 for d in dice_raw]

            if has_hd95:
                hd_res = hd95(pred_label_np, fixed_label_np[0, 0, ...])
                hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = (
                    hd_res[0][0], hd_res[0][1], hd_res[0][2], hd_res[0][3]
                )
            else:
                hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = 0.0, 0.0, 0.0, 0.0

            assd_res = loss_my.mutil_ASSD(pred_label_np, fixed_label_np[0, 0, ...])
            flow_np = Flow.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            njd_pct = loss_my.Get_Ja(flow_np) * 100

            print(
                f"name = {name}, CSF DSC = {dice_pct[0]:.2f}%, GM DSC = {dice_pct[1]:.2f}%, WM DSC = {dice_pct[2]:.2f}%, "
                f"CSF ASSD = {assd_res[0][0]:.4f}, GM ASSD = {assd_res[0][1]:.4f}, WM ASSD = {assd_res[0][2]:.4f}, "
                f"NJD = {njd_pct:.4f}%, Time = {t_end:.4f}s"
            )

            DSC.append(dice_pct)
            csf.append(dice_pct[0])
            gm.append(dice_pct[1])
            wm.append(dice_pct[2])
            assd_csf.append(assd_res[0][0])
            assd_gm.append(assd_res[0][1])
            assd_wm.append(assd_res[0][2])
            ASSD_all.append(assd_res[0][3])
            hd_csf.append(hd_csf_val)
            hd_gm.append(hd_gm_val)
            hd_wm.append(hd_wm_val)
            HD95_all.append(hd_mean_val)
            jacob.append(njd_pct)
            Runtime_result.append(t_end)

        print('\n' + '-' * 30 + ' Summary Statistics ' + '-' * 30)
        print(f"Overall DSC  : {np.mean(DSC):.4f}% ({np.std(DSC):.4f}%)")
        print(f"Overall ASSD : {np.mean(ASSD_all):.6f} ({np.std(ASSD_all):.6f})")
        print(f"NJD (%)      : {np.mean(jacob):.4f}% ({np.std(jacob):.4f}%)")
        print('-' * 80 + '\n')


if __name__ == '__main__':
    CHECKPOINT_TO_TEST = "/home/data_10T/dcy/VoxelMorph/model/VoxelMorph_with_SAM/LPBA40_Atlas_wo_APLB/"

    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, dest="gpu", default='0')
    parser.add_argument("--train_dir", type=str, dest="train_dir", default="/data_10T/dcy/data/LPBA/")
    parser.add_argument("--feature_dir", type=str, dest="feature_dir", default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result3/")
    parser.add_argument("--test_result", type=str, dest="test_result", default="data/SAM_LPBA_VM_Atlas1")

    parser.add_argument("--wo_FeatureAdapter3D", action="store_true")
    parser.add_argument("--wo_CSRM0", action="store_true")
    parser.add_argument("--wo_CSRM1", action="store_true")
    parser.add_argument("--wo_APLB", action="store_true")
    parser.add_argument("--excel_name", type=str, dest="excel_name", default="LPBA40_Eval_Results.xlsx")

    args = parser.parse_args()

    clean_ckpt_path = os.path.normpath(CHECKPOINT_TO_TEST)
    get_models = []
    if os.path.isdir(clean_ckpt_path):
        get_models = glob.glob(os.path.join(clean_ckpt_path, "**", "770.pth"), recursive=True)
    elif os.path.isfile(clean_ckpt_path):
        get_models = [clean_ckpt_path]
    else:
        get_models = glob.glob(CHECKPOINT_TO_TEST)

    if len(get_models) == 0:
        raise FileNotFoundError(f"未能找到权重: {CHECKPOINT_TO_TEST}")

    for current_model in get_models:
        args.wo_FeatureAdapter3D = True
        args.wo_CSRM0 = False
        args.wo_CSRM1 = False
        args.wo_APLB = True

        test([current_model], args)