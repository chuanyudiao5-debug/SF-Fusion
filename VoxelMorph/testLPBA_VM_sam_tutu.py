# -*- coding: utf-8 -*-
"""
LPBA40 专用测试评估脚本
- 全模块激活模式：FeatureAdapter3D、CSRM0、CSRM1、APLB 全部开启 (对应 wo_ 参数全部设为 False)
- 完整评测全部 9 个测试样本，避免空切片 nan 错误，正常输出与写入 Excel
- 自动导出各样本画图所需的 3 个 3D 文件 (warped_image.nii.gz, warped_label.nii.gz, flow.nii.gz)
"""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
np.bool = bool 

import os
import glob
import sys
import argparse
import re
import time 

import torch
import SimpleITK as sitk

from write_excel import *
from STN import SpatialTransformer
from models import VxmDense_2
import loss_my

try:
    from metrics import mutil_hd95 as hd95
    has_hd95 = True
except ModuleNotFoundError:
    has_hd95 = False
    print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。\n")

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

def test(get_models, args):
    make_dirs(args.test_result)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 1. 读取固定模板图像
    fixed_path = os.path.join(args.train_dir, "S01.delineation.skullstripped.nii.gz")
    if not os.path.exists(fixed_path):
        raise ValueError(f"错误：未能找到固定参考模板图: {fixed_path}")

    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    vol_size = input_fixed.shape[2:]

    # 2. 载入 Fixed 影像的大模型多尺度特征
    print("Loading fixed image large-model features...")
    fixed_sub_name = "S01.delineation.skullstripped"
    fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + "_fused_128.pt")
    fixed_feat_64_path  = os.path.join(args.feature_dir, fixed_sub_name + "_fused_64.pt")
    fixed_feat_32_path  = os.path.join(args.feature_dir, fixed_sub_name + "_src_32.pt")

    fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu').float().to(device)
    fixed_feat_64  = torch.load(fixed_feat_64_path, map_location='cpu').float().to(device)
    fixed_feat_32  = torch.load(fixed_feat_32_path, map_location='cpu').float().to(device)

    if fixed_feat_128.shape[0] == 1 and fixed_feat_128.dim() > 4:
        fixed_feat_128 = fixed_feat_128.squeeze(0)
    if fixed_feat_64.shape[0] == 1 and fixed_feat_64.dim() > 4:
        fixed_feat_64 = fixed_feat_64.squeeze(0)
    if fixed_feat_32.shape[0] == 1 and fixed_feat_32.dim() > 4:
        fixed_feat_32 = fixed_feat_32.squeeze(0)

    fixed_feat_128 = fixed_feat_128.unsqueeze(0)
    fixed_feat_64  = fixed_feat_64.unsqueeze(0)
    fixed_feat_32  = fixed_feat_32.unsqueeze(0)
    fixed_feats    = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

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

        # 🌟 实例化网络：参数全传 False 代表全部启用
        Registrationnet = VxmDense_2(
            vol_size,
            wo_FeatureAdapter3D=args.wo_FeatureAdapter3D,
            wo_CSRM0=args.wo_CSRM0,
            wo_CSRM1=args.wo_CSRM1,
            wo_APLB=args.wo_APLB,
        ).to(device)

        checkpoint = torch.load(current_model, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            Registrationnet.load_state_dict(checkpoint['state_dict'], strict=True)
        else:
            Registrationnet.load_state_dict(checkpoint, strict=True)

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
            moving_name_base = name.replace('.nii.gz', '').replace('.nii', '')

            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()

            label_file = glob.glob(os.path.join(args.train_dir, 'test/label1', name[:3] + "*"))[0]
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

            if m_feat_128.shape[0] == 1 and m_feat_128.dim() > 4:
                m_feat_128 = m_feat_128.squeeze(0)
            if m_feat_64.shape[0] == 1 and m_feat_64.dim() > 4:
                m_feat_64 = m_feat_64.squeeze(0)
            if m_feat_32.shape[0] == 1 and m_feat_32.dim() > 4:
                m_feat_32 = m_feat_32.squeeze(0)

            m_feat_128 = m_feat_128.unsqueeze(0)
            m_feat_64  = m_feat_64.unsqueeze(0)
            m_feat_32  = m_feat_32.unsqueeze(0)
            moving_feats = (m_feat_128, m_feat_64, m_feat_32)

            t_start = time.time()
            x_in = torch.cat((input_moving, input_fixed), dim=1)
            Warp, Flow = Registrationnet(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
            t_end = time.time() - t_start

            pred_label = STN_label(input_label, Flow)
            pred_label_np = pred_label[0, 0, ...].cpu().detach().numpy()

            # 保存每个样本的 3 个 3D 文件
            sub_save_dir = os.path.join(args.test_result, moving_name_base)
            os.makedirs(sub_save_dir, exist_ok=True)

            warp_sitk = sitk.GetImageFromArray(Warp[0, 0, ...].cpu().detach().numpy())
            warp_sitk.SetOrigin(f_img.GetOrigin())
            warp_sitk.SetDirection(f_img.GetDirection())
            warp_sitk.SetSpacing(f_img.GetSpacing())
            sitk.WriteImage(warp_sitk, os.path.join(sub_save_dir, "warped_image.nii.gz"))

            label_sitk = sitk.GetImageFromArray(pred_label_np.astype(np.int16))
            label_sitk.SetOrigin(f_img.GetOrigin())
            label_sitk.SetDirection(f_img.GetDirection())
            label_sitk.SetSpacing(f_img.GetSpacing())
            sitk.WriteImage(label_sitk, os.path.join(sub_save_dir, "warped_label.nii.gz"))

            flow_vector = Flow[0].cpu().detach().permute(1, 2, 3, 0).numpy()
            flow_sitk = sitk.GetImageFromArray(flow_vector, isVector=True)
            flow_sitk.SetOrigin(f_img.GetOrigin())
            flow_sitk.SetDirection(f_img.GetDirection())
            flow_sitk.SetSpacing(f_img.GetSpacing())
            sitk.WriteImage(flow_sitk, os.path.join(sub_save_dir, "flow.nii.gz"))

            # 指标评估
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
                "name = {}, CSF DSC = {:.2f}%, GM DSC = {:.2f}%, WM DSC = {:.2f}%, "
                "CSF ASSD = {:.4f}, GM ASSD = {:.4f}, WM ASSD = {:.4f}, "
                "NJD = {:.4f}%, Time = {:.4f}s".format(
                    name, dice_pct[0], dice_pct[1], dice_pct[2],
                    assd_res[0][0], assd_res[0][1], assd_res[0][2],
                    njd_pct, t_end
                )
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

        # 9 个样本全部计算完成后，汇总写入 Excel 并打印
        b = [[
            current_model,
            np.mean(DSC), np.std(DSC),
            np.mean(csf), np.std(csf),
            np.mean(gm), np.std(gm),
            np.mean(wm), np.std(wm),
            np.mean(ASSD_all), np.std(ASSD_all),
            np.mean(assd_csf), np.std(assd_csf),
            np.mean(assd_gm), np.std(assd_gm),
            np.mean(assd_wm), np.std(assd_wm),
            np.mean(HD95_all), np.std(HD95_all),
            np.mean(hd_csf), np.std(hd_csf),
            np.mean(hd_gm), np.std(hd_gm),
            np.mean(hd_wm), np.std(hd_wm),
            np.mean(jacob), np.std(jacob),
            np.mean(Runtime_result), np.std(Runtime_result),
        ]]

        os.makedirs('/data_10T/dcy/VoxelMorph/new_excel/', exist_ok=True)
        excel_path = os.path.join('/data_10T/dcy/VoxelMorph/new_excel/', args.excel_name)
        write_excel_xls_append(excel_path, b)

        print('\n' + '-' * 30 + ' Summary Statistics ' + '-' * 30)
        print('Overall DSC  : {:.4f}% ({:.4f}%)'.format(np.mean(DSC), np.std(DSC)))
        print('Overall ASSD : {:.6f} ({:.6f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
        if has_hd95:
            print('Overall HD95 : {:.3f} ({:.3f})'.format(np.mean(HD95_all), np.std(HD95_all)))
        print('-' * 70)
        print('DSC (%)  -> CSF: {:.2f} ({:.2f}) | GM: {:.2f} ({:.2f}) | WM: {:.2f} ({:.2f})'.format(
            np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)
        ))
        print('ASSD     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
            np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm)
        ))
        if has_hd95:
            print('HD95     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
                np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)
            ))
        print('NJD (%)  -> Mean: {:.4f}% ({:.4f}%)'.format(np.mean(jacob), np.std(jacob)))
        print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result), np.std(Runtime_result)))
        print('-' * 80 + '\n')


if __name__ == '__main__':
    # 🌟 路径已换为全开的 FullModel 权重目录
    CHECKPOINT_TO_TEST = "model/VoxelMorph_with_SAM/LPBA40_Atlas_FullModel/"

    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
    parser.add_argument("--train_dir", type=str, help="atlas folder", dest="train_dir", default="/data_10T/dcy/data/LPBA/")
    parser.add_argument("--feature_dir", type=str, dest="feature_dir", default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result3/")
    parser.add_argument("--test_result", type=str, dest="test_result", default="data/SAM_LPBA_VM_Atlas_FullModel")

    # 默认消融参数，代码内全置为 False
    parser.add_argument("--wo_FeatureAdapter3D", action="store_true", default=False)
    parser.add_argument("--wo_CSRM0", action="store_true", default=False)
    parser.add_argument("--wo_CSRM1", action="store_true", default=False)
    parser.add_argument("--wo_APLB", action="store_true", default=False)
    parser.add_argument("--excel_name", type=str, dest="excel_name", default="LPBA40_Eval_Results_FullModel.xlsx")

    args = parser.parse_args()

    clean_ckpt_path = os.path.normpath(CHECKPOINT_TO_TEST)

    get_models = []
    if os.path.isdir(clean_ckpt_path):
        get_models = glob.glob(os.path.join(clean_ckpt_path, "**", "690.pth"), recursive=True)
        if len(get_models) == 0:
            get_models = glob.glob(os.path.join(clean_ckpt_path, "*.pth"))
    elif os.path.isfile(clean_ckpt_path):
        get_models = [clean_ckpt_path]
        print(f"\n-> 检测到输入为具体文件。开启【单权重评测】模式。")
    else:
        get_models = glob.glob(CHECKPOINT_TO_TEST)

    if len(get_models) == 0:
        raise FileNotFoundError(f"错误：未能找到对应的权重: {CHECKPOINT_TO_TEST}")

    def extract_epoch_number(filepath):
        name = os.path.basename(filepath)
        match = re.search(r"(\d+)\.pth$", name)
        if match:
            return int(match.group(1))
        matches = re.findall(r"\d+", name)
        return int(matches[-1]) if matches else 0

    sorted_models = sorted(get_models, key=extract_epoch_number)
    print("评测权重队列：")
    for m in sorted_models:
        print(f"  - {m}")

    for current_model in sorted_models:
        # 🌟 强制将所有 without 标志设为 False -> 代表全部模块 100% 开启！
        args.wo_FeatureAdapter3D = False
        args.wo_CSRM0 = False
        args.wo_CSRM1 = False
        args.wo_APLB = False  

        parent_folder = os.path.basename(os.path.normpath(os.path.dirname(current_model)))
        if not parent_folder:
            parent_folder = "LPBA40_Atlas_Eval"

        args.excel_name = f"LPBA40_Eval_Results_{parent_folder}.xlsx"

        print(f"\n" + "=" * 80)
        print(f" 🚀 [评测中] 目标文件: {current_model}")
        print(
            f" 🔧 [模块状态] wo_FeatureAdapter3D={args.wo_FeatureAdapter3D},"
            f" wo_CSRM0={args.wo_CSRM0}, wo_CSRM1={args.wo_CSRM1},"
            f" wo_APLB={args.wo_APLB}"
        )
        print(f" 📊 [输出Excel] {args.excel_name}")
        print("=" * 80 + "\n")

        test([current_model], args)