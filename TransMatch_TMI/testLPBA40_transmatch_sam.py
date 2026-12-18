# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
np.bool = bool 

# python imports
import os
import glob
import sys
import argparse
import re
import time 

# external imports
import torch
import SimpleITK as sitk

# internal imports
from write_excel import *
from utils import losses
from metrics import mutil_hd95 as hd95

from Models.TransMatch_sam import TransMatch
from Models.STN import SpatialTransformer

def safe_write_excel_append(path, value, sheet_name="sheet1"):
    dir_name = os.path.dirname(path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
    if not os.path.exists(path):
        write_excel_xls(path, sheet_name, value)
    else:
        write_excel_xls_append(path, value)

def make_dirs(test_result_dir):
    if not os.path.exists(test_result_dir):
        os.makedirs(test_result_dir, exist_ok=True)

# ==========================================
# 🌟 统一 NIfTI 保存函数 (支持标量与向量场)
# ==========================================
def save_image(img_data, ref_img, name, test_result_dir, is_vector=False):
    if is_vector:
        # [1, 3, D, H, W] -> [D, H, W, 3]
        arr = img_data.permute(0, 2, 3, 4, 1)[0].cpu().detach().numpy()
        sitk_img = sitk.GetImageFromArray(arr, isVector=True)
    else:
        # [1, 1, D, H, W] -> [D, H, W]
        arr = img_data[0, 0, ...].cpu().detach().numpy()
        sitk_img = sitk.GetImageFromArray(arr)

    sitk_img.SetOrigin(ref_img.GetOrigin())
    sitk_img.SetDirection(ref_img.GetDirection())
    sitk_img.SetSpacing(ref_img.GetSpacing())
    save_path = os.path.join(test_result_dir, name)
    sitk.WriteImage(sitk_img, save_path)
    print(f" [已成功保存] -> {save_path}")

def compute_label_dice(gt, pred):
    cls_lst = [1, 2, 3]
    dice_lst = []
    for cls in cls_lst:
        dice = losses.DSC(gt == cls, pred == cls)
        dice_lst.append(dice)
    return dice_lst

def Dice(vol1, vol2, labels=None, nargout=1):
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

def NJD(flow):
    D_y = (flow[:, 1:, :-1, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_x = (flow[:, :-1, 1:, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_z = (flow[:, :-1, :-1, 1:, :] - flow[:, :-1, :-1, :-1, :])
    D1 = (D_x[..., 0] + 1) * ((D_y[..., 1] + 1) * (D_z[..., 2] + 1) - D_z[..., 1] * D_y[..., 2])
    D2 = (D_x[..., 1]) * (D_y[..., 0] * (D_z[..., 2] + 1) - D_y[..., 2] * D_x[..., 0])
    D3 = (D_x[..., 2]) * (D_y[..., 0] * D_z[..., 1] - (D_y[..., 1] + 1) * D_z[..., 0])
    D = D1 - D2 + D3
    a = np.minimum(D, 0)
    b = len(a.nonzero()[0]) 
    return b / (1 * 160 * 192 * 160)

def test(get_models, args):
    make_dirs(args.test_result)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    fixed_path = os.path.join(args.test_dir, "S01.delineation.skullstripped.nii.gz")
    fixed_seg_path = os.path.join(args.test_dir, "S01.delineation.skullstripped_seg.nii.gz")
    
    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
    f_seg = sitk.ReadImage(fixed_seg_path)
    fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
    fixed_label = torch.from_numpy(fixed_label).to(device).float()
    fixed_label_np = fixed_label.cpu().numpy()

    fixed_feats = None
    if args.use_sam:
        print("Loading fixed atlas SAM features...")
        fixed_sub_name = "S01.delineation.skullstripped"
        fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
        fixed_feat_64_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
        fixed_feat_32_path = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

        fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu').float().to(device)
        fixed_feat_64 = torch.load(fixed_feat_64_path, map_location='cpu').float().to(device)
        fixed_feat_32 = torch.load(fixed_feat_32_path, map_location='cpu').float().to(device)

        if fixed_feat_128.shape[0] == 1 and fixed_feat_128.dim() > 4: fixed_feat_128 = fixed_feat_128.squeeze(0)
        if fixed_feat_64.shape[0] == 1 and fixed_feat_64.dim() > 4:   fixed_feat_64 = fixed_feat_64.squeeze(0)
        if fixed_feat_32.shape[0] == 1 and fixed_feat_32.dim() > 4:   fixed_feat_32 = fixed_feat_32.squeeze(0)

        fixed_feat_128 = fixed_feat_128.unsqueeze(0)
        fixed_feat_64 = fixed_feat_64.unsqueeze(0)
        fixed_feat_32 = fixed_feat_32.unsqueeze(0)
        fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

    test_file_lst = sorted(glob.glob(os.path.join(args.test_dir, 'image1', "*.nii.gz")))
    print("The number of test data: ", len(test_file_lst))
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)) if re.search(r'/(\d+)\.pth$', x) else 0)
    
    for a in range(0, model_num):
        current_model = sorted_models[a]
        print('\n' + '='*50)
        print('current model and i: ', current_model)
        print('='*50)
        
        model = TransMatch(args).to(device)
        model.load_state_dict(torch.load(current_model, map_location=device), strict=False)
        model.eval()
        
        STN_img = SpatialTransformer(mode='bilinear').to(device).eval()
        STN_label = SpatialTransformer(mode='nearest').to(device).eval()
        
        DSC_all, csf, gm, wm = [], [], [], []
        ASSD_all, assd_csf, assd_gm, assd_wm = [], [], [], []
        HD95_all, hd_csf, hd_gm, hd_wm = [], [], [], []
        jacob, Runtime_result = [], []
        
        for file in test_file_lst:
            name = os.path.split(file)[1]
            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()
            
            label_file = glob.glob(os.path.join(args.test_dir, 'label1', name[:3] + "*"))[0]
            input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()   
            
            moving_feats = None
            if args.use_sam:
                Start = file.rfind('/S')
                sub_name = file[Start + 1:-7] if Start != -1 else name[:-7]

                m_feat_128_path = os.path.join(args.feature_dir, sub_name + '_fused_128.pt')
                m_feat_64_path = os.path.join(args.feature_dir, sub_name + '_fused_64.pt')
                m_feat_32_path = os.path.join(args.feature_dir, sub_name + '_src_32.pt')

                m_feat_128 = torch.load(m_feat_128_path, map_location='cpu').float().to(device)
                m_feat_64 = torch.load(m_feat_64_path, map_location='cpu').float().to(device)
                m_feat_32 = torch.load(m_feat_32_path, map_location='cpu').float().to(device)

                if m_feat_128.shape[0] == 1 and m_feat_128.dim() > 4: m_feat_128 = m_feat_128.squeeze(0)
                if m_feat_64.shape[0] == 1 and m_feat_64.dim() > 4:   m_feat_64 = m_feat_64.squeeze(0)
                if m_feat_32.shape[0] == 1 and m_feat_32.dim() > 4:   m_feat_32 = m_feat_32.squeeze(0)

                m_feat_128 = m_feat_128.unsqueeze(0)
                m_feat_64 = m_feat_64.unsqueeze(0)
                m_feat_32 = m_feat_32.unsqueeze(0)
                moving_feats = (m_feat_128, m_feat_64, m_feat_32)
            
            t = time.time()
            with torch.no_grad():
                if args.use_sam:
                    flow1 = model(input_moving, input_fixed, moving_feats, fixed_feats)
                else:
                    flow1 = model(input_moving, input_fixed)
            Runtime_val = time.time() - t
            
            warped = STN_img(input_moving, flow1)
            warp_seg = STN_label(input_label, flow1)

            # ==========================================
            # 🌟 针对 S07 样本保存三个比对文件
            # ==========================================
            if '07' in name or '07' in file:
                print(f"\n>>> [命中目标] 正在保存 {name} 的可视化结果到 {args.test_result} ...")
                save_image(warped, f_img, "warped_image.nii.gz", args.test_result, is_vector=False)
                save_image(warp_seg, f_img, "warped_label.nii.gz", args.test_result, is_vector=False)
                save_image(flow1, f_img, "flow.nii.gz", args.test_result, is_vector=True)
                print(">>> 保存完毕！\n")

            warp_seg_np = warp_seg.detach().cpu().numpy().squeeze()
            fix_seg_np = fixed_label.detach().cpu().numpy().squeeze()
           
            Dice_val = Dice(warp_seg_np, fix_seg_np)
            Dice_val_pct = [d * 100 for d in Dice_val]
            dice_mean = np.mean(Dice_val_pct)
            
            assd_res = losses.mutil_ASSD(fixed_label_np[0, 0, ...], warp_seg_np)
            assd_mean = assd_res[0][3] if len(assd_res[0]) > 3 else assd_res[0][-1]
            
            hd_res = hd95(warp_seg_np, fixed_label_np[0, 0, ...])
            hd_mean = hd_res[0][3] if len(hd_res[0]) > 3 else hd_res[0][-1]
            
            flow = flow1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = NJD(flow)
            njd_pct = NJD_val * 100
            
            print("name = {}, Mean DSC = {:.2f}%, CSF = {:.2f}%, GM = {:.2f}%, WM = {:.2f}%, "
                  "Mean ASSD = {:.4f}, CSF = {:.4f}, GM = {:.4f}, WM = {:.4f}, "
                  "Mean HD95 = {:.3f}mm, CSF = {:.3f}, GM = {:.3f}, WM = {:.3f}, "
                  "NJD = {:.4f}%, Time = {:.4f}s".format(
                  name, dice_mean, Dice_val_pct[0], Dice_val_pct[1], Dice_val_pct[2],
                  assd_mean, assd_res[0][0], assd_res[0][1], assd_res[0][2],
                  hd_mean, hd_res[0][0], hd_res[0][1], hd_res[0][2],
                  njd_pct, Runtime_val))
            
            DSC_all.append(dice_mean)
            csf.append(Dice_val_pct[0])
            gm.append(Dice_val_pct[1])
            wm.append(Dice_val_pct[2])
            
            ASSD_all.append(assd_mean)
            assd_csf.append(assd_res[0][0])
            assd_gm.append(assd_res[0][1])
            assd_wm.append(assd_res[0][2])
            
            HD95_all.append(hd_mean)
            hd_csf.append(hd_res[0][0])
            hd_gm.append(hd_res[0][1])
            hd_wm.append(hd_res[0][2])
            
            jacob.append(njd_pct)
            Runtime_result.append(Runtime_val)
            
            safe_write_excel_append(args.excel_tmp_name, [[current_model, np.mean(DSC_all), np.std(DSC_all)]])
            
        final_row = [[
            current_model,
            np.mean(DSC_all), np.std(DSC_all),
            np.mean(csf), np.std(csf),
            np.mean(gm), np.std(gm), np.mean(wm), np.std(wm),
            np.mean(ASSD_all), np.std(ASSD_all),
            np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm),
            np.mean(HD95_all), np.std(HD95_all),
            np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm),
            np.mean(jacob), np.std(jacob),
            np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])
        ]]
        safe_write_excel_append(args.excel_final_name, final_row)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_sam", type=bool, help="whether to use SAM", dest="use_sam", default=True)
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='0')
    parser.add_argument("--test_dir", type=str, dest="test_dir", default="/home/chaosuan/dcy/data/LPBA/test/")
    parser.add_argument("--feature_dir", type=str, dest="feature_dir", default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/")
    parser.add_argument("--test_result", type=str, dest="test_result", default="img_result/TransMatch/LPBA40/")
    parser.add_argument("--excel_tmp_name", type=str, dest="excel_tmp_name", default="Transmatch_tmp.xlsx")
    parser.add_argument("--excel_final_name", type=str, dest="excel_final_name", default="/home/chaosuan/dcy/data/LPBA/excel/LPBA40_transmatch_ours_duibi.xlsx")
    parser.add_argument("--sim_loss", type=str, dest="sim_loss", default='ncc')

    args = parser.parse_args()
    model_dir = 'model/TransMatch_with_SAM/LPBA40_Atlas_jingjian/'
    get_models = glob.glob(model_dir + '530.pth')
    if len(get_models) == 0:
        get_models = glob.glob(model_dir + '*.pth')
    test(get_models, args)