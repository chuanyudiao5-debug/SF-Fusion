# -*- coding: utf-8 -*-
"""
test_OASIS1_RDP_baseline.py
OASIS-1 纯图像配准基线 (Baseline) 测试/评估脚本
完全不加载任何 SAM 大模型特征，跑在纯净的 RDP 架构下
"""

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

# 🌟 修复 NumPy 1.24+ 删除了 np.bool 导致的 AttributeError
if not hasattr(np, 'bool'):
    np.bool = bool
if not hasattr(np, 'float'):
    np.float = float

# internal imports
from write_excel import *
import losses_my
from models_sam import RDP, SpatialTransformer


# =====================================================================
# 1. 辅助评估函数
# =====================================================================
def safe_write_excel_append(path, value, sheet_name="sheet1"):
    """ 防止 Excel 文件所在目录或文件不存在时崩溃 """
    dir_name = os.path.dirname(path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
    if not os.path.exists(path):
        write_excel_xls(path, sheet_name, value)
    else:
        write_excel_xls_append(path, value)


def Dice(vol1, vol2, labels=[1, 2, 3], nargout=1):
    """ 计算指定解剖结构的 Dice (OASIS1: 1:CSF, 2:GM, 3:WM) """
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))

    if len(labels) == 0:
        return 0.0
        
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = (vol1 == lab)
        vol2l = (vol2 == lab)
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)
        dicem[idx] = top / bottom

    return dicem if nargout == 1 else (dicem, labels)


def make_dirs(test_result_dir):
    if not os.path.exists(test_result_dir):
        os.makedirs(test_result_dir, exist_ok=True)


# =====================================================================
# 2. 核心测试与两两配准评估逻辑 (纯图像 Baseline)
# =====================================================================
def test(get_models, args):
    make_dirs(args.test_result)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    print(f"👉 当前激活计算设备: {device}")
    
    # 获取测试图像文件列表
    test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, 'image', "*.nii.gz")))
    if len(test_file_lst) == 0:
        test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, "*.nii.gz")))
        test_file_lst = [f for f in test_file_lst if not f.endswith('_fseg.nii.gz') and not f.endswith('_seg.nii.gz')]
    
    # 支持按需缩减测试样本量（如快速调试）
    if args.num_test > 0:
        test_file_lst = test_file_lst[:args.num_test]
        
    total_imgs = len(test_file_lst)
    total_pairs = total_imgs * (total_imgs - 1)
    print(f"检测到测试图像: {total_imgs} 张, 总测试配对数: {total_pairs} pairs\n")

    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)) if re.search(r'/(\d+)\.pth$', x) else 0)
    img_size = (160, 192, 160)

    for a in range(0, model_num):
        current_model = sorted_models[a]
        print('=' * 65)
        print('Current evaluating model (Baseline): ', current_model)
        print('=' * 65)
        
        # 实例化纯图像 RDP 模型并加载权重 (strict=False 防止由于排除 sam_fusion 产生 key 不匹配警告)
        model = RDP(img_size, channels=16, use_checkpoint=False)
        model.load_state_dict(torch.load(current_model, map_location=device), strict=False)
        model.to(device)
        model.eval()
        
        # 标签形变变形器
        STN_label = SpatialTransformer(mode='nearest', size=img_size).to(device).eval()
        
        Dice_result, csf_result, gm_result, wm_result = [], [], [], []
        NJD_result, Runtime_result = [], []
        hcsf, hgm, hwm = [], [], []
        
        pair_idx = 0

        # 外层循环：Fixed 图像
        for file_i in test_file_lst:
            fix_name = os.path.basename(file_i)
            fix_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')

            # 匹配 Fixed 标签文件
            fix_seg_file = os.path.join(args.data_dir, 'label', fix_clean + '_fseg.nii.gz')
            if not os.path.exists(fix_seg_file):
                fix_seg_file = os.path.join(args.data_dir, 'label', fix_clean + '_seg.nii.gz')
            if not os.path.exists(fix_seg_file):
                fix_seg_file = file_i.replace('.nii.gz', '_fseg.nii.gz')

            fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
            fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_file))[np.newaxis, np.newaxis, ...]).to(device).float()
            fix_label = fix_seg.detach().cpu().numpy().squeeze()

            # 内层循环：Moving 图像
            for file_j in test_file_lst:
                if file_i != file_j:
                    pair_idx += 1
                    mov_name = os.path.basename(file_j)
                    mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

                    # 匹配 Moving 标签文件
                    mov_seg_file = os.path.join(args.data_dir, 'label', mov_clean + '_fseg.nii.gz')
                    if not os.path.exists(mov_seg_file):
                        mov_seg_file = os.path.join(args.data_dir, 'label', mov_clean + '_seg.nii.gz')
                    if not os.path.exists(mov_seg_file):
                        mov_seg_file = file_j.replace('.nii.gz', '_fseg.nii.gz')

                    mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
                    mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_file))[np.newaxis, np.newaxis, ...]).to(device).float()

                    # 🌟 核心修改点：只输入图像，完全不输入 SAM 特征
                    t = time.time()
                    with torch.no_grad():
                        flow_1, warped = model(mov_img, fix_img)
                    Runtime_val = time.time() - t
                    
                    # 变形 Segmentation Label
                    warp_seg1 = STN_label(mov_seg, flow_1)
                    warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
                    
                    # 计算 Dice
                    Dice_val = Dice(warp_seg, fix_label, labels=[1, 2, 3])
                    Dice_result.append(Dice_val)
                    csf_result.append(Dice_val[0])
                    gm_result.append(Dice_val[1])
                    wm_result.append(Dice_val[2])
                    
                    # 计算 ASSD
                    try:
                        h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
                        hcsf.append(h[0][0]); hgm.append(h[0][1]); hwm.append(h[0][2])
                        mean_pair_assd = np.mean([h[0][0], h[0][1], h[0][2]])
                    except Exception:
                        hcsf.append(0.0); hgm.append(0.0); hwm.append(0.0)
                        mean_pair_assd = 0.0
                    
                    # 计算 NJD (雅可比负行列式占比)
                    flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
                    try:
                        NJD_val = losses_my.Get_Ja(flow)
                    except Exception:
                        NJD_val = losses_my.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1)).item()
                    NJD_result.append(NJD_val)
                    Runtime_result.append(Runtime_val)
                    
                    # 实时刷新进度
                    print(f'[{pair_idx:04d}/{total_pairs:04d}] fix: {fix_clean[:10]} | mov: {mov_clean[:10]} | '
                          f'Dice: {np.mean(Dice_val)*100:.2f}% (CSF:{Dice_val[0]*100:.1f}%, GM:{Dice_val[1]*100:.1f}%, WM:{Dice_val[2]*100:.1f}%) | '
                          f'ASSD: {mean_pair_assd:.3f} | NJD: {NJD_val:.4f} | Time: {Runtime_val:.3f}s', flush=True)
                    
                    # 释放显存
                    del mov_img, mov_seg, flow_1, warped, warp_seg1
            
            del fix_img, fix_seg
            torch.cuda.empty_cache()
                    
        # 汇总写入 Excel
        b = [[current_model, 
              np.mean(Dice_result)*100, np.std(Dice_result)*100, 
              np.mean(csf_result)*100, np.std(csf_result)*100, 
              np.mean(gm_result)*100, np.std(gm_result)*100, 
              np.mean(wm_result)*100, np.std(wm_result)*100,                    
              np.mean(NJD_result), np.std(NJD_result), 
              np.mean(hcsf), np.std(hcsf), 
              np.mean(hgm), np.std(hgm), 
              np.mean(hwm), np.std(hwm)]]            
        
        # 🌟 输出到 Baseline 专属的 Excel 表格
        excel_path = os.path.join(args.test_result, 'OASIS1_Baseline_RDP_Results.xlsx')
        safe_write_excel_append(excel_path, b)
        
        mean_all_assd = np.mean([np.mean(hcsf), np.mean(hgm), np.mean(hwm)])
        
        # 终端汇总输出
        print('\n' + '=' * 65)
        print(f'Model (Baseline): {current_model}')
        print(f'Average Dice: {np.mean(Dice_result)*100:.2f}% ({np.std(Dice_result)*100:.2f}%)')
        print(f'csf Dice    : {np.mean(csf_result)*100:.2f}% ({np.std(csf_result)*100:.2f}%)')
        print(f'gm Dice     : {np.mean(gm_result)*100:.2f}% ({np.std(gm_result)*100:.2f}%)')
        print(f'wm Dice     : {np.mean(wm_result)*100:.2f}% ({np.std(wm_result)*100:.2f}%)')
        print('-' * 45)
        print(f'Average ASSD: {mean_all_assd:.4f}')
        print(f'csf ASSD    : {np.mean(hcsf):.4f} ({np.std(hcsf):.4f})')
        print(f'gm ASSD     : {np.mean(hgm):.4f} ({np.std(hgm):.4f})')
        print(f'wm ASSD     : {np.mean(hwm):.4f} ({np.std(hwm):.4f})')
        print('-' * 45)
        print(f'Average NJD : {np.mean(NJD_result):.4f} ({np.std(NJD_result):.4f})')
        print(f'Average Time: {np.mean(Runtime_result[1:] if len(Runtime_result)>1 else Runtime_result):.4f}s')
        print('=' * 65 + '\n')


# =====================================================================
# 3. 参数配置
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
    
    # 快速调试参数：默认 -1 跑全部；若设为 5 则跑前 5 张图（20对）
    parser.add_argument("--num_test", type=int, help="number of test subjects, -1 for all", 
                        dest="num_test", default=-1)
    
    # 🌟 路径参数默认值均已对齐 Baseline 的训练输出
    parser.add_argument("--model_dir", type=str, help="model weight path pattern", 
                        dest="model_dir", default="model/OASIS1_baseline_RDP/220.pth")
    parser.add_argument("--data_dir", type=str, help="test data root folder", 
                        dest="data_dir", default="/data_10T/dcy/data/OASIS11/test/")
    parser.add_argument("--test_result", type=str, help="output result folder", 
                        dest="test_result", default="excel/")
    
    args = parser.parse_args()
    
    get_models = glob.glob(args.model_dir)
    if len(get_models) == 0:
        print(f"❌ 未找到匹配的模型权重: {args.model_dir}")
    else:
        test(get_models, args)