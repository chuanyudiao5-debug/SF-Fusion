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
# 🌟 载入计算 HD95 距离的库
from metrics import mutil_hd95 as hd95

# 载入兼容的 TransMatch 与 STN
from Models.TransMatch_sam import TransMatch
from Models.STN import SpatialTransformer

# ==========================================
# 🌟 新增安全写入辅助函数（防范 FileNotFoundError）
# ==========================================
def safe_write_excel_append(path, value, sheet_name="sheet1"):
    """
    安全地向 Excel 追加数据。
    如果文件或目录不存在，会自动创建，避免 xlrd.open_workbook 报错。
    """
    # 确保保存的文件夹目录存在
    dir_name = os.path.dirname(path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
        
    # 判断文件是否存在
    if not os.path.exists(path):
        # 不存在则新建并写入
        write_excel_xls(path, sheet_name, value)
    else:
        # 存在则追加写入
        write_excel_xls_append(path, value)

# ==========================================
# 🌟 100% 沿用她原汁原味的指标评测函数
# ==========================================

def compute_label_dice(gt, pred):
    cls_lst = [1, 2, 3]   # 1 脑脊液  2脑灰质  3脑白质   
    dice_lst = []
    for cls in cls_lst:
        dice = losses.DSC(gt == cls, pred == cls)
        dice_lst.append(dice)
    return dice_lst

def Dice(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))  # remove background

    if len(labels) == 0:
        return 0.0
        
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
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

def make_dirs(test_result_dir):
    if not os.path.exists(test_result_dir):
        os.makedirs(test_result_dir)

def test(get_models, args):
    make_dirs(args.test_result)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    # 🌟 完全加载她原本的 LPBA40 模板及标签路径
    f_img = sitk.ReadImage("/home/chaosuan/dcy/data/LPBA/test/S01.delineation.skullstripped.nii.gz")
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
    f_seg = sitk.ReadImage("/home/chaosuan/dcy/data/LPBA/test/S01.delineation.skullstripped_seg.nii.gz")
    fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
    # 🌟 新增下面这一行，将其转换为 PyTorch Tensor 并迁移到指定的 GPU 设备上
    fixed_label = torch.from_numpy(fixed_label).to(device).float()

    fixed_label_np = fixed_label.cpu().numpy()  # 此时这里以及后续循环的 .cpu() 将正常运行

    # 🌟 在循环外处理 Fixed 影像的大模型特征（如果启用 SAM）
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

    test_file_lst = glob.glob("/home/chaosuan/dcy/data/LPBA/test/image1/*.nii.gz")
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
        
        STN_img = SpatialTransformer(mode='bilinear').to(device)
        STN_img.eval()
        
        STN_label = SpatialTransformer(mode='nearest').to(device)
        STN_label.eval()
        
        # 🌟 各指标汇总统计池
        DSC_all = []
        csf = []
        gm = []
        wm = []
        
        ASSD_all = []
        assd_csf = []
        assd_gm = []
        assd_wm = []
        
        HD95_all = []
        hd_csf = []
        hd_gm = []
        hd_wm = []
        
        jacob = []
        Runtime_result = []
        
        for file in test_file_lst:
            name = os.path.split(file)[1]
            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()
            
            # 完全采用她原本的 LPBA40 Label 命名截取机制
            label_file = glob.glob(os.path.join('/home/chaosuan/dcy/data/LPBA/test/label1', name[:3] + "*"))[0]
            input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()   
            
            # 载入该样本的 SAM 大模型特征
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
            warp_seg_np = warp_seg.detach().cpu().numpy().squeeze()
            fix_seg_np = fixed_label.detach().cpu().numpy().squeeze()
           
            # 1. 计算 DSC (%)
            Dice_val = Dice(warp_seg_np, fix_seg_np)
            Dice_val_pct = [d * 100 for d in Dice_val]
            dice_mean = np.mean(Dice_val_pct)
            
            # 2. 计算 ASSD
            assd_res = losses.mutil_ASSD(fixed_label_np[0, 0, ...], warp_seg_np)
            assd_mean = assd_res[0][3] if len(assd_res[0]) > 3 else assd_res[0][-1]
            
            # 3. 计算 HD95
            hd_res = hd95(warp_seg_np, fixed_label_np[0, 0, ...])
            hd_mean = hd_res[0][3] if len(hd_res[0]) > 3 else hd_res[0][-1]
            
            # 4. 计算 NJD (%)
            flow = flow1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = NJD(flow)
            njd_pct = NJD_val * 100
            
            # 打印当前样本全部指标详情
            print("name = {}, Mean DSC = {:.2f}%, CSF = {:.2f}%, GM = {:.2f}%, WM = {:.2f}%, "
                  "Mean ASSD = {:.4f}, CSF = {:.4f}, GM = {:.4f}, WM = {:.4f}, "
                  "Mean HD95 = {:.3f}mm, CSF = {:.3f}, GM = {:.3f}, WM = {:.3f}, "
                  "NJD = {:.4f}%, Time = {:.4f}s".format(
                  name, dice_mean, Dice_val_pct[0], Dice_val_pct[1], Dice_val_pct[2],
                  assd_mean, assd_res[0][0], assd_res[0][1], assd_res[0][2],
                  hd_mean, hd_res[0][0], hd_res[0][1], hd_res[0][2],
                  njd_pct, Runtime_val))
            
            # 指标入库收集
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
            
            # 🌟 替换为安全写入函数
            safe_write_excel_append(args.excel_tmp_name, [[current_model, np.mean(DSC_all), np.std(DSC_all)]])
            
        # 整体平均指标写入 Summary Excel
        final_row = [[
            current_model,
            np.mean(DSC_all), np.std(DSC_all),
            np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm),
            np.mean(ASSD_all), np.std(ASSD_all),
            np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm),
            np.mean(HD95_all), np.std(HD95_all),
            np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm),
            np.mean(jacob), np.std(jacob),
            np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])
        ]]
        # 🌟 替换为安全写入函数
        safe_write_excel_append(args.excel_final_name, final_row)
        
        # 🌟 统一按您的输出格式进行日志汇总打印（完全对齐 SingleStage 指标）
        print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
        print('Overall DSC  : {:.2f}% ({:.2f}%)'.format(np.mean(DSC_all), np.std(DSC_all)))
        print('Overall ASSD : {:.4f} ({:.4f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
        print('Overall HD95 : {:.3f}mm ({:.3f}mm)'.format(np.mean(HD95_all), np.std(HD95_all)))
        print('-'*70)
        print('DSC (%)  -> CSF: {:.2f} ({:.2f}) | GM: {:.2f} ({:.2f}) | WM: {:.2f} ({:.2f})'.format(
            np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)))
        print('ASSD     -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
            np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm)))
        print('HD95     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
            np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)))
        print('NJD (%)  -> Mean: {:.4f}% ({:.4f}%)'.format(np.mean(jacob), np.std(jacob)))
        print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        print('-'*80 + '\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 开关：True 跑新网络，False 跑无损 Baseline
    parser.add_argument("--use_sam", type=bool, help="whether to use SAM", dest="use_sam", default=False)
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='0')
    parser.add_argument("--test_result", type=str, help="test_result", dest="test_result", default="img/LPBA40/")
    parser.add_argument("--feature_dir", type=str, help="feature path", dest="feature_dir", default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/")
    parser.add_argument("--excel_tmp_name", type=str, dest="excel_tmp_name", default="Transmatch_tmp.xlsx")
    parser.add_argument("--excel_final_name", type=str, dest="excel_final_name", default="/home/chaosuan/dcy/data/LPBA/excel/LPBA40_transmatch_ours_duibi.xlsx")
    parser.add_argument("--sim_loss", type=str, dest="sim_loss", default='ncc')

    args = parser.parse_args()
    model_dir = '/dcydata/TransMatch_TMI-main/model/LPBA40_fixed_atlas_jiixan/'
    # model_dir = '/dcydata/TransMatch_TMI-main/model/TransMatch_with_SAM/LPBA40_Atlas_jixianduibi/'
    get_models = glob.glob(model_dir + '*.pth')
    if len(get_models) == 0:
        get_models = glob.glob(model_dir + '*.pth')
    test(get_models, args)