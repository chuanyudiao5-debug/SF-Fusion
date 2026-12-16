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

# internal imports
from write_excel import *
import losses_my
from models_sam import RDP, SpatialTransformer


# =====================================================================
# 1. 辅助函数与 SAM 特征加载器
# =====================================================================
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


def process_sam_feat(feat_pt, target_size):
    """ 对单个 SAM 特征进行转置与 3D 插值缩放，并防止 Half 类型插值报错 """
    feat_pt = feat_pt.float()  # 转 Float32 防止 CPU/GPU 插值 Half 报错
    feat_pt = feat_pt.permute(1, 2, 0, 3, 4)  # [S, C, D, H, W]
    feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
    feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)  # [D_target, S, C, H_target, W_target]
    return feat_pytorch.unsqueeze(0)  # 增加 Batch 维 -> [1, D, S, C, H, W]


def load_sam_feats_for_subject(feature_dir, file_name, device):
    """ 载入单个样本的 3 个 SAM 特征文件并做尺寸适配 """
    base_prefix = file_name.replace('.nii.gz', '').replace('.nii', '')
    path_128 = os.path.join(feature_dir, f"{base_prefix}_fused_128.pt")
    path_64  = os.path.join(feature_dir, f"{base_prefix}_fused_64.pt")
    path_32  = os.path.join(feature_dir, f"{base_prefix}_src_32.pt")

    if not (os.path.exists(path_128) and os.path.exists(path_64) and os.path.exists(path_32)):
        raise FileNotFoundError(f"找不到特征文件:\n{path_128}\n{path_64}\n{path_32}")

    feat_128 = torch.load(path_128, map_location='cpu')
    feat_64  = torch.load(path_64,  map_location='cpu')
    feat_32  = torch.load(path_32,  map_location='cpu')

    f_128 = process_sam_feat(feat_128, [80, 96, 80]).to(device)
    f_64  = process_sam_feat(feat_64,  [40, 48, 40]).to(device)
    f_32  = process_sam_feat(feat_32,  [20, 24, 20]).to(device)

    return (f_128, f_64, f_32)


def make_dirs(test_result_dir):
    if not os.path.exists(test_result_dir):
        os.makedirs(test_result_dir)


# =====================================================================
# 2. 核心测试逻辑
# =====================================================================
def test(get_models, args):
    make_dirs(args.test_result)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    # 1. 获取测试文件列表
    test_file_lst = glob.glob(os.path.join(args.data_dir, 'image10', "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    print("The number of test data: ", len(test_file_lst))

    # 2. 预先加载所有测试样本的 SAM 特征（字典缓存，极大提升测试速度）
    print("Pre-loading and downsampling SAM features...")
    sam_cache = {}
    for img_path in test_file_lst:
        file_name = os.path.basename(img_path)
        sam_cache[file_name] = load_sam_feats_for_subject(args.feature_dir, file_name, device)
    print("SAM features loaded successfully.")

    # 3. 按模型权重编号排序
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
    img_size = (160, 192, 160)

    for a in range(0, model_num):
        current_model = sorted_models[a]
        print('Current evaluating model: ', current_model)
        
        # 初始化模型 (测试模式下设置 use_checkpoint=False)
        model = RDP(inshape=img_size, channels=16, use_checkpoint=False)
        model.load_state_dict(torch.load(current_model, map_location=device))
        model.to(device)
        model.eval()
        
        # 标签变形变换器
        STN_label = SpatialTransformer(mode='nearest', size=img_size)  
        STN_label.to(device)
        STN_label.eval()
        
        Dice_result, csf_result, gm_result, wm_result = [], [], [], []
        NJD_result, Runtime_result = [], []
        hcsf, hgm, hwm = [], [], []
        
        # 双重循环交叉测试 (Pairwise Registration)
        for file_i in test_file_lst:
            fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
            fix_name = os.path.split(file_i)[1]
            fix_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', fix_name[:3] + "*"))[0]
            fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
            
            fix_sam_feats = sam_cache[fix_name]

            for file_j in test_file_lst:
                if file_i != file_j:
                    mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
                    mov_name = os.path.split(file_j)[1]
                    mov_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', mov_name[:3] + "*"))[0]
                    mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
                    
                    mov_sam_feats = sam_cache[mov_name]

                    # 测速与前向推断
                    t = time.time()
                    with torch.no_grad():
                        flow_1, warped = model(mov_img, fix_img, mov_sam_feats, fix_sam_feats)
                    Runtime_val = time.time() - t
                    
                    # 变形 Segmentation Label
                    warp_seg1 = STN_label(mov_seg, flow_1)
                    warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
                    
                    fix_label = fix_seg.detach().cpu().numpy().squeeze()
                    
                    # 评估指标计算
                    Dice_val = Dice(warp_seg, fix_label)
                    Dice_result.append(Dice_val)
                    csf_result.append(Dice_val[0])
                    gm_result.append(Dice_val[1])
                    wm_result.append(Dice_val[2])
                    
                    # ASSD 计算
                    h = losses_my.mutil_ASSD(warp_seg1[0, 0, ...].cpu().detach().numpy(), fix_label)
                    hcsf.append(h[0][0])
                    hgm.append(h[0][1])
                    hwm.append(h[0][2])
                    
                    # NJD (Jacobian 折叠率)
                    flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
                    NJD_val = losses_my.Get_Ja(flow)
                    NJD_result.append(NJD_val)
                    
                    Runtime_result.append(Runtime_val)
                    
                    mean_pair_assd = np.mean([h[0][0], h[0][1], h[0][2]])
                    print(f'fix: {fix_name} | mov: {mov_name}')
                    print(f'Dice: {np.mean(Dice_val):.3f} ({np.std(Dice_val):.3f}) | ASSD: {mean_pair_assd:.3f} | NJD: {NJD_val:.3f} | Runtime: {Runtime_val:.3f}')
                    
        # 结果汇总并追加写入 Excel
        b = [[current_model, 
              np.mean(Dice_result), np.std(Dice_result), 
              np.mean(csf_result), np.std(csf_result), 
              np.mean(gm_result), np.std(gm_result), 
              np.mean(wm_result), np.std(wm_result),                    
              np.mean(NJD_result), np.std(NJD_result), 
              np.mean(hcsf), np.std(hcsf), 
              np.mean(hgm), np.std(hgm), 
              np.mean(hwm), np.std(hwm)]]            
        
        excel_path = os.path.join(args.test_result, 'Dice-Assd-Njd.xlsx')
        write_excel_xls_append(excel_path, b)
        
        # 🌟 计算平均 ASSD
        mean_all_assd = np.mean([np.mean(hcsf), np.mean(hgm), np.mean(hwm)])
        
        print('\n' + '='*50)
        print(f'Model: {current_model}')
        print(f'Average Dice: {np.mean(Dice_result):.6f} ({np.std(Dice_result):.6f})')
        print(f'csf Dice    : {np.mean(csf_result):.6f} ({np.std(csf_result):.6f})')
        print(f'gm Dice     : {np.mean(gm_result):.6f} ({np.std(gm_result):.6f})')
        print(f'wm Dice     : {np.mean(wm_result):.6f} ({np.std(wm_result):.6f})')
        print('-'*30)
        # 🌟 增加了 ASSD 的终端打印：
        print(f'Average ASSD: {mean_all_assd:.6f}')
        print(f'csf ASSD    : {np.mean(hcsf):.6f} ({np.std(hcsf):.6f})')
        print(f'gm ASSD     : {np.mean(hgm):.6f} ({np.std(hgm):.6f})')
        print(f'wm ASSD     : {np.mean(hwm):.6f} ({np.std(hwm):.6f})')
        print('-'*30)
        print(f'Average NJD : {np.mean(NJD_result):.6f} ({np.std(NJD_result):.6f})')
        print(f'Average Time: {np.mean(Runtime_result[1:]):.6f} ({np.std(Runtime_result[1:]):.6f})')
        print('='*50 + '\n')


# =====================================================================
# 3. 参数入口
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
    parser.add_argument("--model_dir", type=str, help="model weight path pattern", 
                        dest="model_dir", default="model/LPBA40_sam/750.pth")
    parser.add_argument("--data_dir", type=str, help="test data root folder", 
                        dest="data_dir", default="/data_10T/dcy/data/LPBA/test/")
    parser.add_argument("--feature_dir", type=str, help="SAM feature directory", 
                        dest="feature_dir", default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result3/")
    parser.add_argument("--test_result", type=str, help="output result folder", 
                        dest="test_result", default="excel/")
    
    args = parser.parse_args()
    
    # 查找要测试的模型权重文件
    get_models = glob.glob(args.model_dir)
    test(get_models, args)