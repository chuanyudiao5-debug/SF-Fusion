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
from STN import SpatialTransformer
from models import VxmDense_2
import loss_my

# 对 HD95 (metrics) 进行安全导入容错
try:
    from metrics import mutil_hd95 as hd95
    has_hd95 = True
except ModuleNotFoundError:
    has_hd95 = False
    print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。\n")

# 本地 Dice 计算函数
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

def make_dirs():
    if not os.path.exists(args.test_result):
        os.makedirs(args.test_result, exist_ok=True)

def find_file_in_candidates(candidate_paths):
    """自动依次查找候选路径是否存在"""
    for p in candidate_paths:
        if os.path.exists(p):
            return p
    return None

def test(get_models, args):  
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 清理并提取干净的 Atlas 主体名
    base_atlas = args.atlas_name.replace('.nii.gz', '').replace('.nii', '')
    atlas_filename = base_atlas + ('.nii.gz' if args.atlas_name.endswith('.nii.gz') else '.nii')

    # 1. 🌟 多级路径自动探测 Atlas 模板图
    atlas_candidates = [
        os.path.join(args.train_dir, "test", atlas_filename),
        os.path.join(args.test_image_dir, atlas_filename),
        os.path.join(args.train_dir, "train", atlas_filename),
        os.path.join(args.train_dir, atlas_filename)
    ]
    fixed_path = find_file_in_candidates(atlas_candidates)
    if fixed_path is None:
        raise ValueError(f"错误：未能找到固定模板图: {args.atlas_name}")
        
    print("Loading fixed atlas image from:", fixed_path)
    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    vol_size = input_fixed.shape[2:]

    # 2. 载入 Fixed 影像的大模型特征
    print("Loading fixed image large-model features...")
    fixed_feat_128_path = os.path.join(args.feature_dir, base_atlas + '_fused_128.pt')
    fixed_feat_64_path  = os.path.join(args.feature_dir, base_atlas + '_fused_64.pt')
    fixed_feat_32_path  = os.path.join(args.feature_dir, base_atlas + '_src_32.pt')

    fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu').float().to(device)
    fixed_feat_64  = torch.load(fixed_feat_64_path, map_location='cpu').float().to(device)
    fixed_feat_32  = torch.load(fixed_feat_32_path, map_location='cpu').float().to(device)

    if fixed_feat_128.shape[0] == 1 and fixed_feat_128.dim() > 5: fixed_feat_128 = fixed_feat_128.squeeze(0)
    if fixed_feat_64.shape[0] == 1 and fixed_feat_64.dim() > 5:   fixed_feat_64 = fixed_feat_64.squeeze(0)
    if fixed_feat_32.shape[0] == 1 and fixed_feat_32.dim() > 5:   fixed_feat_32 = fixed_feat_32.squeeze(0)

    fixed_feat_128 = fixed_feat_128.unsqueeze(0)
    fixed_feat_64  = fixed_feat_64.unsqueeze(0)
    fixed_feat_32  = fixed_feat_32.unsqueeze(0)
    fixed_feats    = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

    # 3. 读入测试数据集列表（兼容 .nii.gz 和 .nii）
    test_file_lst = glob.glob(os.path.join(args.test_image_dir, "*.nii.gz"))
    if len(test_file_lst) == 0:
        test_file_lst = glob.glob(os.path.join(args.test_image_dir, "*.nii"))
        
    print("The number of test data: ", len(test_file_lst))
    if len(test_file_lst) == 0:
        print(f"⚠️ 警告：未在 {args.test_image_dir} 路径下读取到任何测试图片，请检查路径！")
        return

    # 按轮数排序模型文件
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'(\d+)\.pth$', x).group(1)))
    model_num = len(sorted_models)
    
    with torch.no_grad():
        for a in range(0, model_num):
            current_model = sorted_models[a]
            print('\n' + '='*50)
            print('current model: ', current_model)
            print('='*50)
            
            # 🌟【与训练完全对齐的完整模型结构】
            Registrationnet = VxmDense_2(
                vol_size,
                wo_FeatureAdapter3D=False,
                wo_CSRM0=False,
                wo_CSRM1=False,
                wo_APLB=False
            ).to(device)
            
            # 兼容训练脚本保存的打包格式 (state_dict 提取)
            ckpt = torch.load(current_model, map_location=device)
            if isinstance(ckpt, dict) and 'state_dict' in ckpt:
                Registrationnet.load_state_dict(ckpt['state_dict'])
            else:
                Registrationnet.load_state_dict(ckpt)
            
            STN_img = SpatialTransformer(mode='bilinear').to(device)
            STN_label = SpatialTransformer(mode='nearest').to(device)
            
            Registrationnet.eval()
            STN_img.eval()
            STN_label.eval()

            # 指标统计池
            DSC, csf, gm, wm = [], [], [], []
            ASSD_all, assd_csf, assd_gm, assd_wm = [], [], [], []
            HD95_all, hd_csf, hd_gm, hd_wm = [], [], [], []
            jacob, Runtime_result = [], []  
            
            # 🌟 自动匹配固定标签图
            fixed_label_candidates = [
                os.path.join(args.train_dir, "test", base_atlas + "_fseg.nii.gz"),
                os.path.join(args.test_label_dir, base_atlas + "_fseg.nii.gz"),
                os.path.join(args.train_dir, "train", base_atlas + "_fseg.nii.gz"),
                os.path.join(args.train_dir, base_atlas + "_fseg.nii.gz"),
                os.path.join(args.train_dir, "test", base_atlas + "_fseg.nii"),
                os.path.join(args.test_label_dir, base_atlas + "_fseg.nii"),
                os.path.join(args.train_dir, "train", base_atlas + "_fseg.nii"),
                os.path.join(args.train_dir, base_atlas + "_fseg.nii")
            ]
            fixed_label_path = find_file_in_candidates(fixed_label_candidates)
                
            if fixed_label_path is None:
                raise ValueError(f"错误：未能找到固定标签图 ({base_atlas}_fseg.nii.gz)")
                
            print("Loading fixed atlas label from:", fixed_label_path)
            fixed_label = sitk.GetArrayFromImage(sitk.ReadImage(fixed_label_path))
            fixed_label_np = fixed_label[np.newaxis, np.newaxis, ...] 

            for file in test_file_lst:
                name = os.path.split(file)[1]
                moving_name_base = name.replace('.nii.gz', '').replace('.nii', '')
                
                input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
                input_moving = torch.from_numpy(input_moving).to(device).float()
                    
                # 寻找对应的 Moving 标签文件
                label_file = os.path.join(args.test_label_dir, moving_name_base + '_fseg.nii.gz')
                if not os.path.exists(label_file):
                    label_file = os.path.join(args.test_label_dir, moving_name_base + '_fseg.nii')
                if not os.path.exists(label_file):
                    label_file = os.path.join(args.test_label_dir, moving_name_base + '.nii.gz')
                if not os.path.exists(label_file):
                    label_file = os.path.join(args.test_label_dir, moving_name_base + '.nii')
                    
                if not os.path.exists(label_file):
                    raise ValueError(f"错误：未找到 Moving 标签文件: {label_file}")
                
                input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
                input_label = torch.from_numpy(input_label).to(device).float()                    
                
                sub_name = moving_name_base

                m_feat_128_path = os.path.join(args.feature_dir, sub_name + '_fused_128.pt')
                m_feat_64_path  = os.path.join(args.feature_dir, sub_name + '_fused_64.pt')
                m_feat_32_path  = os.path.join(args.feature_dir, sub_name + '_src_32.pt')

                m_feat_128 = torch.load(m_feat_128_path, map_location='cpu').float().to(device)
                m_feat_64  = torch.load(m_feat_64_path, map_location='cpu').float().to(device)
                m_feat_32  = torch.load(m_feat_32_path, map_location='cpu').float().to(device)

                if m_feat_128.shape[0] == 1 and m_feat_128.dim() > 5: m_feat_128 = m_feat_128.squeeze(0)
                if m_feat_64.shape[0] == 1 and m_feat_64.dim() > 5:   m_feat_64 = m_feat_64.squeeze(0)
                if m_feat_32.shape[0] == 1 and m_feat_32.dim() > 5:   m_feat_32 = m_feat_32.squeeze(0)

                m_feat_128 = m_feat_128.unsqueeze(0)
                m_feat_64  = m_feat_64.unsqueeze(0)
                m_feat_32  = m_feat_32.unsqueeze(0)
                moving_feats = (m_feat_128, m_feat_64, m_feat_32)
         
                # 记录推理时间
                t_start = time.time()
                x_in = torch.cat((input_moving, input_fixed), dim=1)
                Warp, Flow = Registrationnet(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
                t_end = time.time() - t_start
                
                # 利用 Flow 变形 Moving Label
                pred_label = STN_label(input_label, Flow)
                pred_label_np = pred_label[0, 0, ...].cpu().detach().numpy()

                # =========================================================================
                # 🌟 核心新增：自动保存用于画对比大图的 3 个关键 3D 文件 🌟
                # =========================================================================
                sub_save_dir = os.path.join(args.test_result, moving_name_base)
                os.makedirs(sub_save_dir, exist_ok=True)

                # 1. 保存配准形变后的移动图像 (Warped Image -> 用于对比大图第 1 行)
                warp_sitk = sitk.GetImageFromArray(Warp[0, 0, ...].cpu().detach().numpy())
                warp_sitk.SetOrigin(f_img.GetOrigin())
                warp_sitk.SetDirection(f_img.GetDirection())
                warp_sitk.SetSpacing(f_img.GetSpacing())
                sitk.WriteImage(warp_sitk, os.path.join(sub_save_dir, "warped_image.nii.gz"))

                # 2. 保存配准形变后的移动标签 (Warped Label -> 用于对比大图第 2 行)
                label_sitk = sitk.GetImageFromArray(pred_label_np.astype(np.int16))
                label_sitk.SetOrigin(f_img.GetOrigin())
                label_sitk.SetDirection(f_img.GetDirection())
                label_sitk.SetSpacing(f_img.GetSpacing())
                sitk.WriteImage(label_sitk, os.path.join(sub_save_dir, "warped_label.nii.gz"))

                # 3. 保存三维位移矢量场 (Flow: [1, 3, D, H, W] -> [D, H, W, 3] -> 用于第 3 行网格 & 第 4 行 RGB)
                flow_vector = Flow[0].cpu().detach().permute(1, 2, 3, 0).numpy()
                flow_sitk = sitk.GetImageFromArray(flow_vector, isVector=True)
                flow_sitk.SetOrigin(f_img.GetOrigin())
                flow_sitk.SetDirection(f_img.GetDirection())
                flow_sitk.SetSpacing(f_img.GetSpacing())
                sitk.WriteImage(flow_sitk, os.path.join(sub_save_dir, "flow.nii.gz"))

                # 1. 计算 DSC (%)
                dice_raw = Dice_local(fixed_label_np[0, 0, ...], pred_label_np, labels=[1, 2, 3])
                dice_pct = [d * 100 for d in dice_raw]
                
                # 2. 计算 HD95
                if has_hd95:
                    hd_res = hd95(pred_label_np, fixed_label_np[0, 0, ...]) 
                    hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = hd_res[0][0], hd_res[0][1], hd_res[0][2], hd_res[0][3]
                else:
                    hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = 0.0, 0.0, 0.0, 0.0
                
                # 3. 计算 ASSD
                assd_res = loss_my.mutil_ASSD(pred_label_np, fixed_label_np[0, 0, ...]) 
                
                # 4. 计算折叠率 (NJD)
                flow_np = Flow.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
                njd_pct = loss_my.Get_Ja(flow_np) * 100
                
                print("name = {}, CSF DSC = {:.2f}%, GM DSC = {:.2f}%, WM DSC = {:.2f}%, "
                      "CSF ASSD = {:.4f}, GM ASSD = {:.4f}, WM ASSD = {:.4f}, "
                      "NJD = {:.4f}%, Time = {:.4f}s".format(
                      name, dice_pct[0], dice_pct[1], dice_pct[2],
                      assd_res[0][0], assd_res[0][1], assd_res[0][2],
                      njd_pct, t_end))
                
                # 收集数据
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
                
            # 打包保存结果至 Excel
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
                np.mean(Runtime_result), np.std(Runtime_result)
            ]]
          
            os.makedirs('/data_10T/dcy/VoxelMorph/new_excel/', exist_ok=True)
            excel_path = '/data_10T/dcy/VoxelMorph/new_excel/OASIS1_VM_SAM_Atlas_0457_FullModel.xlsx'
            write_excel_xls_append(excel_path, b)
            print(f"Results appended to: {excel_path}")
            
            print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
            print('Overall DSC  : {:.2f}% ({:.2f}%)'.format(np.mean(DSC), np.std(DSC)))
            print('Overall ASSD : {:.3f} ({:.3f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
            if has_hd95:
                print('Overall HD95 : {:.3f} ({:.3f})'.format(np.mean(HD95_all), np.std(HD95_all)))
            print('-'*80)
            
            # 🌟 打印各脑组织 (CSF, GM, WM) 分项 DSC
            print('DSC (%)  -> CSF: {:.2f}% ({:.2f}%) | GM: {:.2f}% ({:.2f}%) | WM: {:.2f}% ({:.2f}%)'.format(
                np.mean(csf), np.std(csf),
                np.mean(gm), np.std(gm),
                np.mean(wm), np.std(wm)
            ))
            
            # 🌟 打印各脑组织 (CSF, GM, WM) 分项 ASSD
            print('ASSD     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
                np.mean(assd_csf), np.std(assd_csf),
                np.mean(assd_gm), np.std(assd_gm),
                np.mean(assd_wm), np.std(assd_wm)
            ))
            
            # 🌟 如果有 HD95，打印各脑组织分项 HD95
            if has_hd95:
                print('HD95     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
                    np.mean(hd_csf), np.std(hd_csf),
                    np.mean(hd_gm), np.std(hd_gm),
                    np.mean(hd_wm), np.std(hd_wm)
                ))
                
            print('-'*80)
            print('NJD (%)  -> Mean: {:.4f}% ({:.4f}%)'.format(np.mean(jacob), np.std(jacob)))
            print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result), np.std(Runtime_result)))
            print('-'*80 + '\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test VoxelMorph with SAM on OASIS1 (Atlas 0457)")
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='0')
    parser.add_argument("--train_dir", type=str, help="data folder with training vols", dest="train_dir", default="/data_10T/dcy/data/OASIS1_MY/")
    parser.add_argument("--test_image_dir", type=str, help="测试影像路径", dest="test_image_dir", default="/data_10T/dcy/data/OASIS1_MY/test/image")
    parser.add_argument("--test_label_dir", type=str, help="测试标签路径", dest="test_label_dir", default="/data_10T/dcy/data/OASIS1_MY/test/label")
    parser.add_argument("--feature_dir", type=str, help="大模型特征池路径", dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
    
    # 🌟 对齐训练保存的 0457 完整版模型目录
    parser.add_argument("--model_dir", type=str, help="模型权重目录", dest="model_dir", default="model/VoxelMorph_with_SAM/OASIS1_Atlas_0457_FullModel")
    parser.add_argument("--test_result", type=str, help="test_result", dest="test_result", default="data/SAM_OASIS1_VM_Atlas_0457_FullModel")
    
    # 🌟 对齐固定 Atlas 模板文件名
    parser.add_argument("--atlas_name", type=str, help="filename of the fixed atlas template inside data_root", dest="atlas_name", default="OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
    
    args = parser.parse_args()

    # 自动定位模型文件夹下的 210.pth 或 300.pth 权重
    model_dir_path = args.model_dir if args.model_dir.endswith('/') else args.model_dir + '/'
    get_models = glob.glob(model_dir_path + '210.pth')
    if len(get_models) == 0:
        get_models = glob.glob(model_dir_path + '300.pth')
    if len(get_models) == 0:
        get_models = glob.glob(model_dir_path + '*.pth')

    test(get_models, args)