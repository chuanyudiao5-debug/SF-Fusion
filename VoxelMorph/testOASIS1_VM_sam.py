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
# # 🌟【完全和 LPBA40 一致】：使用本地已经正常工作的 STN, models 和 loss_my
# from STN import SpatialTransformer
# from models import VxmDense_2
# import loss_my

# # 🌟【完全和 LPBA40 一致】：对 HD95 (metrics) 进行安全导入容错
# try:
#     from metrics import mutil_hd95 as hd95
#     has_hd95 = True
# except ModuleNotFoundError:
#     has_hd95 = False
#     print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。")
#     print("[提示] 如需开启 HD95 计算，请将 SAMRegNet 目录下的 'metrics' 文件夹复制到当前目录。\n")

# # 🌟【完全和 LPBA40 一致】：使用本地脚本自带的 Dice 计算函数（强制对齐 labels=[1, 2, 3]）
# def Dice_local(vol1, vol2, labels=None, nargout=1):
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))  # 移除背景
#     if len(labels) == 0:
#         return 0.0
#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = vol1 == lab
#         vol2l = vol2 == lab
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)  # 防止除以 0
#         dicem[idx] = top / bottom
#     if nargout == 1:
#         return dicem
#     else:
#         return (dicem, labels)

# # 模型权重读取目录
# model_dir = 'model/VoxelMorph_with_SAM/OASIS1_Atlas/'

# def make_dirs():
#     if not os.path.exists(args.test_result):
#         os.makedirs(args.test_result)

# def save_image(img, ref_img, name):
#     img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
#     img.SetOrigin(ref_img.GetOrigin())
#     img.SetDirection(ref_img.GetDirection())
#     img.SetSpacing(ref_img.GetSpacing())
#     sitk.WriteImage(img, os.path.join(args.test_result, name))


# def test(get_models, args):  
#     make_dirs()
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

#     # 1. 载入 Fixed（固定模板）影像
#     f_img = sitk.ReadImage(os.path.join(args.train_dir, "train", args.atlas_name))
#     if not os.path.exists(os.path.join(args.train_dir, "train", args.atlas_name)):
#         # 兼容性备用路径
#         f_img = sitk.ReadImage(os.path.join(args.train_dir, args.atlas_name))
        
#     input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
#     input_fixed = torch.from_numpy(input_fixed).to(device).float()
#     vol_size = input_fixed.shape[2:]

#     # 2. 载入 Fixed 影像的大模型特征
#     print("Loading fixed image large-model features...")
#     fixed_sub_name = args.atlas_name.replace('.nii.gz', '')
#     fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
#     fixed_feat_64_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
#     fixed_feat_32_path = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

#     fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu').float().to(device)
#     fixed_feat_64 = torch.load(fixed_feat_64_path, map_location='cpu').float().to(device)
#     fixed_feat_32 = torch.load(fixed_feat_32_path, map_location='cpu').float().to(device)

#     if fixed_feat_128.shape[0] == 1 and fixed_feat_128.dim() > 4: fixed_feat_128 = fixed_feat_128.squeeze(0)
#     if fixed_feat_64.shape[0] == 1 and fixed_feat_64.dim() > 4:   fixed_feat_64 = fixed_feat_64.squeeze(0)
#     if fixed_feat_32.shape[0] == 1 and fixed_feat_32.dim() > 4:   fixed_feat_32 = fixed_feat_32.squeeze(0)

#     fixed_feat_128 = fixed_feat_128.unsqueeze(0)
#     fixed_feat_64 = fixed_feat_64.unsqueeze(0)
#     fixed_feat_32 = fixed_feat_32.unsqueeze(0)
#     fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

#     # 3. 读入测试数据集列表
#     test_file_lst = glob.glob(os.path.join(args.test_image_dir, "*.nii.gz"))
#     print("The number of test data: ", len(test_file_lst))
#     model_num = len(get_models)
#     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
#     with torch.no_grad():
#         for a in range(0, model_num):
#             current_model = sorted_models[a]
#             print('\n' + '='*50)
#             print('current model and i: ', current_model)
#             print('='*50)
            
#             Registrationnet = VxmDense_2(vol_size).to(device)
#             Registrationnet.load_state_dict(torch.load(current_model, map_location=device))
            
#             STN_img = SpatialTransformer(mode='bilinear').to(device)
#             STN_label = SpatialTransformer(mode='nearest').to(device)
            
#             Registrationnet.eval()
#             STN_img.eval()
#             STN_label.eval()

#             # --- DSC 统计池（转换至百分制 %） ---
#             DSC = []
#             csf = []
#             gm = []
#             wm = []
            
#             # --- ASSD 统计池 ---
#             ASSD_all = []
#             assd_csf = []
#             assd_gm = []
#             assd_wm = []
            
#             # --- HD95 统计池 ---
#             HD95_all = []
#             hd_csf = []
#             hd_gm = []
#             hd_wm = []
            
#             # --- NJD (%) & 时间统计池 ---
#             jacob = []  
#             Runtime_result = []  
            
#             # 读入 fixed 图像对应的 label
#             fixed_label_path = os.path.join(args.train_dir, "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc_fseg.nii.gz")
#             if not os.path.exists(fixed_label_path):
#                 # 兼容性备用路径
#                 fixed_label_path = os.path.join(args.train_dir, "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc_fseg.nii.gz")
#             fixed_label = sitk.GetArrayFromImage(sitk.ReadImage(fixed_label_path))
#             fixed_label_np = fixed_label[np.newaxis, np.newaxis, ...] 

#             for file in test_file_lst:
#                 name = os.path.split(file)[1]
#                 moving_name_base = name.replace('.nii.gz', '')
                
#                 input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
#                 input_moving = torch.from_numpy(input_moving).to(device).float()
                    
#                 # 读入 moving 图像对应的 label
#                 label_file = os.path.join(args.test_label_dir, moving_name_base + '_fseg.nii.gz')
#                 if not os.path.exists(label_file):
#                     raise ValueError(f"错误：未找到 Moving 标签文件: {label_file}")
                
#                 input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
#                 input_label = torch.from_numpy(input_label).to(device).float()                    
                
#                 # 对应当前 file 提取 sub_name 并载入 Moving 图像的大模型特征
#                 sub_name = moving_name_base

#                 m_feat_128_path = os.path.join(args.feature_dir, sub_name + '_fused_128.pt')
#                 m_feat_64_path = os.path.join(args.feature_dir, sub_name + '_fused_64.pt')
#                 m_feat_32_path = os.path.join(args.feature_dir, sub_name + '_src_32.pt')

#                 m_feat_128 = torch.load(m_feat_128_path, map_location='cpu').float().to(device)
#                 m_feat_64 = torch.load(m_feat_64_path, map_location='cpu').float().to(device)
#                 m_feat_32 = torch.load(m_feat_32_path, map_location='cpu').float().to(device)

#                 if m_feat_128.shape[0] == 1 and m_feat_128.dim() > 4: m_feat_128 = m_feat_128.squeeze(0)
#                 if m_feat_64.shape[0] == 1 and m_feat_64.dim() > 4:   m_feat_64 = m_feat_64.squeeze(0)
#                 if m_feat_32.shape[0] == 1 and m_feat_32.dim() > 4:   m_feat_32 = m_feat_32.squeeze(0)

#                 m_feat_128 = m_feat_128.unsqueeze(0)
#                 m_feat_64 = m_feat_64.unsqueeze(0)
#                 m_feat_32 = m_feat_32.unsqueeze(0)
#                 moving_feats = (m_feat_128, m_feat_64, m_feat_32)
         
#                 # 原位记录前向推演纯净时间
#                 t_start = time.time()
#                 x_in = torch.cat((input_moving, input_fixed), dim=1)
#                 Warp, Flow = Registrationnet(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
#                 t_end = time.time() - t_start
                
#                 # 利用 Flow 变形 moving 的 label
#                 pred_label = STN_label(input_label, Flow)
#                 pred_label_np = pred_label[0, 0, ...].cpu().detach().numpy()
                
#                 # 1. 计算 DSC 并转换成百分比格式 (%)，使用本地定义的 Dice_local
#                 dice_raw = Dice_local(fixed_label_np[0, 0, ...], pred_label_np, labels=[1, 2, 3])
#                 dice_pct = [d * 100 for d in dice_raw]
                
#                 # 2. 安全调用 HD95 距离计算
#                 if has_hd95:
#                     hd_res = hd95(pred_label_np, fixed_label_np[0, 0, ...]) 
#                     hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = hd_res[0][0], hd_res[0][1], hd_res[0][2], hd_res[0][3]
#                 else:
#                     hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = 0.0, 0.0, 0.0, 0.0
                
#                 # 3. 🌟【使用本地 loss_my计算 ASSD】🌟
#                 assd_res = loss_my.mutil_ASSD(pred_label_np, fixed_label_np[0, 0, ...]) 
                
#                 # 4. 🌟【使用本地 loss_my.Get_Ja计算折叠率 (NJD)】🌟
#                 flow_np = Flow.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#                 njd_pct = loss_my.Get_Ja(flow_np) * 100
                
#                 print("name = {}, CSF DSC = {:.2f}%, GM DSC = {:.2f}%, WM DSC = {:.2f}%, "
#                       "CSF ASSD = {:.4f}, GM ASSD = {:.4f}, WM ASSD = {:.4f}, "
#                       "CSF HD95 = {:.3f}mm, GM HD95 = {:.3f}mm, WM HD95 = {:.3f}mm, "
#                       "NJD = {:.4f}%, Time = {:.4f}s".format(
#                       name, dice_pct[0], dice_pct[1], dice_pct[2],
#                       assd_res[0][0], assd_res[0][1], assd_res[0][2],
#                       hd_csf_val, hd_gm_val, hd_wm_val,
#                       njd_pct, t_end))
                
#                 # 收集指标
#                 DSC.append(dice_pct)
#                 csf.append(dice_pct[0])
#                 gm.append(dice_pct[1])
#                 wm.append(dice_pct[2])
                
#                 assd_csf.append(assd_res[0][0])
#                 assd_gm.append(assd_res[0][1])
#                 assd_wm.append(assd_res[0][2])
#                 ASSD_all.append(assd_res[0][3])
                
#                 hd_csf.append(hd_csf_val)
#                 hd_gm.append(hd_gm_val)
#                 hd_wm.append(hd_wm_val)
#                 HD95_all.append(hd_mean_val)
                
#                 jacob.append(njd_pct)
#                 Runtime_result.append(t_end)  
                
#             # 5. 整合打包所有指标至 Excel 行中
#             b = [[
#                 current_model,
#                 np.mean(DSC), np.std(DSC),
#                 np.mean(csf), np.std(csf),
#                 np.mean(gm), np.std(gm),
#                 np.mean(wm), np.std(wm),
#                 np.mean(ASSD_all), np.std(ASSD_all),
#                 np.mean(assd_csf), np.std(assd_csf),
#                 np.mean(assd_gm), np.std(assd_gm),
#                 np.mean(assd_wm), np.std(assd_wm),
#                 np.mean(HD95_all), np.std(HD95_all),
#                 np.mean(hd_csf), np.std(hd_csf),
#                 np.mean(hd_gm), np.std(hd_gm),
#                 np.mean(hd_wm), np.std(hd_wm),
#                 np.mean(jacob), np.std(jacob),
#                 np.mean(Runtime_result), np.std(Runtime_result)
#             ]]
          
#             os.makedirs('/data_10T/dcy/VoxelMorph/new_excel/', exist_ok=True)
#             write_excel_xls_append('/data_10T/dcy/VoxelMorph/new_excel/OASIS1_VM_SAM_Atlas.xlsx', b)
            
#             # 控制台输出日志，便于直接复现和对比论文
#             print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
#             print('Overall DSC  : {:.2f}% ({:.2f}%)'.format(np.mean(DSC), np.std(DSC)))
#             print('Overall ASSD : {:.3f} ({:.3f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
#             if has_hd95:
#                 print('Overall HD95 : {:.3f} ({:.3f})'.format(np.mean(HD95_all), np.std(HD95_all)))
#             print('-'*70)
            
#             print('DSC (%)  -> CSF: {:.2f} ({:.2f}) | GM: {:.2f} ({:.2f}) | WM: {:.2f} ({:.2f})'.format(
#                 np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)))
#             print('ASSD     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
#                 np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm)))
#             if has_hd95:
#                 print('HD95     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
#                     np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)))
            
#             print('NJD (%)  -> Mean: {:.4f}% ({:.4f}%)'.format(np.mean(jacob), np.std(jacob)))
#             print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result), np.std(Runtime_result)))
#             print('-'*80 + '\n')

# if __name__ == "__main__":
#     get_models = glob.glob(model_dir + '300.pth')
#     if len(get_models) == 0:
#         get_models = glob.glob(model_dir + '*.pth')
        
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
#     parser.add_argument("--train_dir", type=str, help="data folder with training vols", dest="train_dir", default="/data_10T/dcy/data/OASIS1/")
#     parser.add_argument("--test_image_dir", type=str, help="测试影像路径", dest="test_image_dir", default="/data_10T/dcy/data/OASIS1/test/image")
#     parser.add_argument("--test_label_dir", type=str, help="测试标签路径", dest="test_label_dir", default="/data_10T/dcy/data/OASIS1/test/label")
#     parser.add_argument("--feature_dir", type=str, help="大模型特征池路径", dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
#     parser.add_argument("--test_result", type=str, help="test_result", dest="test_result", default="data/SAM_OASIS1_VM_Atlas1")
#     parser.add_argument("--atlas_name", type=str, help="filename of the fixed atlas template inside data_root", dest="atlas_name", default="OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
#     args = parser.parse_args()
#     test(get_models, args)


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
# 完全和 LPBA40 一致：使用本地已经正常工作的 STN, models 和 loss_my
from STN import SpatialTransformer
from models import VxmDense_2
import loss_my

# 完全和 LPBA40 一致：对 HD95 (metrics) 进行安全导入容错
try:
    from metrics import mutil_hd95 as hd95
    has_hd95 = True
except ModuleNotFoundError:
    has_hd95 = False
    print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。")
    print("[提示] 如需开启 HD95 计算，请将 SAMRegNet 目录下的 'metrics' 文件夹复制到当前目录。\n")

# 使用本地脚本自带的 Dice 计算函数（强制对齐 labels=[1, 2, 3]）
def Dice_local(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))  # 移除背景
    if len(labels) == 0:
        return 0.0
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)  # 防止除以 0
        dicem[idx] = top / bottom
    if nargout == 1:
        return dicem
    else:
        return (dicem, labels)

# 模型权重读取目录
model_dir = 'model/VoxelMorph_with_SAM/OASIS1_Atlas/'

def make_dirs():
    if not os.path.exists(args.test_result):
        os.makedirs(args.test_result)

def save_image(img, ref_img, name):
    img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
    img.SetOrigin(ref_img.GetOrigin())
    img.SetDirection(ref_img.GetDirection())
    img.SetSpacing(ref_img.GetSpacing())
    sitk.WriteImage(img, os.path.join(args.test_result, name))


def test(get_models, args):  
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 1. 🌟【修复路径】：直接定位 Fixed（固定模板）影像绝对路径
    fixed_path = os.path.join(args.train_dir, args.atlas_name)
    if not os.path.exists(fixed_path):
        raise ValueError(f"错误：未能找到固定模板图: {fixed_path}")
        
    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    vol_size = input_fixed.shape[2:]

    # 2. 载入 Fixed 影像的大模型特征
    print("Loading fixed image large-model features...")
    fixed_sub_name = args.atlas_name.replace('.nii.gz', '')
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

    # 3. 读入测试数据集列表
    test_file_lst = glob.glob(os.path.join(args.test_image_dir, "*.nii.gz"))
    print("The number of test data: ", len(test_file_lst))
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
    with torch.no_grad():
        for a in range(0, model_num):
            current_model = sorted_models[a]
            print('\n' + '='*50)
            print('current model and i: ', current_model)
            print('='*50)
            
            Registrationnet = VxmDense_2(vol_size).to(device)
            Registrationnet.load_state_dict(torch.load(current_model, map_location=device))
            
            STN_img = SpatialTransformer(mode='bilinear').to(device)
            STN_label = SpatialTransformer(mode='nearest').to(device)
            
            Registrationnet.eval()
            STN_img.eval()
            STN_label.eval()

            # --- DSC 统计池（转换至百分制 %） ---
            DSC = []
            csf = []
            gm = []
            wm = []
            
            # --- ASSD 统计池 ---
            ASSD_all = []
            assd_csf = []
            assd_gm = []
            assd_wm = []
            
            # --- HD95 统计池 ---
            HD95_all = []
            hd_csf = []
            hd_gm = []
            hd_wm = []
            
            # --- NJD (%) & 时间统计池 ---
            jacob = []  
            Runtime_result = []  
            
            # 🌟【修复路径】：直接定位 Fixed 影像对应的 label 绝对路径
            fixed_label_name = args.atlas_name.replace(".nii.gz", "_fseg.nii.gz")
            fixed_label_path = os.path.join(args.train_dir, fixed_label_name)
            if not os.path.exists(fixed_label_path):
                raise ValueError(f"错误：未能找到固定标签图: {fixed_label_path}")
                
            fixed_label = sitk.GetArrayFromImage(sitk.ReadImage(fixed_label_path))
            fixed_label_np = fixed_label[np.newaxis, np.newaxis, ...] 

            for file in test_file_lst:
                name = os.path.split(file)[1]
                moving_name_base = name.replace('.nii.gz', '')
                
                input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
                input_moving = torch.from_numpy(input_moving).to(device).float()
                    
                # 读入 moving 图像对应的 label
                label_file = os.path.join(args.test_label_dir, moving_name_base + '_fseg.nii.gz')
                if not os.path.exists(label_file):
                    raise ValueError(f"错误：未找到 Moving 标签文件: {label_file}")
                
                input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
                input_label = torch.from_numpy(input_label).to(device).float()                    
                
                # 对应当前 file 提取 sub_name 并载入 Moving 图像的大模型特征
                sub_name = moving_name_base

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
         
                # 原位记录前向推演纯净时间
                t_start = time.time()
                x_in = torch.cat((input_moving, input_fixed), dim=1)
                Warp, Flow = Registrationnet(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
                t_end = time.time() - t_start
                
                # 利用 Flow 变形 moving 的 label
                pred_label = STN_label(input_label, Flow)
                pred_label_np = pred_label[0, 0, ...].cpu().detach().numpy()
                
                # 1. 计算 DSC 并转换成百分比格式 (%)，使用本地定义的 Dice_local
                dice_raw = Dice_local(fixed_label_np[0, 0, ...], pred_label_np, labels=[1, 2, 3])
                dice_pct = [d * 100 for d in dice_raw]
                
                # 2. 安全调用 HD95 距离计算
                if has_hd95:
                    hd_res = hd95(pred_label_np, fixed_label_np[0, 0, ...]) 
                    hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = hd_res[0][0], hd_res[0][1], hd_res[0][2], hd_res[0][3]
                else:
                    hd_csf_val, hd_gm_val, hd_wm_val, hd_mean_val = 0.0, 0.0, 0.0, 0.0
                
                # 3. 使用本地导入的 loss_my 计算 ASSD
                assd_res = loss_my.mutil_ASSD(pred_label_np, fixed_label_np[0, 0, ...]) 
                
                # 4. 使用本地导入的 loss_my.Get_Ja 计算折叠率 (NJD)
                flow_np = Flow.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
                njd_pct = loss_my.Get_Ja(flow_np) * 100
                
                print("name = {}, CSF DSC = {:.2f}%, GM DSC = {:.2f}%, WM DSC = {:.2f}%, "
                      "CSF ASSD = {:.4f}, GM ASSD = {:.4f}, WM ASSD = {:.4f}, "
                      "CSF HD95 = {:.3f}mm, GM HD95 = {:.3f}mm, WM HD95 = {:.3f}mm, "
                      "NJD = {:.4f}%, Time = {:.4f}s".format(
                      name, dice_pct[0], dice_pct[1], dice_pct[2],
                      assd_res[0][0], assd_res[0][1], assd_res[0][2],
                      hd_csf_val, hd_gm_val, hd_wm_val,
                      njd_pct, t_end))
                
                # 收集指标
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
                
            # 5. 整合打包所有指标至 Excel 行中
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
            write_excel_xls_append('/data_10T/dcy/VoxelMorph/new_excel/OASIS1_VM_SAM_Atlas.xlsx', b)
            
            # 控制台输出日志，便于直接复现和对比论文
            print('\n' + '-'*30 + ' Summary Statistics ' + '-'*30)
            print('Overall DSC  : {:.2f}% ({:.2f}%)'.format(np.mean(DSC), np.std(DSC)))
            print('Overall ASSD : {:.3f} ({:.3f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
            if has_hd95:
                print('Overall HD95 : {:.3f} ({:.3f})'.format(np.mean(HD95_all), np.std(HD95_all)))
            print('-'*70)
            
            print('DSC (%)  -> CSF: {:.2f} ({:.2f}) | GM: {:.2f} ({:.2f}) | WM: {:.2f} ({:.2f})'.format(
                np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)))
            print('ASSD     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
                np.mean(assd_csf), np.std(assd_csf), np.mean(assd_gm), np.std(assd_gm), np.mean(assd_wm), np.std(assd_wm)))
            if has_hd95:
                print('HD95     -> CSF: {:.3f} ({:.3f}) | GM: {:.3f} ({:.3f}) | WM: {:.3f} ({:.3f})'.format(
                    np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)))
            
            print('NJD (%)  -> Mean: {:.4f}% ({:.4f}%)'.format(np.mean(jacob), np.std(jacob)))
            print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result), np.std(Runtime_result)))
            print('-'*80 + '\n')

if __name__ == "__main__":
    get_models = glob.glob(model_dir + '190.pth')
    if len(get_models) == 0:
        get_models = glob.glob(model_dir + '*.pth')
        
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='0')
    parser.add_argument("--train_dir", type=str, help="data folder with training vols", dest="train_dir", default="/data_10T/dcy/data/OASIS11/")
    parser.add_argument("--test_image_dir", type=str, help="测试影像路径", dest="test_image_dir", default="/data_10T/dcy/data/OASIS1/test/image")
    parser.add_argument("--test_label_dir", type=str, help="测试标签路径", dest="test_label_dir", default="/data_10T/dcy/data/OASIS1/test/label")
    parser.add_argument("--feature_dir", type=str, help="大模型特征池路径", dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
    parser.add_argument("--test_result", type=str, help="test_result", dest="test_result", default="data/SAM_OASIS1_VM_Atlas1")
    parser.add_argument("--atlas_name", type=str, help="filename of the fixed atlas template inside data_root", dest="atlas_name", default="OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
    args = parser.parse_args()
    test(get_models, args)