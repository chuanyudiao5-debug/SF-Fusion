# -*- coding: utf-8 -*-
"""
动态LSDF (PyTorch 级联配准 - 两两随机配准版测试脚本)
100% 对齐 SimpleITK 空间轴顺序 [Z, Y, X]，测试集中 10 个样本进行两两不重复注册评估（共 90 对配准组合）
"""

import os
import sys
import glob
import gc
import inspect
import time
import re
from argparse import ArgumentParser

# =====================================================================
# NumPy 1.24+ 兼容性热补丁：修复第三方库 np.bool 移除报错 [1.2.8]
# =====================================================================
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

# 彻底防错：直接导入整个模块，避免导入名称发生冲突 [1.1.2]
import write_excel

# 对 HD95 评估进行安全导入与容错保护
try:
    from metrics import mutil_hd95 as hd95
    has_hd95 = True
except ModuleNotFoundError:
    has_hd95 = False
    print("\n[提示] 未在当前目录下检测到 'metrics' 文件夹，HD95 距离计算将被自动跳过。")

# 严格恢复为您当前环境下正常工作的模型导入路径
from Model.NICENET_networks_sam import RegistrationNet, SpatialTransformer


# =====================================================================
# 🌟 安全写入辅助函数（带完整模块寻址，避免 xlrd 找不到文件崩溃）
# =====================================================================
def safe_write_excel_append(path, value, sheet_name="sheet1"):
    """
    安全地向 Excel 追加数据。如果文件或父级目录不存在，会自动创建。
    """
    dir_name = os.path.dirname(path)
    if dir_name and not os.path.exists(dir_name):
        os.makedirs(dir_name, exist_ok=True)
        
    if not os.path.exists(path):
        write_excel.write_excel_xls(path, sheet_name, value)
    else:
        write_excel.write_excel_xls_append(path, value)


# =====================================================================
# 大模型多尺度特征的读取和 CPU 高性能插值缩放（严格对齐训练精度设计）
# =====================================================================
def load_sam_features(feature_dir, sub_name, level, device):
    if level == 128:
        file_suffix = '_fused_128.pt'
        target_size = [80, 96, 80]    # Scale 1/2
        c_dim = 32
    elif level == 64:
        file_suffix = '_fused_64.pt'
        target_size = [40, 48, 40]    # Scale 1/4
        c_dim = 64
    else:
        file_suffix = '_src_32.pt'
        target_size = [20, 24, 20]    # Scale 1/8
        c_dim = 256
        
    try:
        # 1. 载入原始 PyTorch 特征
        feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu')
        
        # 安全兼容：如果保存在磁盘上的特征是 Half 类型，CPU 上的 F.interpolate 会报错。
        # 故在 CPU 上插值前临时转为 float()，彻底解决 "compute_indices_weights_linear" 报错。
        feat_pt = feat_pt.float()

        # 2. 转换为 PyTorch 标准 3D 插值布局: [Batch=S, Channel=C, Depth=D_original, Height=H, Width=W]
        feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
        # 3. 进行多尺度下采样
        feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
        # 4. 转置为 [D, S, C, H, W] 布局
        feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
        
        # 5. 严格对齐训练代码精度设计：增加 Batch 维度并送入 GPU (CUDA 下使用 Half 精度以节省显存)
        if device.type == 'cuda':
            feat_pytorch = feat_pytorch.unsqueeze(0).to(device).half()
        else:
            feat_pytorch = feat_pytorch.unsqueeze(0).to(device).float()
    except Exception as e:
        if device.type == 'cuda':
            feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.half)
        else:
            feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float)
        print(f"Warning: Failed to load feature for {sub_name}, Level {level}. Zero filled. Error: {e}")
        
    return feat_pytorch


# =====================================================================
# 兼容性适配：动态检测并实例化 SpatialTransformer
# =====================================================================
def get_spatial_transformer(vol_size, mode, device):
    init_params = inspect.signature(SpatialTransformer.__init__).parameters
    params = [p for p in init_params if p != 'self']
    
    if len(params) > 0 and params[0] == 'size':
        print(f"STN Signature detected: SpatialTransformer(size, mode), size={vol_size}, mode='{mode}'")
        return SpatialTransformer(vol_size, mode=mode).to(device)
    elif 'size' in params:
        print(f"STN Signature detected: SpatialTransformer(..., size=...), size={vol_size}, mode='{mode}'")
        return SpatialTransformer(size=vol_size, mode=mode).to(device)
    else:
        print(f"STN Signature detected: SpatialTransformer(mode), mode='{mode}' (size ignored)")
        return SpatialTransformer(mode=mode).to(device)


def test_pairwise(gpu_id, test_img_dir, test_label_dir, feature_dir, model_path, excel_final_name, vol_size=(160, 192, 160)):
    # 将 labels 显式局部定义，彻底根除 NameError 报错
    labels = np.array([1, 2, 3])
    
    device = torch.device('cuda:{}'.format(gpu_id) if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 劫持 STN 的 forward，保持 float32 运算安全性
    original_stn_forward = SpatialTransformer.forward
    def patched_stn_forward(self, src, flow):
        with torch.cuda.amp.autocast(enabled=False):
            return original_stn_forward(self, src.float(), flow.float())
    SpatialTransformer.forward = patched_stn_forward

    # 1. 查找全部测试脑图像
    test_file_lst = glob.glob(os.path.join(test_img_dir, "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    num_subjects = len(test_file_lst)
    print("Total images found in test folder: ", num_subjects)
    
    if num_subjects <= 1:
        print("Error: For pairwise registration, you must have at least 2 images!")
        return

    # 2. 载入网络并切换至 eval 状态
    model = RegistrationNet(dim=3, vol_size=vol_size).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print('Successfully loaded PyTorch model: ', model_path)

    # 3. 动态获取 STN 采样器 (Nearest 模式用于变换标签)
    stn_nearest = get_spatial_transformer(vol_size, mode='nearest', device=device)

    # 评估指标收集池
    Dice_result = [] 
    csf = []
    gm = []
    wm = []
    NJD_result = []
    
    hcsf = []
    hgm = []
    hwm = []
    ASSD_all = []

    hd_csf = []
    hd_gm = []
    hd_wm = []
    HD95_all = []

    Runtime_result = []
    
    pair_count = 0
    # 4. 双循环：两两不重复注册
    for file_i in test_file_lst:
        fix_name = os.path.split(file_i)[1]
        base_name_fix = fix_name.replace('.nii.gz', '').replace('.nii', '')
        
        # 🌟 4.1 彻底使用 SimpleITK 读取 Fixed 图像以保证 [Z, Y, X] 轴顺序对齐 🌟
        fixed_img_data = sitk.GetArrayFromImage(sitk.ReadImage(file_i))
        input_fixed = torch.from_numpy(fixed_img_data).unsqueeze(0).unsqueeze(0).to(device).float()
        
        # 🌟 4.2 彻底使用 SimpleITK 读取 Fixed 标签以保证 [Z, Y, X] 轴顺序对齐 🌟
        fixed_seg_path = glob.glob(os.path.join(test_label_dir, fix_name[:3] + "*"))[0]
        fix_seg = sitk.GetArrayFromImage(sitk.ReadImage(fixed_seg_path))
        
        # 🌟 4.3 一次性加载该 Fixed 图像的大模型多尺度特征
        f_128 = load_sam_features(feature_dir, base_name_fix, 128, device)
        f_64  = load_sam_features(feature_dir, base_name_fix, 64, device)
        f_32  = load_sam_features(feature_dir, base_name_fix, 32, device)
        fixed_feats = (f_128, f_64, f_32)
        
        for file_j in test_file_lst:
            if file_i != file_j:
                pair_count += 1
                mov_name = os.path.split(file_j)[1]
                base_name_mov = mov_name.replace('.nii.gz', '').replace('.nii', '')
                print(f"[{pair_count:02d}/90] Registering: {base_name_mov} ---> {base_name_fix}")
                
                # 🌟 4.4 彻底使用 SimpleITK 读取当前 Moving 图像以保证 [Z, Y, X] 轴顺序对齐 🌟
                mov_img_data = sitk.GetArrayFromImage(sitk.ReadImage(file_j))
                input_moving = torch.from_numpy(mov_img_data).unsqueeze(0).unsqueeze(0).to(device).float()
                
                # 🌟 4.5 彻底使用 SimpleITK 读取当前 Moving 标签以保证 [Z, Y, X] 轴顺序对齐 🌟
                mov_seg_path = glob.glob(os.path.join(test_label_dir, mov_name[:3] + "*"))[0]
                mov_seg = sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_path))
                input_mov_seg = torch.from_numpy(mov_seg).unsqueeze(0).unsqueeze(0).to(device).float()
               
                # 使用 PyTorch 进行多尺度下采样
                mov_down_2 = F.interpolate(input_moving, scale_factor=0.5, mode='trilinear', align_corners=True)
                mov_down_4 = F.interpolate(input_moving, scale_factor=0.25, mode='trilinear', align_corners=True)
                mov_down_8 = F.interpolate(input_moving, scale_factor=0.125, mode='trilinear', align_corners=True)

                # 载入当前 Moving 样本的大模型多尺度特征
                m_128 = load_sam_features(feature_dir, base_name_mov, 128, device)
                m_64  = load_sam_features(feature_dir, base_name_mov, 64, device)
                m_32  = load_sam_features(feature_dir, base_name_mov, 32, device)
                moving_feats = (m_128, m_64, m_32)

                # 执行配准前向推理
                t_start = time.time()
                with torch.no_grad():
                    with torch.cuda.amp.autocast():
                        outputs = model(
                            input_moving, input_fixed, 
                            moving_feats=moving_feats, fixed_feats=fixed_feats,
                            mov_down_2=mov_down_2, mov_down_4=mov_down_4, mov_down_8=mov_down_8
                        )
                    
                    outputs = [x.float() for x in outputs]
                    flow_1 = outputs[0]  # Shape: [1, 3, D, H, W]
                    t_end = time.time() - t_start
                    
                    # 使用 Nearest STN 变换 Moving 标签到 Fixed 空间
                    warp_seg_torch = stn_nearest(input_mov_seg, flow_1)
                    warp_seg = warp_seg_torch.squeeze().cpu().numpy()  # [D, H, W]
                
                # 计算评估指标
                Dice_val, _ = dice(warp_seg, fix_seg, labels, nargout=2)
                dice_mean = np.mean(Dice_val)
                
                # 计算雅可比行列式负行列式比率（严格对齐 DVF 维度排列 [1, D, H, W, 3]）
                flow_numpy = flow_1.permute(0, 2, 3, 4, 1).cpu().numpy()  # [1, D, H, W, 3]
                NJD_val = Get_Jac(flow_numpy)
                
                # 计算表面对称距离 (ASSD)
                h = assd(warp_seg, fix_seg)
                assd_mean = np.mean([h[0][0], h[0][1], h[0][2]])
                
                # 计算 HD95
                if has_hd95:
                    hd_res = hd95(warp_seg, fix_seg)
                    hd_mean = np.mean([hd_res[0][0], hd_res[0][1], hd_res[0][2]])
                else:
                    hd_res = [[0.0, 0.0, 0.0]]
                    hd_mean = 0.0
                    
                # 全面恢复逐个案例控制台实时输出
                print("pair = {}->{}, Mean DSC = {:.4f}, CSF = {:.4f}, GM = {:.4f}, WM = {:.4f}, "
                      "Mean ASSD = {:.4f}, CSF = {:.4f}, GM = {:.4f}, WM = {:.4f}, "
                      "Mean HD95 = {:.3f}mm, CSF = {:.3f}, GM = {:.3f}, WM = {:.3f}, "
                      "NJD = {:.6f}, Time = {:.4f}s".format(
                      base_name_mov, base_name_fix, dice_mean, Dice_val[0], Dice_val[1], Dice_val[2],
                      assd_mean, h[0][0], h[0][1], h[0][2],
                      hd_mean, hd_res[0][0], hd_res[0][1], hd_res[0][2],
                      NJD_val, t_end))
                
                # 收集数据
                Dice_result.append(dice_mean)
                csf.append(Dice_val[0])
                gm.append(Dice_val[1])
                wm.append(Dice_val[2])
                
                NJD_result.append(NJD_val)
                
                hcsf.append(h[0][0])
                hgm.append(h[0][1])
                hwm.append(h[0][2])
                ASSD_all.append(assd_mean)

                hd_csf.append(hd_res[0][0])
                hd_gm.append(hd_res[0][1])
                hd_wm.append(hd_res[0][2])
                HD95_all.append(hd_mean)

                Runtime_result.append(t_end)
                
                # 手动清理显存并回收
                del input_moving, m_128, m_64, m_32, input_mov_seg, warp_seg_torch
                torch.cuda.empty_cache()
                gc.collect()
        
        # 清理该 Fixed 图像对应的临时大特征显存
        del input_fixed, f_128, f_64, f_32
        torch.cuda.empty_cache()
        gc.collect()
                
    # 🌟 5. 汇总指标追加写入到 Excel
    b = [[
        model_path, 
        np.mean(Dice_result), np.std(Dice_result),
        np.mean(csf), np.std(csf),
        np.mean(gm), np.std(gm),
        np.mean(wm), np.std(wm),                    
        np.mean(ASSD_all), np.std(ASSD_all),
        np.mean(hcsf), np.std(hcsf),
        np.mean(hgm), np.std(hgm),
        np.mean(hwm), np.std(hwm),
        np.mean(HD95_all), np.std(HD95_all),
        np.mean(hd_csf), np.std(hd_csf),
        np.mean(hd_gm), np.std(hd_gm),
        np.mean(hd_wm), np.std(hd_wm),
        np.mean(NJD_result), np.std(NJD_result),
        np.mean(Runtime_result), np.std(Runtime_result)
    ]]            
    
    safe_write_excel_append(excel_final_name, b)
    
    # 🌟 6. 全面恢复汇总指标终端大表（Summary Statistics）
    print('\n' + '-'*30 + ' Summary Statistics (Pairwise) ' + '-'*30)
    print('Overall DSC  : {:.4f} ({:.4f})'.format(np.mean(Dice_result), np.std(Dice_result)))
    print('Overall ASSD : {:.4f} ({:.4f})'.format(np.mean(ASSD_all), np.std(ASSD_all)))
    if has_hd95:
        print('Overall HD95 : {:.4f} ({:.4f})'.format(np.mean(HD95_all), np.std(HD95_all)))
    print('-'*70)
    
    print('DSC      -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
        np.mean(csf), np.std(csf), np.mean(gm), np.std(gm), np.mean(wm), np.std(wm)))
    print('ASSD     -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
        np.mean(hcsf), np.std(hcsf), np.mean(hgm), np.std(hgm), np.mean(hwm), np.std(hwm)))
    if has_hd95:
        print('HD95     -> CSF: {:.4f} ({:.4f}) | GM: {:.4f} ({:.4f}) | WM: {:.4f} ({:.4f})'.format(
            np.mean(hd_csf), np.std(hd_csf), np.mean(hd_gm), np.std(hd_gm), np.mean(hd_wm), np.std(hd_wm)))
    
    print('NJD      -> Mean: {:.6f} ({:.6f})'.format(np.mean(NJD_result), np.std(NJD_result)))
    print('Runtime  -> Mean: {:.4f}s ({:.4f}s)'.format(np.mean(Runtime_result), np.std(Runtime_result)))
    print('-'*80 + '\n')


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--test_img_dir", type=str, default="/home/chaosuan/dcy/data/LPBA/test/image10", help="Folder with test images")
    parser.add_argument("--test_label_dir", type=str, default="/home/chaosuan/dcy/data/LPBA/test/label10", help="Folder with test labels")
    parser.add_argument("--feature_dir", type=str, default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/", help="Preloaded feature folder")
    
    # 支持批量通配符加载
    parser.add_argument("--model_path", type=str, default="model_result/LPBA40_NICENET-1e-5s_qupinghua/*.pth", help="Model checkpoint path or wildcard pattern")
    
    # Excel 最终输出路径
    parser.add_argument("--excel_final_name", type=str, default="excel/Dice-Assd-Njd.xlsx", help="Excel output path")
    
    args = parser.parse_args()
    
    get_models = glob.glob(args.model_path)
    
    if len(get_models) == 0:
        if os.path.isdir(args.model_path):
            get_models = glob.glob(os.path.join(args.model_path, "*.pth"))
        elif os.path.exists(args.model_path):
            get_models = [args.model_path]
            
    if len(get_models) == 0:
        raise FileNotFoundError(f"未找到任何匹配的权重文件，请检查您的 --model_path 参数: {args.model_path}")
        
    # 精准提取数字进行数值大小排序
    def get_epoch_num(path):
        filename = os.path.basename(path)
        match = re.search(r'(\d+)', filename)
        return int(match.group(1)) if match else 0
        
    sorted_models = sorted(get_models, key=get_epoch_num)
    print(f"\nFound {len(sorted_models)} models to evaluate. Sorted path list:\n", "\n".join(sorted_models))
    
    for current_model in sorted_models:
        print('\n' + '='*70)
        print('>>> Evaluating Current Model Checkpoint (Pairwise): ', current_model)
        print('='*70)
        
        test_pairwise(
            gpu_id=args.gpu,
            test_img_dir=args.test_img_dir,
            test_label_dir=args.test_label_dir,
            feature_dir=args.feature_dir,
            model_path=current_model,
            excel_final_name=args.excel_final_name
        )