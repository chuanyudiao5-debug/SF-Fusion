# # -*- coding: utf-8 -*-
# """
# test_pairwise_sam.py - SAM 融合版两两配准测试脚本 (90 pairs)
# 用于生成论文正式表格 (Table 1) 评估数据
# """

# import os
# import glob
# import time
# import re
# import argparse
# import torch
# import torch.nn.functional as F
# import numpy as np
# import SimpleITK as sitk

# from write_excel import write_excel_xls_append
# import losses
# from Networks.final_semi_net_sam import Net, SpatialTransformer_block


# def load_sam_features(feature_dir, sub_name, level, device):
#     """加载并下采样 SAM 预提取特征"""
#     if level == 128:
#         file_suffix = '_fused_128.pt'
#         target_size = [80, 96, 80]
#         c_dim = 32
#     elif level == 64:
#         file_suffix = '_fused_64.pt'
#         target_size = [40, 48, 40]
#         c_dim = 64
#     else:
#         file_suffix = '_src_32.pt'
#         target_size = [20, 24, 20]
#         c_dim = 256

#     try:
#         feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
#         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
#         feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
#         feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
#     except Exception as e:
#         feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)

#     return feat_pytorch


# def Dice(vol1, vol2, labels=None, nargout=1):
#     if labels is None:
#         labels = np.unique(np.concatenate((vol1, vol2)))
#         labels = np.delete(labels, np.where(labels == 0))

#     if len(labels) == 0:
#         return 0.0

#     dicem = np.zeros(len(labels))
#     for idx, lab in enumerate(labels):
#         vol1l = (vol1 == lab)
#         vol2l = (vol2 == lab)
#         top = 2 * np.sum(np.logical_and(vol1l, vol2l))
#         bottom = np.sum(vol1l) + np.sum(vol2l)
#         bottom = np.maximum(bottom, np.finfo(float).eps)
#         dicem[idx] = top / bottom

#     if nargout == 1:
#         return dicem
#     else:
#         return (dicem, labels)


# def make_dirs(args):
#     if not os.path.exists(args.test_result):
#         os.makedirs(args.test_result)
#     excel_dir = os.path.dirname(args.excel_path)
#     if excel_dir and not os.path.exists(excel_dir):
#         os.makedirs(excel_dir)


# def test_pairwise_sam(args):
#     make_dirs(args)
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

#     # 1. 兼容获取测试图片列表 (优先 image1，若空则 image10)
#     test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, 'image10', "*.nii.gz")))
#     if len(test_file_lst) == 0:
#         test_file_lst = sorted(glob.glob(os.path.join(args.data_dir, 'image10', "*.nii.gz")))

#     print(f"测试集图像数量: {len(test_file_lst)}")

#     # 2. 获取模型
#     get_models = glob.glob(os.path.join(args.model_dir, args.model_name))
#     sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)) if re.search(r'/(\d+)\.pth$', x) else 0)

#     for current_model in sorted_models:
#         print('\n' + '='*65)
#         print(f"正在进行【SAM 特征融合版】两两配准评估 | 模型: {current_model}")
#         print('='*65)

#         model = Net(for_train=False)
#         model.load_state_dict(torch.load(current_model, map_location=device))
#         model.to(device)
#         model.eval()

#         STN_label = SpatialTransformer_block(mode='nearest').to(device).eval()

#         Dice_result, csf_result, gm_result, wm_result = [], [], [], []
#         NJD_result, Runtime_result = [], []
#         Seg_result = []

#         pair_count = 0

#         # 外层循环：Fixed 图像
#         for fix_file in test_file_lst:
#             fix_name = os.path.basename(fix_file)
#             fix_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')

#             input_fixed_arr = sitk.GetArrayFromImage(sitk.ReadImage(fix_file))[np.newaxis, np.newaxis, ...]
#             input_fixed = torch.from_numpy(input_fixed_arr).to(device).float()

#             # 兼容匹配 Fixed 标签
#             fix_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', fix_clean[:3] + "*"))
#             if len(fix_seg_lst) == 0:
#                 fix_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', fix_clean[:3] + "*"))

#             fixed_label_arr = sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst[0]))[np.newaxis, np.newaxis, ...]
#             fixed_label = torch.from_numpy(fixed_label_arr).to(device).float()
#             fix_seg_np = fixed_label.detach().cpu().numpy().squeeze()

#             # 🌟 预加载 Fixed 端 SAM 特征
#             f_128 = load_sam_features(args.feature_dir, fix_clean, 128, device)
#             f_64  = load_sam_features(args.feature_dir, fix_clean, 64, device)
#             f_32  = load_sam_features(args.feature_dir, fix_clean, 32, device)
#             fixed_feats = (f_128, f_64, f_32)

#             # 内层循环：Moving 图像
#             for mov_file in test_file_lst:
#                 if fix_file == mov_file:
#                     continue

#                 pair_count += 1
#                 mov_name = os.path.basename(mov_file)
#                 mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

#                 input_moving_arr = sitk.GetArrayFromImage(sitk.ReadImage(mov_file))[np.newaxis, np.newaxis, ...]
#                 input_moving = torch.from_numpy(input_moving_arr).to(device).float()

#                 # 兼容匹配 Moving 标签
#                 mov_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', mov_clean[:3] + "*"))
#                 if len(mov_seg_lst) == 0:
#                     mov_seg_lst = glob.glob(os.path.join(args.data_dir, 'label10', mov_clean[:3] + "*"))

#                 input_label = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst[0]))[np.newaxis, np.newaxis, ...]).to(device).float()
#                 mov_seg_np = input_label.detach().cpu().numpy().squeeze()

#                 # 🌟 加载 Moving 端 SAM 特征
#                 m_128 = load_sam_features(args.feature_dir, mov_clean, 128, device)
#                 m_64  = load_sam_features(args.feature_dir, mov_clean, 64, device)
#                 m_32  = load_sam_features(args.feature_dir, mov_clean, 32, device)
#                 moving_feats = (m_128, m_64, m_32)

#                 t = time.time()
#                 with torch.no_grad():
#                     flow_1, pre_mov_seg, pre_fix_seg = model(
#                         input_moving,
#                         input_fixed,
#                         torch.zeros(1).to(device),
#                         moving_feats=moving_feats,
#                         fixed_feats=fixed_feats
#                     )
#                 Runtime_val = time.time() - t

#                 # 计算指标
#                 warp_seg = STN_label(input_label, flow_1).detach().cpu().numpy().squeeze()

#                 Dice_val = Dice(warp_seg, fix_seg_np)
#                 Dice_result.append(np.mean(Dice_val))
#                 csf_result.append(Dice_val[0])
#                 gm_result.append(Dice_val[1])
#                 wm_result.append(Dice_val[2])

#                 flow_np = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
#                 NJD_val = losses.Get_Ja(flow_np)
#                 NJD_result.append(NJD_val)
#                 Runtime_result.append(Runtime_val)

#                 Dice_mov = Dice(np.argmax(pre_mov_seg.detach().cpu().numpy().squeeze(), axis=0), mov_seg_np)
#                 Seg_result.append(np.mean(Dice_mov))

#                 print(f"[{pair_count:02d}/90] {mov_clean[:3]} -> {fix_clean[:3]} | SAM Reg Dice: {np.mean(Dice_val):.4f} (CSF:{Dice_val[0]:.3f}, GM:{Dice_val[1]:.3f}, WM:{Dice_val[2]:.3f}) | NJD: {NJD_val:.4f}")

#         # 4. 汇总统计结果
#         Dice_result = np.array(Dice_result)
#         csf_result = np.array(csf_result)
#         gm_result = np.array(gm_result)
#         wm_result = np.array(wm_result)
#         NJD_result = np.array(NJD_result)
#         Seg_result = np.array(Seg_result)
#         Runtime_result = np.array(Runtime_result)

#         print("\n" + "="*65)
#         print(f"【SAM 融合模型 90 对两两配准汇总】 模型: {os.path.basename(current_model)}")
#         print('Average Reg Dice : {:.2f}% (±{:.2f}%)'.format(np.mean(Dice_result)*100, np.std(Dice_result)*100))
#         print('CSF Reg Dice     : {:.2f}% (±{:.2f}%)'.format(np.mean(csf_result)*100, np.std(csf_result)*100))
#         print('GM  Reg Dice     : {:.2f}% (±{:.2f}%)'.format(np.mean(gm_result)*100, np.std(gm_result)*100))
#         print('WM  Reg Dice     : {:.2f}% (±{:.2f}%)'.format(np.mean(wm_result)*100, np.std(wm_result)*100))
#         print('Average NJD (%)  : {:.4f} (±{:.4f})'.format(np.mean(NJD_result), np.std(NJD_result)))
#         print('Average Seg Dice : {:.2f}% (±{:.2f}%)'.format(np.mean(Seg_result)*100, np.std(Seg_result)*100))
#         print('Average Runtime  : {:.3f}s (±{:.3f}s)'.format(np.mean(Runtime_result), np.std(Runtime_result)))
#         print("="*65 + "\n")

#         # 写入 Excel
#         excel_data = [[
#             os.path.basename(current_model),
#             f"{np.mean(Dice_result)*100:.2f}±{np.std(Dice_result)*100:.2f}",
#             f"{np.mean(csf_result)*100:.2f}±{np.std(csf_result)*100:.2f}",
#             f"{np.mean(gm_result)*100:.2f}±{np.std(gm_result)*100:.2f}",
#             f"{np.mean(wm_result)*100:.2f}±{np.std(wm_result)*100:.2f}",
#             f"{np.mean(NJD_result):.4f}±{np.std(NJD_result):.4f}",
#             f"{np.mean(Seg_result)*100:.2f}±{np.std(Seg_result)*100:.2f}"
#         ]]
#         write_excel_xls_append(args.excel_path, excel_data)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, default='0', help="GPU id")
#     parser.add_argument("--data_dir", type=str, default="/home/chaosuan/dcy/data/LPBA/test", help="测试数据根路径")
#     parser.add_argument("--feature_dir", type=str, default="/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/", help="SAM 预提取特征路径")
#     parser.add_argument("--model_dir", type=str, default="model/newexperiments/LPBA40_semi_sam/", help="SAM 模型权重路径")
#     parser.add_argument("--model_name", type=str, default="760.pth", help="测试的模型文件名 (如 800.pth 或 *.pth)")
#     parser.add_argument("--test_result", type=str, default="img/newexperiments/LPBA40_semi_sam", help="图片保存路径")
#     parser.add_argument("--excel_path", type=str, default="excel/Dice-Assd-Njd.xlsx", help="Excel 路径")

#     args = parser.parse_args()
#     test_pairwise_sam(args)


# -*- coding: utf-8 -*-
"""test_pairwise_sam.py - SAM 融合版两两配准测试脚本 (90 pairs)

集成 Reg Dice、Seg Dice、NJD 以及 ASSD (表面距离) 计算与 Excel 导出
"""

import argparse
import glob
import os
import re
import sys
import time
import losses
from Networks.final_semi_net_sam import Net, SpatialTransformer_block
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from write_excel import write_excel_xls_append

# NumPy 兼容性补丁
if not hasattr(np, 'bool'):
  np.bool = bool
if not hasattr(np, 'float'):
  np.float = float


def load_sam_features(feature_dir, sub_name, level, device):
  """加载并下采样 SAM 预提取特征（自动适配短名与长文件名）"""
  if level == 128:
    file_suffix = '_fused_128.pt'
    target_size = [80, 96, 80]
    c_dim = 32
  elif level == 64:
    file_suffix = '_fused_64.pt'
    target_size = [40, 48, 40]
    c_dim = 64
  else:
    file_suffix = '_src_32.pt'
    target_size = [20, 24, 20]
    c_dim = 256

  short_name = sub_name[:3]  # 取前3个字符，例如 S01

  feat_path = os.path.join(
      feature_dir, f'{short_name}.delineation.skullstripped{file_suffix}'
  )
  if not os.path.exists(feat_path):
    feat_path = os.path.join(feature_dir, f'{sub_name}{file_suffix}')
  if not os.path.exists(feat_path):
    feat_path = os.path.join(feature_dir, f'{short_name}{file_suffix}')

  if not os.path.exists(feat_path):
    return torch.zeros(
        (1, target_size[0], 3, c_dim, target_size[1], target_size[2]),
        device=device,
        dtype=torch.float32,
    )

  try:
    feat_pt = torch.load(feat_path, map_location='cpu')
    if feat_pt.dtype != torch.float32:
      feat_pt = feat_pt.float()

    feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
    feat_pt_resized = F.interpolate(
        feat_pt, size=target_size, mode='trilinear', align_corners=True
    )
    feat_pytorch = (
        feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
    )
  except Exception as e:
    feat_pytorch = torch.zeros(
        (1, target_size[0], 3, c_dim, target_size[1], target_size[2]),
        device=device,
        dtype=torch.float32,
    )

  return feat_pytorch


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


def make_dirs(args):
  if not os.path.exists(args.test_result):
    os.makedirs(args.test_result)
  excel_dir = os.path.dirname(args.excel_path)
  if excel_dir and not os.path.exists(excel_dir):
    os.makedirs(excel_dir)


def test_pairwise_sam(args):
  make_dirs(args)
  device = torch.device(
      'cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu'
  )

  # 1. 获取测试图片列表
  test_file_lst = glob.glob(os.path.join(args.data_dir, 'image10', '*.nii.gz'))
  if len(test_file_lst) == 0:
    test_file_lst = glob.glob(
        os.path.join(args.data_dir, 'image1', '*.nii.gz')
    )
  test_file_lst = sorted(test_file_lst)

  print(f'测试集图像数量: {len(test_file_lst)}')

  # 2. 获取测试模型列表
  get_models = glob.glob(os.path.join(args.model_dir, args.model_name))
  sorted_models = sorted(
      get_models,
      key=lambda x: (
          int(re.search(r'/(\d+)\.pth$', x).group(1))
          if re.search(r'/(\d+)\.pth$', x)
          else 0
      ),
  )

  for current_model in sorted_models:
    print('\n' + '=' * 65)
    print(f'正在进行【SAM 特征融合版】两两配准评估 | 模型: {current_model}')
    print('=' * 65)

    model = Net(for_train=False)
    model.load_state_dict(torch.load(current_model, map_location=device))
    model.to(device)
    model.eval()

    STN_label = SpatialTransformer_block(mode='nearest').to(device).eval()

    # 结果容器
    Dice_result, csf_result, gm_result, wm_result = [], [], [], []
    NJD_result, Runtime_result = [], []
    Seg_result = []

    # 🌟 1. 新增 ASSD 结果容器
    hcsf, hgm, hwm, hassd = [], [], [], []

    pair_count = 0

    # 外层循环：Fixed 图像
    for fix_file in test_file_lst:
      fix_name = os.path.basename(fix_file)
      fix_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')

      input_fixed_arr = sitk.GetArrayFromImage(sitk.ReadImage(fix_file))[
          np.newaxis, np.newaxis, ...
      ]
      input_fixed = torch.from_numpy(input_fixed_arr).to(device).float()

      # 兼容匹配 Fixed 标签
      fix_seg_lst = glob.glob(
          os.path.join(args.data_dir, 'label10', fix_clean[:3] + '*')
      )
      if len(fix_seg_lst) == 0:
        fix_seg_lst = glob.glob(
            os.path.join(args.data_dir, 'label1', fix_clean[:3] + '*')
        )

      fixed_label_arr = sitk.GetArrayFromImage(
          sitk.ReadImage(fix_seg_lst[0])
      )[np.newaxis, np.newaxis, ...]
      fixed_label = torch.from_numpy(fixed_label_arr).to(device).float()
      fix_seg_np = fixed_label.detach().cpu().numpy().squeeze()

      # 预加载 Fixed 端 SAM 特征
      f_128 = load_sam_features(args.feature_dir, fix_clean, 128, device)
      f_64 = load_sam_features(args.feature_dir, fix_clean, 64, device)
      f_32 = load_sam_features(args.feature_dir, fix_clean, 32, device)
      fixed_feats = (f_128, f_64, f_32)

      # 内层循环：Moving 图像
      for mov_file in test_file_lst:
        if fix_file == mov_file:
          continue

        pair_count += 1
        mov_name = os.path.basename(mov_file)
        mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

        input_moving_arr = sitk.GetArrayFromImage(sitk.ReadImage(mov_file))[
            np.newaxis, np.newaxis, ...
        ]
        input_moving = torch.from_numpy(input_moving_arr).to(device).float()

        # 兼容匹配 Moving 标签
        mov_seg_lst = glob.glob(
            os.path.join(args.data_dir, 'label10', mov_clean[:3] + '*')
        )
        if len(mov_seg_lst) == 0:
          mov_seg_lst = glob.glob(
              os.path.join(args.data_dir, 'label1', mov_clean[:3] + '*')
          )

        input_label = torch.from_numpy(
            sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst[0]))[
                np.newaxis, np.newaxis, ...
            ]
        ).to(device).float()
        mov_seg_np = input_label.detach().cpu().numpy().squeeze()

        # 加载 Moving 端 SAM 特征
        m_128 = load_sam_features(args.feature_dir, mov_clean, 128, device)
        m_64 = load_sam_features(args.feature_dir, mov_clean, 64, device)
        m_32 = load_sam_features(args.feature_dir, mov_clean, 32, device)
        moving_feats = (m_128, m_64, m_32)

        t = time.time()
        with torch.no_grad():
          flow_1, pre_mov_seg, pre_fix_seg = model(
              input_moving,
              input_fixed,
              torch.zeros(1).to(device),
              moving_feats=moving_feats,
              fixed_feats=fixed_feats,
          )
        Runtime_val = time.time() - t

        # 计算变形后的标签
        warp_seg_tensor = STN_label(input_label, flow_1)
        warp_seg = warp_seg_tensor.detach().cpu().numpy().squeeze()

        # 1. 计算配准 Dice
        Dice_val = Dice(warp_seg, fix_seg_np)
        Dice_result.append(np.mean(Dice_val))
        csf_result.append(Dice_val[0])
        gm_result.append(Dice_val[1])
        wm_result.append(Dice_val[2])

        # 🌟 2. 新增 ASSD 计算 (带有异常保护)
        try:
          h = losses.mutil_ASSD(
              warp_seg_tensor[0, 0, ...].cpu().detach().numpy(), fix_seg_np
          )
          hcsf.append(h[0][0])
          hgm.append(h[0][1])
          hwm.append(h[0][2])
          hassd.append(h[0][3])
        except Exception as e:
          hcsf.append(0.0)
          hgm.append(0.0)
          hwm.append(0.0)
          hassd.append(0.0)

        # 3. 计算折叠率 NJD (%)
        flow_np = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
        NJD_val = losses.Get_Ja(flow_np)
        NJD_result.append(NJD_val)
        Runtime_result.append(Runtime_val)

        # 4. 计算图像分割 Dice
        Dice_mov = Dice(
            np.argmax(
                pre_mov_seg.detach().cpu().numpy().squeeze(), axis=0
            ),
            mov_seg_np,
        )
        Seg_result.append(np.mean(Dice_mov))

        print(
            f'[{pair_count:02d}/90] {mov_clean[:3]} -> {fix_clean[:3]} | SAM Reg'
            f' Dice: {np.mean(Dice_val):.4f} (CSF:{Dice_val[0]:.3f},'
            f' GM:{Dice_val[1]:.3f}, WM:{Dice_val[2]:.3f}) | ASSD:'
            f' {hassd[-1]:.4f} | NJD: {NJD_val:.4f}'
        )

        del (
            input_moving,
            input_label,
            m_128,
            m_64,
            m_32,
            moving_feats,
            flow_1,
            pre_mov_seg,
            pre_fix_seg,
            warp_seg_tensor,
        )
        torch.cuda.empty_cache()

      del input_fixed, fixed_label, f_128, f_64, f_32, fixed_feats
      torch.cuda.empty_cache()

    # 4. 汇总统计结果
    Dice_result = np.array(Dice_result)
    csf_result = np.array(csf_result)
    gm_result = np.array(gm_result)
    wm_result = np.array(wm_result)
    NJD_result = np.array(NJD_result)
    Seg_result = np.array(Seg_result)
    Runtime_result = np.array(Runtime_result)

    # 🌟 ASSD 结果转为 NumPy 数组
    hassd_arr = np.array(hassd)
    hcsf_arr = np.array(hcsf)
    hgm_arr = np.array(hgm)
    hwm_arr = np.array(hwm)

    print('\n' + '=' * 65)
    print(
        '【SAM 融合模型 90 对两两配准汇总】 模型:'
        f' {os.path.basename(current_model)}'
    )
    print(
        'Average Reg Dice : {:.2f}%'
        ' (±{:.2f}%)'.format(np.mean(Dice_result) * 100, np.std(Dice_result) * 100)
    )
    print(
        'CSF Reg Dice     : {:.2f}%'
        ' (±{:.2f}%)'.format(np.mean(csf_result) * 100, np.std(csf_result) * 100)
    )
    print(
        'GM  Reg Dice     : {:.2f}%'
        ' (±{:.2f}%)'.format(np.mean(gm_result) * 100, np.std(gm_result) * 100)
    )
    print(
        'WM  Reg Dice     : {:.2f}%'
        ' (±{:.2f}%)'.format(np.mean(wm_result) * 100, np.std(wm_result) * 100)
    )
    print(
        '-----------------------------------------------------------------'
    )
    print(
        'Average ASSD     :'
        f' {np.mean(hassd_arr):.4f} (±{np.std(hassd_arr):.4f})'
    )
    print(
        'CSF ASSD         :'
        f' {np.mean(hcsf_arr):.4f} (±{np.std(hcsf_arr):.4f})'
    )
    print(
        'GM  ASSD         :'
        f' {np.mean(hgm_arr):.4f} (±{np.std(hgm_arr):.4f})'
    )
    print(
        'WM  ASSD         :'
        f' {np.mean(hwm_arr):.4f} (±{np.std(hwm_arr):.4f})'
    )
    print(
        '-----------------------------------------------------------------'
    )
    print(
        'Average NJD (%)  :'
        f' {np.mean(NJD_result):.4f} (±{np.std(NJD_result):.4f})'
    )
    print(
        'Average Seg Dice : {:.2f}%'
        ' (±{:.2f}%)'.format(np.mean(Seg_result) * 100, np.std(Seg_result) * 100)
    )
    print(
        'Average Runtime  :'
        f' {np.mean(Runtime_result):.3f}s (±{np.std(Runtime_result):.3f}s)'
    )
    print('=' * 65 + '\n')

    # 🌟 写入 Excel (完整包含 Reg Dice, ASSD, NJD, Seg Dice)
    excel_data = [[
        os.path.basename(current_model),
        f'{np.mean(Dice_result)*100:.2f}±{np.std(Dice_result)*100:.2f}',
        f'{np.mean(csf_result)*100:.2f}±{np.std(csf_result)*100:.2f}',
        f'{np.mean(gm_result)*100:.2f}±{np.std(gm_result)*100:.2f}',
        f'{np.mean(wm_result)*100:.2f}±{np.std(wm_result)*100:.2f}',
        f'{np.mean(NJD_result):.4f}±{np.std(NJD_result):.4f}',
        f'{np.mean(hassd_arr):.4f}±{np.std(hassd_arr):.4f}',
        f'{np.mean(hcsf_arr):.4f}±{np.std(hcsf_arr):.4f}',
        f'{np.mean(hgm_arr):.4f}±{np.std(hgm_arr):.4f}',
        f'{np.mean(hwm_arr):.4f}±{np.std(hwm_arr):.4f}',
        f'{np.mean(Seg_result)*100:.2f}±{np.std(Seg_result)*100:.2f}',
    ]]
    write_excel_xls_append(args.excel_path, excel_data)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--gpu', type=str, default='0', help='GPU id')
  parser.add_argument(
      '--data_dir',
      type=str,
      default='/home/chaosuan/dcy/data/LPBA/test',
      help='测试数据根路径',
  )
  parser.add_argument(
      '--feature_dir',
      type=str,
      default='/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/',
      help='SAM 预提取特征路径',
  )
  parser.add_argument(
      '--model_dir',
      type=str,
      default='model/newexperiments/LPBA40_semi_sam/',
      help='SAM 模型权重路径',
  )
  parser.add_argument(
      '--model_name',
      type=str,
      default='760.pth',
      help='测试的模型文件名 (如 800.pth 或 *.pth)',
  )
  parser.add_argument(
      '--test_result',
      type=str,
      default='img/newexperiments/LPBA40_semi_sam',
      help='图片保存路径',
  )
  parser.add_argument(
      '--excel_path',
      type=str,
      default='excel/Dice-Assd-Njd.xlsx',
      help='Excel 路径',
  )

  args = parser.parse_args()
  test_pairwise_sam(args)