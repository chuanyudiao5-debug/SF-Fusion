# python imports
import argparse
import glob
import os
import re
import sys
import time
import warnings

# external imports
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

# internal imports
import losses
from Networks.final_semi_autocontext_sam import Net, SpatialTransformer_block
from write_excel import write_excel_xls_append

# NumPy 兼容补丁
if not hasattr(np, 'bool'):
  np.bool = bool
if not hasattr(np, 'float'):
  np.float = float


# =====================================================================
# 大模型特征加载与插值对齐
# =====================================================================
def load_sam_features(feature_dir, sub_name, level, device):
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

  try:
    feat_pt = torch.load(
        os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu'
    ).float()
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


def Dice(vol1, vol2, labels=[1, 2, 3]):
  dicem = np.zeros(len(labels))
  for idx, lab in enumerate(labels):
    vol1l = vol1 == lab
    vol2l = vol2 == lab
    top = 2 * np.sum(np.logical_and(vol1l, vol2l))
    bottom = np.sum(vol1l) + np.sum(vol2l)
    bottom = np.maximum(bottom, np.finfo(float).eps)
    dicem[idx] = top / bottom
  return dicem


def make_dirs(test_result_dir):
  if not os.path.exists(test_result_dir):
    os.makedirs(test_result_dir)
  os.makedirs('excel', exist_ok=True)


def test(get_models, args):
  make_dirs(args.test_result)
  device = torch.device(
      'cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu'
  )

  test_file_lst = glob.glob(
      os.path.join(args.data_dir, 'test/image10', '*.nii.gz')
  )
  if len(test_file_lst) == 0:
    test_file_lst = glob.glob(
        os.path.join(args.data_dir, 'test/image1', '*.nii.gz')
    )
  test_file_lst = sorted(test_file_lst)
  print('The number of test data: ', len(test_file_lst))

  sorted_models = sorted(
      get_models,
      key=lambda x: (
          int(re.search(r'(\d+)\.pth$', x).group(1))
          if re.search(r'(\d+)\.pth$', x)
          else 0
      ),
  )

  for current_model in sorted_models:
    model_basename = os.path.basename(current_model)
    print('\n' + '=' * 60)
    print('Testing Model Checkpoint: ', current_model)
    print('=' * 60)

    # 准备模型
    model = Net(for_train=False)
    model.load_state_dict(torch.load(current_model, map_location=device))
    model.to(device)
    model.eval()

    STN_label = SpatialTransformer_block(mode='nearest').to(device)
    STN_label.eval()

    Dice_result, csf_result, gm_result, wm_result = [], [], [], []
    NJD_result, Runtime_result = [], []
    hcsf, hgm, hwm, hassd = [], [], [], []

    # 90 对交叉评估
    for file_i in test_file_lst:
      fix_name = os.path.basename(file_i)
      fix_clean = fix_name.replace('.nii.gz', '').replace('.nii', '')

      fix_img = torch.from_numpy(
          sitk.GetArrayFromImage(sitk.ReadImage(file_i))[
              np.newaxis, np.newaxis, ...
          ]
      ).to(device).float()

      fix_seg_lst = glob.glob(
          os.path.join(args.data_dir, 'test/label10', fix_name[:3] + '*')
      )
      if len(fix_seg_lst) == 0:
        fix_seg_lst = glob.glob(
            os.path.join(args.data_dir, 'test/label1', fix_name[:3] + '*')
        )
      fix_seg = torch.from_numpy(
          sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst[0]))[
              np.newaxis, np.newaxis, ...
          ]
      ).to(device).float()

      # 加载 Fixed SAM 特征
      f_128 = load_sam_features(args.feature_dir, fix_clean, 128, device)
      f_64 = load_sam_features(args.feature_dir, fix_clean, 64, device)
      f_32 = load_sam_features(args.feature_dir, fix_clean, 32, device)
      fixed_feats = (f_128, f_64, f_32)

      for file_j in test_file_lst:
        if file_i != file_j:
          mov_name = os.path.basename(file_j)
          mov_clean = mov_name.replace('.nii.gz', '').replace('.nii', '')

          mov_img = torch.from_numpy(
              sitk.GetArrayFromImage(sitk.ReadImage(file_j))[
                  np.newaxis, np.newaxis, ...
              ]
          ).to(device).float()

          mov_seg_lst = glob.glob(
              os.path.join(args.data_dir, 'test/label10', mov_name[:3] + '*')
          )
          if len(mov_seg_lst) == 0:
            mov_seg_lst = glob.glob(
                os.path.join(args.data_dir, 'test/label1', mov_name[:3] + '*')
            )
          mov_seg = torch.from_numpy(
              sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst[0]))[
                  np.newaxis, np.newaxis, ...
              ]
          ).to(device).float()

          # 加载 Moving SAM 特征
          m_128 = load_sam_features(args.feature_dir, mov_clean, 128, device)
          m_64 = load_sam_features(args.feature_dir, mov_clean, 64, device)
          m_32 = load_sam_features(args.feature_dir, mov_clean, 32, device)
          moving_feats = (m_128, m_64, m_32)

          t = time.time()
          with torch.no_grad():
            flow_1, pre_mov_seg, pre_fix_seg = model(
                mov_img,
                fix_img,
                torch.zeros((1), device=device),
                moving_feats=moving_feats,
                fixed_feats=fixed_feats,
            )
          Runtime_val = time.time() - t

          warp_seg1 = STN_label(mov_seg, flow_1)
          warp_seg = warp_seg1.detach().cpu().numpy().squeeze()
          fix_label_np = fix_seg.detach().cpu().numpy().squeeze()

          # 计算 Dice
          Dice_val = Dice(warp_seg, fix_label_np, labels=[1, 2, 3])
          Dice_pct = Dice_val * 100

          Dice_result.append(Dice_pct)
          csf_result.append(Dice_pct[0])
          gm_result.append(Dice_pct[1])
          wm_result.append(Dice_pct[2])

          # 计算 ASSD
          try:
            h = losses.mutil_ASSD(warp_seg1[0, 0, ...].cpu().numpy(), fix_label_np)
            hcsf.append(h[0][0])
            hgm.append(h[0][1])
            hwm.append(h[0][2])
            hassd.append(h[0][3])
          except Exception:
            hcsf.append(0.0)
            hgm.append(0.0)
            hwm.append(0.0)
            hassd.append(0.0)

          # 计算 NJD
          flow_np = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
          NJD_val = losses.Get_Ja(flow_np)
          NJD_result.append(NJD_val)
          Runtime_result.append(Runtime_val)

          print(
              f'Fix: {fix_clean} <- Mov: {mov_clean} | Dice:'
              f' {np.mean(Dice_pct):.2f}% | NJD: {NJD_val:.4f}%'
          )

          del (
              mov_img,
              mov_seg,
              m_128,
              m_64,
              m_32,
              moving_feats,
              flow_1,
              warp_seg1,
          )
          torch.cuda.empty_cache()

      del fix_img, fix_seg, f_128, f_64, f_32, fixed_feats
      torch.cuda.empty_cache()

    # 汇总导出到 Excel
    Dice_arr = np.array(Dice_result)
    mean_dice_overall = np.mean(Dice_arr)
    std_dice_overall = np.std(Dice_arr)

    csf_arr, gm_arr, wm_arr = (
        np.array(csf_result),
        np.array(gm_result),
        np.array(wm_result),
    )
    njd_arr, rt_arr, assd_arr = (
        np.array(NJD_result),
        np.array(Runtime_result),
        np.array(hassd),
    )

    print('\n' + '=' * 20 + f' [{model_basename}] 90对配对测试成绩 ' + '=' * 20)
    print('Average Dice : {:.2f}% ± {:.2f}%'.format(mean_dice_overall, std_dice_overall))
    print('CSF Dice     : {:.2f}% ± {:.2f}%'.format(np.mean(csf_arr), np.std(csf_arr)))
    print('GM  Dice     : {:.2f}% ± {:.2f}%'.format(np.mean(gm_arr), np.std(gm_arr)))
    print('WM  Dice     : {:.2f}% ± {:.2f}%'.format(np.mean(wm_arr), np.std(wm_arr)))
    print('Average ASSD : {:.4f} ± {:.4f}'.format(np.mean(assd_arr), np.std(assd_arr)))
    print('Average NJD  : {:.4f}% ± {:.4f}%'.format(np.mean(njd_arr), np.std(njd_arr)))
    print('=' * 70 + '\n')

    b = [[
        model_basename,
        mean_dice_overall,
        std_dice_overall,
        np.mean(csf_arr),
        np.std(csf_arr),
        np.mean(gm_arr),
        np.std(gm_arr),
        np.mean(wm_arr),
        np.std(wm_arr),
        np.mean(njd_arr),
        np.std(njd_arr),
        np.mean(assd_arr),
        np.std(assd_arr),
        np.mean(np.array(hcsf)),
        np.std(np.array(hcsf)),
        np.mean(np.array(hgm)),
        np.std(np.array(hgm)),
        np.mean(np.array(hwm)),
        np.std(np.array(hwm)),
    ]]
    write_excel_xls_append('excel/majorreview_sam.xlsx', b)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument(
      '--gpu', type=str, help='gpu id', dest='gpu', default='0'
  )
  parser.add_argument(
      '--model_dir',
      type=str,
      dest='model_dir',
      default='model/LPBA40_auto_context_sam/',
      help='model folder',
  )
  parser.add_argument(
      '--checkpoint',
      type=str,
      dest='checkpoint',
      default='760.pth',
      help='checkpoint filename',
  )
  parser.add_argument(
      '--data_dir',
      type=str,
      dest='data_dir',
      default='/home/chaosuan/dcy/data/LPBA/',
      help='data folder',
  )
  parser.add_argument(
      '--feature_dir',
      type=str,
      dest='feature_dir',
      default='/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/',
      help='pre-extracted SAM features folder',
  )
  parser.add_argument(
      '--test_result',
      type=str,
      dest='test_result',
      default='img/LPBA40_semi_sam',
  )

  args = parser.parse_args()

  get_models = glob.glob(os.path.join(args.model_dir, args.checkpoint))
  if len(get_models) == 0:
    print(
        f'❌ 找不到对应的权重文件:'
        f' {os.path.join(args.model_dir, args.checkpoint)}'
    )
  else:
    test(get_models, args)