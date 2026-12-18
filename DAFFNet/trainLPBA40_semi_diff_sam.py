import argparse
import glob
import os
import sys
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import torch.utils.data as Data
from torch.optim import Adam

# 引入自定包与 SAM 模型
from generators import DatasetLPBA_seg
import losses
from Networks.final_semi_net_sam import Net


def load_sam_features(feature_dir, sub_name, level, device):
  """加载并下采样 SAM 预提取特征"""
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


def make_dirs(args):
  if not os.path.exists(args.model_dir):
    os.makedirs(args.model_dir)
  if not os.path.exists(args.Log_dir):
    os.makedirs(args.Log_dir)


def train(args):
  make_dirs(args)
  device = torch.device(
      'cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu'
  )

  log_name = 'LPBA40-semi_5dice_sam'
  print('log_name: ', log_name)
  f = open(os.path.join(args.Log_dir, log_name + '.txt'), 'a')

  # 实例化 SAM 特征融合版 final_semi_net
  model = Net(for_train=True, use_checkpoint=True).to(device)
  model.train()

  opt = Adam(model.parameters(), lr=args.lr)
  DICELOSS = losses.FocalDice().loss

  train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
  DS = DatasetLPBA_seg(files=train_files)
  print('Number of training images: ', len(DS))
  DL = Data.DataLoader(
      DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True
  )

  for i in range(1, args.epoch + 1):
    for data in DL:
      gray, seg, name = data

      input_moving = gray[0:1].to(device).float()
      input_mov_seg = seg[0:1].to(device).float()

      input_fixed = gray[1:2].to(device).float()
      input_fix_seg = seg[1:2].to(device).float()

      # 动态提取名字并加载 SAM 特征
      mov_clean = (
          os.path.basename(name[0]).replace('.nii.gz', '').replace('.nii', '')
      )
      fix_clean = (
          os.path.basename(name[1]).replace('.nii.gz', '').replace('.nii', '')
      )

      m_128 = load_sam_features(args.feature_dir, mov_clean, 128, device)
      m_64 = load_sam_features(args.feature_dir, mov_clean, 64, device)
      m_32 = load_sam_features(args.feature_dir, mov_clean, 32, device)
      moving_feats = (m_128, m_64, m_32)

      f_128 = load_sam_features(args.feature_dir, fix_clean, 128, device)
      f_64 = load_sam_features(args.feature_dir, fix_clean, 64, device)
      f_32 = load_sam_features(args.feature_dir, fix_clean, 32, device)
      fixed_feats = (f_128, f_64, f_32)

      # 传入图片、Mask 及 SAM 特征进行前向计算
      (
          flow_1,
          warped1,
          warped_mov_seg,
          warpeed_pre_mov_seg,
          pre_mov_seg,
          pre_fix_seg,
      ) = model(
          input_moving,
          input_fixed,
          input_mov_seg,
          moving_feats=moving_feats,
          fixed_feats=fixed_feats,
      )

      # 严格对齐您原代码里的 Loss 计算方式
      sim_loss1 = losses.ncc_loss(warped1, input_fixed)
      grad_loss1 = losses.gradient_loss(flow_1)
      NJ_loss1 = losses.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1))

      dice1 = DICELOSS(input_mov_seg, pre_mov_seg)
      dice2 = DICELOSS(input_fix_seg, pre_fix_seg)

      dice3 = DICELOSS(input_fix_seg, warped_mov_seg)
      dice4 = DICELOSS(input_fix_seg, warpeed_pre_mov_seg)
      dice5 = DICELOSS(pre_fix_seg, warpeed_pre_mov_seg)

      dice_f = dice1 + dice2
      dice_r = dice3 + dice4 + dice5

      
      loss = sim_loss1 + grad_loss1 + 0.00001 * NJ_loss1 + 0.5 * dice_f + dice_r

      print(
          'i: %d name: %s loss: %f sim: %f L2: %f  dice: %f   njd: %f '
          % (
              i,
              str(name),
              loss.item(),
              sim_loss1.item(),
              grad_loss1.item(),
              dice_r.item(),
              NJ_loss1.item(),
          ),
          flush=True,
      )
      print(
          '%d, %s, %f, %f, %f,%f,%f'
          % (
              i,
              str(name),
              loss.item(),
              sim_loss1.item(),
              grad_loss1.item(),
              dice_r.item(),
              NJ_loss1.item(),
          ),
          file=f,
      )

      opt.zero_grad()
      loss.backward()
      opt.step()

    if i % 10 == 0:
      save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
      torch.save(model.state_dict(), save_file_name)

  f.close()


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument(
      '--gpu', type=str, help='gpu id', dest='gpu', default='0'
  )
  parser.add_argument(
      '--lr', type=float, help='learning rate', dest='lr', default=1e-4
  )
  parser.add_argument(
      '--epoch',
      type=int,
      help='number of iterations',
      dest='epoch',
      default=800,
  )
  parser.add_argument(
      '--batch_size', type=int, help='batch_size', dest='batch_size', default=2
  )
  parser.add_argument(
      '--alpha',
      type=float,
      help='regularization parameter',
      dest='alpha',
      default=1.0,
  )
  parser.add_argument(
      '--train_dir',
      type=str,
      help='data folder with training vols',
      dest='train_dir',
      default='/home/chaosuan/dcy/data/LPBA/',
  )
  parser.add_argument(
      '--model_dir',
      type=str,
      help='data folder with training vols',
      dest='model_dir',
      default='model/newexperiments/LPBA40_semi_sam',
  )
  parser.add_argument(
      '--Log_dir',
      type=str,
      help='data folder with training vols',
      dest='Log_dir',
      default='logs/newexperiments/LPBA40_semi_sam',
  )
  parser.add_argument(
      '--feature_dir',
      type=str,
      dest='feature_dir',
      default='/home/chaosuan/dcy/data/LPBA/LPBA_Inference_Result3/',
      help='pre-extracted SAM features folder',
  )

  args = parser.parse_args()
  train(args)