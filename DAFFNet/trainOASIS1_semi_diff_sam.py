# import argparse
# import glob
# import os
# import sys
# import numpy as np
# import SimpleITK as sitk
# import torch
# import torch.nn.functional as F
# import torch.utils.data as Data
# from torch.optim import Adam
# from torch.utils.tensorboard import SummaryWriter

# # 引入自定义模块
# from generators import DatasetLPBA_seg
# import losses
# from Networks.final_semi_net_sam import Net


# def load_sam_features(feature_dir, sub_name, level, device):
#     """
#     加载并下采样 SAM 预提取特征 (保持 CPU 加载，防止显存峰值溢出)
#     """
#     if level == 128:
#         file_suffix = '_fused_128.pt'
#         target_size = [80, 96, 80]    # Scale 1/2
#         c_dim = 32
#     elif level == 64:
#         file_suffix = '_fused_64.pt'
#         target_size = [40, 48, 40]    # Scale 1/4
#         c_dim = 64
#     else:
#         file_suffix = '_src_32.pt'
#         target_size = [20, 24, 20]    # Scale 1/8
#         c_dim = 256

#     try:
#         feat_path = os.path.join(feature_dir, sub_name + file_suffix)
#         feat_pt = torch.load(feat_path, map_location='cpu').float()
        
#         # 维度变换: [D, S, C, H, W] -> [S, C, D, H, W]
#         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
#         # 三维线性插值
#         feat_pt_resized = F.interpolate(
#             feat_pt, size=target_size, mode='trilinear', align_corners=True
#         )
        
#         # 还原维度布局并送入 GPU
#         feat_pytorch = (
#             feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
#         )
#     except Exception as e:
#         print(f"⚠️ 警告: 加载特征文件 {sub_name}{file_suffix} 失败 ({e})，自动填充全零矩阵！")
#         feat_pytorch = torch.zeros(
#             (1, target_size[0], 3, c_dim, target_size[1], target_size[2]),
#             device=device,
#             dtype=torch.float32,
#         )

#     return feat_pytorch


# def make_dirs(args):
#     os.makedirs(args.model_dir, exist_ok=True)
#     os.makedirs(args.Log_dir, exist_ok=True)


# def train(args):
#     make_dirs(args)
#     writer = SummaryWriter(args.Log_dir)
    
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

#     log_name = 'OASIS1-DAFFNet_SAM_Semi'
#     print("Log Name:", log_name)
#     f = open(os.path.join(args.Log_dir, log_name + '.txt'), 'a')

#     # 实例化网络模型
#     model = Net(for_train=True, use_checkpoint=True).to(device)
#     model.train()

#     opt = Adam(model.parameters(), lr=args.lr)
#     DICELOSS = losses.FocalDice().loss

#     # 读取 OASIS-1 训练图像（支持 .nii.gz 及 .nii）
#     train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
#     if len(train_files) == 0:
#         train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii'))

#     DS = DatasetLPBA_seg(files=train_files)
#     print('Number of OASIS1 training images: ', len(DS))
#     DL = Data.DataLoader(
#         DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True
#     )

#     last_loss = 0.0
#     last_sim = 0.0
#     last_grad = 0.0
#     last_dice_r = 0.0
#     last_njd = 0.0

#     for i in range(1, args.epoch + 1):
#         for data in DL:
#             gray, seg, name = data

#             input_moving = gray[0:1].to(device).float()
#             input_mov_seg = seg[0:1].to(device).float()

#             input_fixed = gray[1:2].to(device).float()
#             input_fix_seg = seg[1:2].to(device).float()

#             # 提取干净的主体文件名
#             mov_clean = os.path.basename(name[0]).replace('.nii.gz', '').replace('.nii', '')
#             fix_clean = os.path.basename(name[1]).replace('.nii.gz', '').replace('.nii', '')

#             # 加载 Moving 图像的多尺度 SAM 特征
#             m_128 = load_sam_features(args.feature_dir, mov_clean, 128, device)
#             m_64  = load_sam_features(args.feature_dir, mov_clean, 64, device)
#             m_32  = load_sam_features(args.feature_dir, mov_clean, 32, device)
#             moving_feats = (m_128, m_64, m_32)

#             # 加载 Fixed 图像的多尺度 SAM 特征
#             f_128 = load_sam_features(args.feature_dir, fix_clean, 128, device)
#             f_64  = load_sam_features(args.feature_dir, fix_clean, 64, device)
#             f_32  = load_sam_features(args.feature_dir, fix_clean, 32, device)
#             fixed_feats = (f_128, f_64, f_32)

#             # 前向计算
#             (
#                 flow_1,
#                 warped1,
#                 warped_mov_seg,
#                 warpeed_pre_mov_seg,
#                 pre_mov_seg,
#                 pre_fix_seg,
#             ) = model(
#                 input_moving,
#                 input_fixed,
#                 input_mov_seg,
#                 moving_feats=moving_feats,
#                 fixed_feats=fixed_feats,
#             )

#             # Loss 计算 (完全对齐论文公式 Eq.11: L_total = L_sim + L_smooth + λ0*L_njd + λ1*L_seg + λ2*L_fuse)
#             sim_loss1  = losses.ncc_loss(warped1, input_fixed)
#             grad_loss1 = losses.gradient_loss(flow_1)
#             NJ_loss1   = losses.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1))

#             dice1 = DICELOSS(input_mov_seg, pre_mov_seg)
#             dice2 = DICELOSS(input_fix_seg, pre_fix_seg)

#             dice3 = DICELOSS(input_fix_seg, warped_mov_seg)
#             dice4 = DICELOSS(input_fix_seg, warpeed_pre_mov_seg)
#             dice5 = DICELOSS(pre_fix_seg, warpeed_pre_mov_seg)

#             dice_f = dice1 + dice2
#             dice_r = dice3 + dice4 + dice5

#             # 权重设置：λ0 = 0.00001 (1e-5), λ1 = 0.5, λ2 = 1.0
#             loss = sim_loss1 + grad_loss1 + 0.00001 * NJ_loss1 + 0.5 * dice_f + dice_r

#             last_loss   = loss.item()
#             last_sim    = sim_loss1.item()
#             last_grad   = grad_loss1.item()
#             last_dice_r = dice_r.item()
#             last_njd    = NJ_loss1.item()

#             print(
#                 f"i: {i} name: {str(name)} loss: {last_loss:.6f} sim: {last_sim:.6f} "
#                 f"grad: {last_grad:.6f} dice_r: {last_dice_r:.6f} njd: {last_njd:.6f}",
#                 flush=True,
#             )
#             print(
#                 f"{i}, {str(name)}, {last_loss:.6f}, {last_sim:.6f}, {last_grad:.6f}, {last_dice_r:.6f}, {last_njd:.6f}",
#                 file=f,
#             )

#             opt.zero_grad()
#             loss.backward()
#             opt.step()

#             # 及时显式释放局部张量显存，防止显存碎片化与溢出
#             del input_moving, input_mov_seg, input_fixed, input_fix_seg, flow_1, warped1
#             del warped_mov_seg, warpeed_pre_mov_seg, pre_mov_seg, pre_fix_seg
#             del m_128, m_64, m_32, f_128, f_64, f_32, moving_feats, fixed_feats
#             del loss, sim_loss1, grad_loss1, NJ_loss1, dice1, dice2, dice3, dice4, dice5, dice_f, dice_r

#         # 每 10 轮保存一次权重并记录 Tensorboard
#         if i % 10 == 0:
#             writer.add_scalar("Loss/total", last_loss, i)
#             writer.add_scalar("Loss/sim", last_sim, i)
#             writer.add_scalar("Loss/grad", last_grad, i)
#             writer.add_scalar("Loss/dice_r", last_dice_r, i)

#             save_file_name = os.path.join(args.model_dir, f'{i}.pth')
#             torch.save(model.state_dict(), save_file_name)
            
#             torch.cuda.empty_cache()

#     f.close()
#     writer.close()


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description="Train DAFF-Net / Semi-SAM on OASIS-1")

#     # GPU 与基础超参数
#     parser.add_argument('--gpu', type=str, dest='gpu', default='0', help='GPU ID')
#     parser.add_argument('--lr', type=float, dest='lr', default=1e-4, help='Learning rate')
    
#     # 🌟 对齐论文 OASIS-1 参数：epoch=300, batch_size=1
#     parser.add_argument('--epoch', type=int, dest='epoch', default=300, help='Total training epochs for OASIS1')
#     parser.add_argument('--batch_size', type=int, dest='batch_size', default=2, help='Batch size')
#     parser.add_argument('--alpha', type=float, dest='alpha', default=1.0, help='Regularization parameter')

#     # 🌟 自动填入你提供的 OASIS-1 真实绝对路径
#     parser.add_argument(
#         '--train_dir',
#         type=str,
#         dest='train_dir',
#         default='/home/chaosuan/dcy/data/OASIS1/',
#         help='OASIS1 data base directory containing train and train_seg folders',
#     )
#     parser.add_argument(
#         '--feature_dir',
#         type=str,
#         dest='feature_dir',
#         default='/home/chaosuan/dcy/data/OASIS1/OASIS1_Inference_Results/',
#         help='Pre-extracted SAM features folder for OASIS1',
#     )
#     parser.add_argument(
#         '--model_dir',
#         type=str,
#         dest='model_dir',
#         default='model/OASIS1_semi_sam/',
#         help='Directory to save model checkpoints',
#     )
#     parser.add_argument(
#         '--Log_dir',
#         type=str,
#         dest='Log_dir',
#         default='logs/OASIS1_semi_sam/',
#         help='Directory to save log files and tensorboard',
#     )

#     args = parser.parse_args()
#     train(args)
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
from torch.utils.tensorboard import SummaryWriter

# 🌟 引入针对 OASIS1 的 Dataset
from generators import DatasetOASIS1_seg
import losses
from Networks.final_semi_net_sam import Net


def load_sam_features(feature_dir, sub_name, level, device):
  """加载并下采样 SAM 预提取特征 (保持 CPU 加载，防止显存峰值溢出)"""
  if level == 128:
    file_suffix = '_fused_128.pt'
    target_size = [80, 96, 80]  # Scale 1/2
    c_dim = 32
  elif level == 64:
    file_suffix = '_fused_64.pt'
    target_size = [40, 48, 40]  # Scale 1/4
    c_dim = 64
  else:
    file_suffix = '_src_32.pt'
    target_size = [20, 24, 20]  # Scale 1/8
    c_dim = 256

  try:
    feat_path = os.path.join(feature_dir, sub_name + file_suffix)
    feat_pt = torch.load(feat_path, map_location='cpu').float()

    # 维度变换: [D, S, C, H, W] -> [S, C, D, H, W]
    feat_pt = feat_pt.permute(1, 2, 0, 3, 4)

    # 三维线性插值
    feat_pt_resized = F.interpolate(
        feat_pt, size=target_size, mode='trilinear', align_corners=True
    )

    # 还原维度布局并送入 GPU
    feat_pytorch = (
        feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
    )
  except Exception as e:
    print(
        f'⚠️ 警告: 加载特征文件 {sub_name}{file_suffix} 失败 ({e})，自动填充全零矩阵！'
    )
    feat_pytorch = torch.zeros(
        (1, target_size[0], 3, c_dim, target_size[1], target_size[2]),
        device=device,
        dtype=torch.float32,
    )

  return feat_pytorch


def make_dirs(args):
  os.makedirs(args.model_dir, exist_ok=True)
  os.makedirs(args.Log_dir, exist_ok=True)


def train(args):
  make_dirs(args)
  writer = SummaryWriter(args.Log_dir)

  device = torch.device(
      'cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu'
  )

  log_name = 'OASIS1-DAFFNet_SAM_Semi'
  print('Log Name:', log_name)
  f = open(os.path.join(args.Log_dir, log_name + '.txt'), 'a')

  # 实例化网络模型
  model = Net(for_train=True, use_checkpoint=True).to(device)
  model.train()

  opt = Adam(model.parameters(), lr=args.lr)
  DICELOSS = losses.FocalDice().loss

  # 读取 OASIS-1 训练集图像
  train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
  print('Number of OASIS1 training images: ', len(train_files))

  # 🌟 使用修改后的 DatasetOASIS1_seg
  DS = DatasetOASIS1_seg(files=train_files)
  DL = Data.DataLoader(
      DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True
  )

  last_loss = 0.0
  last_sim = 0.0
  last_grad = 0.0
  last_dice_r = 0.0
  last_njd = 0.0

  for i in range(1, args.epoch + 1):
    for data in DL:
      gray, seg, name = data

      input_moving = gray[0:1].to(device).float()
      input_mov_seg = seg[0:1].to(device).float()

      input_fixed = gray[1:2].to(device).float()
      input_fix_seg = seg[1:2].to(device).float()

      # 提取干净的主体文件名用于读取 SAM 特征
      mov_clean = (
          os.path.basename(name[0]).replace('.nii.gz', '').replace('.nii', '')
      )
      fix_clean = (
          os.path.basename(name[1]).replace('.nii.gz', '').replace('.nii', '')
      )

      # 加载 Moving 图像的多尺度 SAM 特征
      m_128 = load_sam_features(args.feature_dir, mov_clean, 128, device)
      m_64 = load_sam_features(args.feature_dir, mov_clean, 64, device)
      m_32 = load_sam_features(args.feature_dir, mov_clean, 32, device)
      moving_feats = (m_128, m_64, m_32)

      # 加载 Fixed 图像的多尺度 SAM 特征
      f_128 = load_sam_features(args.feature_dir, fix_clean, 128, device)
      f_64 = load_sam_features(args.feature_dir, fix_clean, 64, device)
      f_32 = load_sam_features(args.feature_dir, fix_clean, 32, device)
      fixed_feats = (f_128, f_64, f_32)

      # 前向计算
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

      # 损失函数严格按论文设定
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

      # Eq. 11 权重: λ0 = 1e-5, λ1 = 0.5, λ2 = 1.0
      loss = sim_loss1 + grad_loss1 + 0.00001 * NJ_loss1 + 0.5 * dice_f + dice_r

      last_loss = loss.item()
      last_sim = sim_loss1.item()
      last_grad = grad_loss1.item()
      last_dice_r = dice_r.item()
      last_njd = NJ_loss1.item()

      print(
          f'i: {i} name: {str(name)} loss: {last_loss:.6f} sim: {last_sim:.6f} '
          f'grad: {last_grad:.6f} dice_r: {last_dice_r:.6f} njd: {last_njd:.6f}',
          flush=True,
      )
      print(
          f'{i}, {str(name)}, {last_loss:.6f}, {last_sim:.6f},'
          f' {last_grad:.6f}, {last_dice_r:.6f}, {last_njd:.6f}',
          file=f,
      )

      opt.zero_grad()
      loss.backward()
      opt.step()

      # 释放中间变量显存
      del (
          input_moving,
          input_mov_seg,
          input_fixed,
          input_fix_seg,
          flow_1,
          warped1,
      )
      del warped_mov_seg, warpeed_pre_mov_seg, pre_mov_seg, pre_fix_seg
      del m_128, m_64, m_32, f_128, f_64, f_32, moving_feats, fixed_feats
      del (
          loss,
          sim_loss1,
          grad_loss1,
          NJ_loss1,
          dice1,
          dice2,
          dice3,
          dice4,
          dice5,
          dice_f,
          dice_r,
      )

    # 每 10 轮保存一次权重
    if i % 10 == 0:
      writer.add_scalar('Loss/total', last_loss, i)
      writer.add_scalar('Loss/sim', last_sim, i)
      writer.add_scalar('Loss/grad', last_grad, i)
      writer.add_scalar('Loss/dice_r', last_dice_r, i)

      save_file_name = os.path.join(args.model_dir, f'{i}.pth')
      torch.save(model.state_dict(), save_file_name)
      torch.cuda.empty_cache()

  f.close()
  writer.close()


if __name__ == '__main__':
  parser = argparse.ArgumentParser(
      description='Train DAFF-Net / Semi-SAM on OASIS-1'
  )

  parser.add_argument(
      '--gpu', type=str, dest='gpu', default='0', help='GPU ID'
  )
  parser.add_argument(
      '--lr', type=float, dest='lr', default=1e-4, help='Learning rate'
  )
  parser.add_argument(
      '--epoch',
      type=int,
      dest='epoch',
      default=300,
      help='Total training epochs for OASIS1',
  )
  parser.add_argument(
      '--batch_size',
      type=int,
      dest='batch_size',
      default=2,
      help='Batch size (2 volumes per pair)',
  )

  # 🌟 数据集与特征真实路径
  parser.add_argument(
      '--train_dir',
      type=str,
      dest='train_dir',
      default='/home/chaosuan/dcy/data/OASIS1/',
      help='OASIS1 data base directory',
  )
  parser.add_argument(
      '--feature_dir',
      type=str,
      dest='feature_dir',
      default='/home/chaosuan/dcy/data/OASIS1/OASIS1_Inference_Results/',
      help='Pre-extracted SAM features folder for OASIS1',
  )
  parser.add_argument(
      '--model_dir',
      type=str,
      dest='model_dir',
      default='model/OASIS1_semi_sam/',
      help='Directory to save model checkpoints',
  )
  parser.add_argument(
      '--Log_dir',
      type=str,
      dest='Log_dir',
      default='logs/OASIS1_semi_sam/',
      help='Directory to save log files',
  )

  args = parser.parse_args()
  train(args)