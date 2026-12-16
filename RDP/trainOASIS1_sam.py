# # # python imports
# # import os
# # import glob
# # import warnings
# # import sys
# # import argparse
# # # external imports
# # import torch
# # import numpy as np
# # import SimpleITK as sitk
# # from torch.optim import Adam
# # import torch.utils.data as Data
# # import torch.nn.functional as F

# # # internal imports
# # import losses_my
# # from generators import Dataset
# # from models_sam import RDP


# # # =====================================================================
# # # 大模型多尺度特征的读取和适配
# # # =====================================================================
# # def load_sam_features(feature_dir, sub_name, level, device):
# #     """
# #     在数据加载阶段直接完成多尺度三维插值。
# #     输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式。
# #     """
# #     if level == 128:
# #         file_suffix = '_fused_128.pt'
# #         target_size = [80, 96, 80]    # 对应 Scale 1/2
# #         c_dim = 32
# #     elif level == 64:
# #         file_suffix = '_fused_64.pt'
# #         target_size = [40, 48, 40]    # 对应 Scale 1/4
# #         c_dim = 64
# #     else:
# #         file_suffix = '_src_32.pt'
# #         target_size = [20, 24, 20]    # 对应 Scale 1/8
# #         c_dim = 256
        
# #     try:
# #         # 1. 载入原始 PyTorch 特征 [D_original, S, C, H, W]
# #         feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu')
        
# #         # 2. 转换为 PyTorch 标准 3D 插值布局: [Batch=S, Channel=C, Depth=D_original, Height=H, Width=W]
# #         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
# #         # 3. 使用 PyTorch 进行多尺度下采样
# #         feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
# #         # 4. 转置为 PyTorch 专用的 [D_target, S, C_target, H_target, W_target] 布局
# #         feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
        
# #         # 5. 增加 Batch 维度并送入 GPU (默认使用 Float32 类型与主干保持对齐)
# #         feat_pytorch = feat_pytorch.unsqueeze(0).to(device).float()
# #     except Exception as e:
# #         # 特征加载失败时的全零填充
# #         feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)
        
# #     return feat_pytorch


# # def make_dirs():
# #     if not os.path.exists(args.model_dir):
# #         os.makedirs(args.model_dir)
# #     if not os.path.exists(args.Log_dir):
# #         os.makedirs(args.Log_dir)
            
# # def save_image(img, ref_img, name):
# #     img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
# #     img.SetOrigin(ref_img.GetOrigin())
# #     img.SetDirection(ref_img.GetDirection())
# #     img.SetSpacing(ref_img.GetSpacing())
# #     sitk.WriteImage(img, os.path.join(args.test_result, name))
    
# # def train(args):
# #     make_dirs()
    
# #     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
# #     log_name = 'LPBA40-semi_auto-context'
# #     print("log_name: ", log_name)
# #     f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")  
    
# #     img_size = (160, 192, 160)
# #     # 🌟 实例化 RDP 模型，启用 Gradient Checkpointing 加速/释放显存
# #     model = RDP(img_size, channels=16, use_checkpoint=True)
# #     model.to(device)
# #     # model.load_state_dict(torch.load("model/LPBA40_sam/390.pth"))  #  括号里换成你实际保存的模型路径
# #     model.train()
    
# #     opt = Adam(model.parameters(), lr=args.lr)

# #     train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
# #     DS = Dataset(files=train_files) 
# #     print("Number of training images: ", len(DS))
# #     DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
   
# #     for i in range(1, args.epoch + 1):
# #         for data in DL:
# #             gray, name = data
            
# #             # 由于 batch_size 为 2，解包并分割出移动图像和固定图像
# #             input_moving = gray[0:1]
# #             input_moving = input_moving.to(device).float()
            
# #             input_fixed = gray[1:2]
# #             input_fixed = input_fixed.to(device).float()
            
# #             # 🌟 提取 Moving 和 Fixed 的文件名，用于匹配相应的 SAM 大模型离线特征
# #             moving_name_clean = os.path.basename(name[0]).replace('.nii.gz', '').replace('.nii', '')
# #             fixed_name_clean = os.path.basename(name[1]).replace('.nii.gz', '').replace('.nii', '')
            
# #             # 🌟 异步载入 Moving 样本的 SAM 三维特征
# #             m_128 = load_sam_features(args.feature_dir, moving_name_clean, 128, device)
# #             m_64  = load_sam_features(args.feature_dir, moving_name_clean, 64, device)
# #             m_32  = load_sam_features(args.feature_dir, moving_name_clean, 32, device)
# #             moving_feats = (m_128, m_64, m_32)

# #             # 🌟 异步载入 Fixed 样本的 SAM 三维特征
# #             f_128 = load_sam_features(args.feature_dir, fixed_name_clean, 128, device)
# #             f_64  = load_sam_features(args.feature_dir, fixed_name_clean, 64, device)
# #             f_32  = load_sam_features(args.feature_dir, fixed_name_clean, 32, device)
# #             fixed_feats = (f_128, f_64, f_32)
            
# #             # 🌟 输入大模型特征并开始前向传播
# #             flow_1, warped1 = model(
# #                 input_moving, input_fixed, 
# #                 moving_feats=moving_feats, fixed_feats=fixed_feats
# #             )

# #             sim_loss1 = losses_my.ncc_loss(warped1, input_fixed)
# #             grad_loss1 = losses_my.gradient_loss(flow_1)
            
# #             loss = sim_loss1 + grad_loss1 
            
# #             print("i: %d name: %s loss: %f sim: %f L2: %f "
# #                   % (i, str(name), loss.item(), sim_loss1.item(), grad_loss1.item()), flush=True)                                                                                                         
# #             print("%d, %s, %f, %f, %f"
# #                   % (i, str(name), loss.item(), sim_loss1.item(), grad_loss1.item()), file=f)
           
# #             opt.zero_grad() 
# #             loss.backward() 
# #             opt.step()
            
# #         if (i % 10 == 0):
# #             save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
# #             torch.save(model.state_dict(), save_file_name)
# #     f.close()

# # if __name__ == "__main__":
# #     parser = argparse.ArgumentParser()
# #     parser.add_argument("--gpu", type=str, help="gpu id",
# #                     dest="gpu", default='1')
# #     parser.add_argument("--lr", type=float, help="learning rate",
# #                     dest="lr", default=1e-4)
# #     parser.add_argument("--epoch", type=int, help="number of iterations",
# #                     dest="epoch", default=800)
# #     parser.add_argument("--batch_size", type=int, help="batch_size",
# #                     dest="batch_size", default=2)
# #     parser.add_argument("--alpha", type=float, help="regularization parameter",
# #                     dest="alpha", default=1.0)
    
# #     # 路径参数
# #     parser.add_argument("--train_dir", type=str, help="data folder with training vols",
# #                     dest="train_dir", default="/data_10T/dcy/data/LPBA/")
# #     parser.add_argument("--model_dir", type=str, help="data folder with training vols",
# #                     dest="model_dir", default="model/LPBA40_sam1_qupinghua2")
# #     parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
# #                     dest="Log_dir", default="logs/LPBA40_sam1_qupinghua2")
# #     # 🌟 新增：SAM 大模型预提取特征存放路径
# #     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted SAM features",
# #                     dest="feature_dir", default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result3/")
# #     args = parser.parse_args()
# #     train(args)






# # python imports
# import os
# import glob
# import warnings
# import sys
# import argparse

# # external imports
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.utils.data as Data
# from torch.optim import Adam
# import numpy as np
# import SimpleITK as sitk

# # internal imports
# import losses_my
# from models_sam import RDP  # 请确保 models.py 中包含适配 SAM 融合模块的 RDP 模型


# # =====================================================================
# # 1. 自定义 Dataset 类 (精准适配 _fused_128.pt, _fused_64.pt, _src_32.pt)
# # =====================================================================
# # =====================================================================
# # 1. 自定义 Dataset 类 (在加载特征时进行下采样，恢复旧代码的轻量显存)
# # =====================================================================
# class DatasetWithSAM(Data.Dataset):
#     def __init__(self, files, feature_dir):
#         self.files = files
#         self.feature_dir = feature_dir

#     def __len__(self):
#         return len(self.files)

#     def _process_sam_feat(self, feat_pt, target_size):
#         """
#         feat_pt 输入: [D, S, C, H, W]
#         """
#         # 🌟 关键修复：将 Half (FP16) 转为 Float32，解决 CPU 下 3D 插值报错
#         feat_pt = feat_pt.float()

#         # 1. 转换为 PyTorch 3D 插值布局: [S, C, D, H, W]
#         feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
#         # 2. 下采样缩小特征尺寸
#         feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
#         # 3. 还原为 [D_target, S, C, H_target, W_target] 布局
#         feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4)
#         return feat_pytorch

#     def __getitem__(self, index):
#         # 1. 获取图像路径与文件名
#         img_path = self.files[index]
#         file_name = os.path.basename(img_path)
#         base_prefix = file_name.replace('.nii.gz', '').replace('.nii', '')
        
#         # 2. 读取 3D NIfTI 图像
#         img_sitk = sitk.ReadImage(img_path)
#         img_arr = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
#         img_arr = np.expand_dims(img_arr, axis=0)  # [1, D, H, W]
        
#         # 3. 拼接 SAM 特征文件路径
#         path_128 = os.path.join(self.feature_dir, f"{base_prefix}_fused_128.pt")
#         path_64  = os.path.join(self.feature_dir, f"{base_prefix}_fused_64.pt")
#         path_32  = os.path.join(self.feature_dir, f"{base_prefix}_src_32.pt")
        
#         if not (os.path.exists(path_128) and os.path.exists(path_64) and os.path.exists(path_32)):
#             raise FileNotFoundError(f"找不到特征文件:\n{path_128}\n{path_64}\n{path_32}")

#         # 4. 加载原始特征文件
#         feat_128 = torch.load(path_128, map_location='cpu')  # [160, 3, 32, 128, 128]
#         feat_64  = torch.load(path_64,  map_location='cpu')  # [160, 3, 64, 64, 64]
#         feat_32  = torch.load(path_32,  map_location='cpu')  # [160, 3, 256, 32, 32]

#         # 🌟 关键修复：像旧代码一样，在此处将特征提前下采样对齐到模型各层分辨率！
#         feat_128 = self._process_sam_feat(feat_128, target_size=[80, 96, 80])   # 对应 Level 1
#         feat_64  = self._process_sam_feat(feat_64,  target_size=[40, 48, 40])   # 对应 Level 2
#         feat_32  = self._process_sam_feat(feat_32,  target_size=[20, 24, 20])   # 对应 Level 3

#         return torch.from_numpy(img_arr), (feat_128, feat_64, feat_32), file_name


# # =====================================================================
# # 2. 辅助函数
# # =====================================================================
# def make_dirs(args):
#     if not os.path.exists(args.model_dir):
#         os.makedirs(args.model_dir)
#     if not os.path.exists(args.Log_dir):
#         os.makedirs(args.Log_dir)


# def save_image(img, ref_img, name, save_dir):
#     img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
#     img.SetOrigin(ref_img.GetOrigin())
#     img.SetDirection(ref_img.GetDirection())
#     img.SetSpacing(ref_img.GetSpacing())
#     sitk.WriteImage(img, os.path.join(save_dir, name))


# # =====================================================================
# # 3. 核心训练函数
# # =====================================================================
# def train(args):
#     make_dirs(args)
    
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
#     log_name = 'LPBA40-SAM-Fusion'
#     print("log_name: ", log_name)
#     f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")  
    
#     img_size = (160, 192, 160)
    
#     # 初始化网络，传入 use_checkpoint 开启显存保护机制
#     model = RDP(inshape=img_size, channels=16, use_checkpoint=True)
#     model.to(device)
#     model.train()
    
#     opt = Adam(model.parameters(), lr=args.lr)

#     train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
#     DS = DatasetWithSAM(files=train_files, feature_dir=args.feature_dir) 
#     print("Number of training images: ", len(DS))
    
#     DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
   
#     for i in range(1, args.epoch + 1):
#         for data in DL:
#             gray, sam_tuple, name = data
            
#             # --- 1. 拆分 Moving 与 Fixed 图像 ---
#             # 假设 DL Batch 中的第 0 个样本为 Moving，第 1 个样本为 Fixed
#             input_moving = gray[0:1].to(device).float()  # [1, 1, D, H, W]
#             input_fixed  = gray[1:2].to(device).float()  # [1, 1, D, H, W]
            
#             # --- 2. 拆分对应的 SAM 大模型特征，增加 Batch 维度 ---
#             # sam_tuple[0]: feat_128, sam_tuple[1]: feat_64, sam_tuple[2]: feat_32
#             moving_sam_128 = sam_tuple[0][0:1].to(device).float()  # [1, D, S, C, H, W]
#             moving_sam_64  = sam_tuple[1][0:1].to(device).float()
#             moving_sam_32  = sam_tuple[2][0:1].to(device).float()
            
#             fixed_sam_128  = sam_tuple[0][1:2].to(device).float()
#             fixed_sam_64   = sam_tuple[1][1:2].to(device).float()
#             fixed_sam_32   = sam_tuple[2][1:2].to(device).float()

#             moving_sam_feats = (moving_sam_128, moving_sam_64, moving_sam_32)
#             fixed_sam_feats  = (fixed_sam_128, fixed_sam_64, fixed_sam_32)

#             # --- 3. 前向传播：同时传入图像与大模型特征 ---
#             flow_1, warped1 = model(input_moving, input_fixed, moving_sam_feats, fixed_sam_feats)

#             # --- 4. 计算损失 ---
#             sim_loss1  = losses_my.ncc_loss(warped1, input_fixed)
#             grad_loss1 = losses_my.gradient_loss(flow_1)
            
#             loss = sim_loss1 + args.alpha * grad_loss1 
            
#             print("i: %d name: %s loss: %f sim: %f grad: %f"
#                   % (i, name[0], loss.item(), sim_loss1.item(), grad_loss1.item()), flush=True)                                                                                                                                                                                                                                                         
#             print("%d, %s, %f, %f, %f"
#                   % (i, name[0], loss.item(), sim_loss1.item(), grad_loss1.item()), file=f)

#                   # 提取干净的 Moving 与 Fixed 文件名
#             mov_name = os.path.basename(name[0])
#             fix_name = os.path.basename(name[1])
            
#             # # 🌟 同时打印 Moving 和 Fixed 的名字
#             # print("i: %d | Mov: %s -> Fix: %s | loss: %f sim: %f grad: %f"
#             #       % (i, mov_name, fix_name, loss.item(), sim_loss1.item(), grad_loss1.item()), flush=True)                                                                                                                                                                                                                                                         
            
#             # # 写入日志文件
#             # print("%d, %s, %s, %f, %f, %f"
#             #       % (i, mov_name, fix_name, loss.item(), sim_loss1.item(), grad_loss1.item()), file=f)
           
#             # --- 5. 反向传播与参数更新 ---
#             opt.zero_grad() 
#             loss.backward() 
#             opt.step()
            
#         # 每 10 个 epoch 保存一次权重
#         if (i % 10 == 0):
#             save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
#             torch.save(model.state_dict(), save_file_name)
#             print(f"--> Saved checkpoint: {save_file_name}")

#     f.close()


# # =====================================================================
# # 4. 参数配置与主入口
# # =====================================================================
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, help="gpu id",
#                         dest="gpu", default='1')
#     parser.add_argument("--lr", type=float, help="learning rate",
#                         dest="lr", default=1e-4)
#     parser.add_argument("--epoch", type=int, help="number of iterations",
#                         dest="epoch", default=400)
#     parser.add_argument("--batch_size", type=int, help="batch_size",
#                         dest="batch_size", default=2)
#     parser.add_argument("--alpha", type=float, help="regularization parameter",
#                         dest="alpha", default=1.0)
    
#     # 路径参数
#     parser.add_argument("--train_dir", type=str, help="data folder with training vols",
#                         dest="train_dir", default="/data_10T/dcy/data/OASIS11/")
#     parser.add_argument("--model_dir", type=str, help="folder to save model checkpoints",
#                         dest="model_dir", default="model/OASIS1_sam")
#     parser.add_argument("--Log_dir", type=str, help="folder to save training logs",
#                         dest="Log_dir", default="logs/OASIS1_sam")
    
#     # SAM 大模型特征所在目录
#     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted SAM features",
#                         dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
    
#     args = parser.parse_args()
#     train(args)



# python imports
import os
import glob
import warnings
import sys
import argparse

# external imports
import torch
import numpy as np
import SimpleITK as sitk
from torch.optim import Adam
import torch.utils.data as Data
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

# internal imports
import losses_my
from generators import Dataset
from models_sam import RDP


def load_sam_features(feature_dir, sub_name, level, device):
    """
    在数据加载阶段直接完成多尺度三维插值。
    输出纯 PyTorch 专属的 [B, D, S, C, H, W] 格式。
    """
    if level == 128:
        file_suffix = '_fused_128.pt'
        target_size = [80, 96, 80]    # 对应 Scale 1/2
        c_dim = 32
    elif level == 64:
        file_suffix = '_fused_64.pt'
        target_size = [40, 48, 40]    # 对应 Scale 1/4
        c_dim = 64
    else:
        file_suffix = '_src_32.pt'
        target_size = [20, 24, 20]    # 对应 Scale 1/8
        c_dim = 256
        
    try:
        # 1. 载入原始 PyTorch 特征 (显式转 float32 保证 CPU 插值稳定)
        feat_pt = torch.load(os.path.join(feature_dir, sub_name + file_suffix), map_location='cpu').float()
        
        # 2. 布局转换: [D, S, C, H, W] -> [S, C, D, H, W]
        feat_pt = feat_pt.permute(1, 2, 0, 3, 4)
        
        # 3. 三维线性插值下采样
        feat_pt_resized = F.interpolate(feat_pt, size=target_size, mode='trilinear', align_corners=True)
        
        # 4. 转置布局并增加 Batch 维送 GPU
        feat_pytorch = feat_pt_resized.permute(2, 0, 1, 3, 4).unsqueeze(0).to(device).float()
    except Exception as e:
        print(f"⚠️ 警告: 加载特征 {sub_name}{file_suffix} 失败 ({e})，使用全零矩阵填充！")
        feat_pytorch = torch.zeros((1, target_size[0], 3, c_dim, target_size[1], target_size[2]), device=device, dtype=torch.float32)
        
    return feat_pytorch


def make_dirs():
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir, exist_ok=True)
    if not os.path.exists(args.Log_dir):
        os.makedirs(args.Log_dir, exist_ok=True)


def train(args):
    make_dirs()
    writer = SummaryWriter(args.Log_dir)
    
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    log_name = 'OASIS1-RDP-SAM_Context'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")  
    
    img_size = (160, 192, 160)
    # 实例化 RDP 模型
    model = RDP(img_size, channels=16, use_checkpoint=False)
    model.to(device)
    model.train()
    model.load_state_dict(torch.load(os.path.join(args.model_dir, '100.pth'), map_location=device))
    
    opt = Adam(model.parameters(), lr=args.lr)

    # 读取 OASIS-1 训练集路径
    train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
    if len(train_files) == 0:
        train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii'))
        
    DS = Dataset(files=train_files) 
    print("Number of OASIS-1 training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
   
    last_loss_val = 0.0
    last_sim_val = 0.0
    last_grad_val = 0.0

    for i in range(1, args.epoch + 1):
        for data in DL:
            gray, name = data
            
            input_moving = gray[0:1].to(device).float()
            input_fixed = gray[1:2].to(device).float()
            
            # 提取干净的主体文件名
            moving_name_clean = os.path.basename(name[0]).replace('.nii.gz', '').replace('.nii', '')
            fixed_name_clean = os.path.basename(name[1]).replace('.nii.gz', '').replace('.nii', '')
            
            # 载入 Moving 的 SAM 多尺度特征
            m_128 = load_sam_features(args.feature_dir, moving_name_clean, 128, device)
            m_64  = load_sam_features(args.feature_dir, moving_name_clean, 64, device)
            m_32  = load_sam_features(args.feature_dir, moving_name_clean, 32, device)
            
            # 可选择传全尺度 (m_128, m_64, m_32) 或单尺度 (None, None, m_32)
            moving_feats = (m_128, m_64, m_32)
            # moving_feats = (None, None, m_32)

            # 载入 Fixed 的 SAM 多尺度特征
            f_128 = load_sam_features(args.feature_dir, fixed_name_clean, 128, device)
            f_64  = load_sam_features(args.feature_dir, fixed_name_clean, 64, device)
            f_32  = load_sam_features(args.feature_dir, fixed_name_clean, 32, device)
            
            fixed_feats = (f_128, f_64, f_32)
            # fixed_feats = (None, None, f_32)
            
            # 前向传播：输入图像与 SAM 特征
            flow_1, warped1 = model(
                input_moving, input_fixed, 
                moving_feats=moving_feats, fixed_feats=fixed_feats
            )

            sim_loss1 = losses_my.ncc_loss(warped1, input_fixed)
            grad_loss1 = losses_my.gradient_loss(flow_1)
            
            loss = sim_loss1 + args.alpha * grad_loss1 
            
            last_loss_val = loss.item()
            last_sim_val = sim_loss1.item()
            last_grad_val = grad_loss1.item()

            print("i: %d name: %s loss: %f sim: %f L2: %f "
                  % (i, str(name), last_loss_val, last_sim_val, last_grad_val), flush=True)                                                                                                         
            print("%d, %s, %f, %f, %f"
                  % (i, str(name), last_loss_val, last_sim_val, last_grad_val), file=f)
           
            opt.zero_grad() 
            loss.backward() 
            opt.step()
            
            # 及时释放局部张量，防止显存碎片累积
            del input_moving, input_fixed, warped1, flow_1, moving_feats, fixed_feats, m_128, m_64, m_32, f_128, f_64, f_32, data, gray
            del loss, sim_loss1, grad_loss1
            
        if (i % 10 == 0):
            writer.add_scalar("loss", last_loss_val, i)
            writer.add_scalar("sim_loss1", last_sim_val, i)
            writer.add_scalar("grad_loss1", last_grad_val, i)
            
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
            
            torch.cuda.empty_cache()
            
    f.close()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, dest="gpu", default='0', help="GPU ID")
    parser.add_argument("--lr", type=float, dest="lr", default=1e-4, help="Learning Rate")
    parser.add_argument("--epoch", type=int, dest="epoch", default=300, help="Total Epochs")
    parser.add_argument("--batch_size", type=int, dest="batch_size", default=2, help="Batch Size")
    parser.add_argument("--alpha", type=float, dest="alpha", default=1, help="Regularization Parameter Weight")
    
    # 🌟 路径参数默认值已全部自动修改为你的 OASIS-1 真实绝对路径 🌟
    parser.add_argument("--train_dir", type=str, dest="train_dir", 
                        default="/data_10T/dcy/data/OASIS11/", 
                        help="OASIS-1 base data folder")
    parser.add_argument("--feature_dir", type=str, dest="feature_dir", 
                        default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/", 
                        help="Pre-extracted SAM features folder for OASIS-1")
    parser.add_argument("--model_dir", type=str, dest="model_dir", 
                        default="model/OASIS1_sam_RDP/", 
                        help="Model checkpoint saving dir")
    parser.add_argument("--Log_dir", type=str, dest="Log_dir", 
                        default="logs/OASIS1_sam_RDP/", 
                        help="Tensorboard log saving dir")
    
    args = parser.parse_args()
    train(args)



