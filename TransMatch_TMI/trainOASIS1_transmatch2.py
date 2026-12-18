# # python imports
# import os
# import glob
# import warnings
# # external imports
# import torch
# import numpy as np
# import SimpleITK as sitk
# from torch.optim import Adam
# import torch.utils.data as Data
# import tensorboard
# from torch.utils.tensorboard import SummaryWriter
# # internal imports
# import argparse
# from utils import losses

# from Models.STN import SpatialTransformer
# from generators import Dataset1
# from Models.TransMatch import TransMatch

# def count_parameters(model):
#     model_parameters = filter(lambda p: p.requires_grad, model.parameters())
#     params = sum([np.prod(p.size()) for p in model_parameters])
#     return params

# def make_dirs():
#     if not os.path.exists(args.model_dir):
#         os.makedirs(args.model_dir)
#     if not os.path.exists(args.Log_dir):
#         os.makedirs(args.Log_dir)

# def train(args):
#     make_dirs()
#     writer = SummaryWriter(args.Log_dir)
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

#     # 日志文件
#     log_name = 'OASIS1-transmatch_atlas'
#     print("log_name: ", log_name)
#     f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加

#     # 🌟【高阶运行时动态闭包补丁：100%不修改上面任何导入行，动态注入 OASIS1 特征自动匹配载入】🌟
#     feature_dir = args.feature_dir
#     original_getitem = Dataset1.__getitem__

#     def patched_getitem(self, index):
#         # 1. 运行原版 Dataset1 获取影像和原始路径名
#         gray_img, name_str = original_getitem(self, index)
        
#         # 2. 从文件名提取出特征所需对应的干净名称 (去除 .nii.gz 后缀)
#         base_name_clean = os.path.basename(name_str).replace('.nii.gz', '')
        
#         # 3. 安全提取该 Moving 影像预提取的 128/64/32 多尺度大模型特征
#         try:
#             feat_128 = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_128.pt'), map_location='cpu')
#             feat_64  = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_64.pt'), map_location='cpu')
#             feat_32  = torch.load(os.path.join(feature_dir, base_name_clean + '_src_32.pt'), map_location='cpu')
#         except Exception:
#             # 保底全零占位尺寸：(80, 96, 80), (40, 48, 40), (20, 24, 20)
#             feat_128 = torch.zeros(1, 32, 80, 96, 80)
#             feat_64  = torch.zeros(1, 64, 40, 48, 40)
#             feat_32  = torch.zeros(1, 256, 20, 24, 20)
            
#         return gray_img, name_str, feat_128, feat_64, feat_32

#     # 内存动态替换，拦截注入
#     Dataset1.__getitem__ = patched_getitem
#     # ====================================================================================
     
#     img_size = (160, 192, 160)

#     # 🌟🌟🌟【修改 1：一次性载入指定的固定 Atlas 模板影像】🌟🌟🌟
#     # 根据 OASIS1 数据集的实际情况，默认在训练目录下寻找指定的模板文件
#     fixed_path = os.path.join(args.train_dir, "train", args.atlas_name)
#     if not os.path.exists(fixed_path):
#         # 兼容性备用路径：如果模板没有放在 train 目录下，尝试在根目录寻找
#         fixed_path = os.path.join(args.train_dir, args.atlas_name)
        
#     print("Loading fixed atlas template: ", fixed_path)
#     f_img = sitk.ReadImage(fixed_path)
#     input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
#     input_fixed = np.repeat(input_fixed, args.batch_size, axis=0) 
#     input_fixed = torch.from_numpy(input_fixed).to(device).float()   # [Batch, 1, 160, 192, 160]

#     # 🌟🌟🌟【修改 2：一次性载入固定模板影像的高分辨率 SAM 特征】🌟🌟🌟
#     print("Loading fixed atlas large-model features...")
#     fixed_sub_name = args.atlas_name.replace('.nii.gz', '')
#     fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
#     fixed_feat_64_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
#     fixed_feat_32_path = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

#     fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
#     fixed_feat_64 = torch.load(fixed_feat_64_path, map_location='cpu')
#     fixed_feat_32 = torch.load(fixed_feat_32_path, map_location='cpu')

#     # 将 Fixed 特征提升至 6 维（新增 Batch 轴与 S_slice 轴），调整形状为 [Batch, 1, C, D, H, W]
#     fixed_feat_128 = fixed_feat_128.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
#     fixed_feat_64 = fixed_feat_64.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
#     fixed_feat_32 = fixed_feat_32.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
#     fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

#     model = TransMatch(args)
#     model.to(device)
#     model.train()
    
#     STN = SpatialTransformer(mode='bilinear')
#     STN.to(device)
#     STN.train()
    
#     opt = Adam(model.parameters(), lr=args.lr)

#     # 显存优化：初始化 GradScaler 缩放器
#     scaler = torch.cuda.amp.GradScaler()
    
#     train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
#     DS = Dataset1(files=train_files) # 定义Dataset
#     print("Number of training images: ", len(DS))
#     DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
#     sim_loss_fn = losses.ncc_loss if args.sim_loss == "ncc" else losses.mse_loss
#     grad_loss_fn = losses.gradient_loss
    
#     for i in range (1,args.n_iter + 1 ):
#         for data in DL:
#             # 解包图像、文件名，以及各自加载好的多分辨率特征
#             gray, name, f128, f64, f32 = data
            
#             # 🌟🌟🌟【修改 3：不分离 Batch，读取影像整批作为 Moving 输入】🌟🌟🌟
#             input_moving = gray.to(device).float()

#             # 整理 Moving 对应的大特征并转换为 float32
#             moving_feats = (f128.to(device).float(), f64.to(device).float(), f32.to(device).float())

#             # 🌟【显存优化】：仅将前向推理和自注意力包裹在 autocast 混合精度上下文中 🌟
#             with torch.cuda.amp.autocast():
#                 flow_m2f = model(input_moving, input_fixed, moving_feats=moving_feats, fixed_feats=fixed_feats)
#                 m2f = STN(input_moving, flow_m2f)
                
#             # 🌟【高精度修复】：在外部强制转为 float32 高精度计算损失 🌟
#             sim_loss = sim_loss_fn(m2f.float(), input_fixed.float())
#             grad_loss = grad_loss_fn(flow_m2f.float())

#             loss = sim_loss + args.alpha * grad_loss 
            
#             # 安全提取单个字符串名字，防止打印出元组
#             name_str = name[0] if isinstance(name, (list, tuple)) else name
#             base_name_str = os.path.basename(name_str)
            
#             print("i: %d name: %s loss: %f sim: %f grad: %f"
#                   % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item()),flush=True)                                                                                                         
#             print("%d, %s, %f, %f, %f" % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item()), file=f)
            
#             opt.zero_grad() 
#             # 配合 AMP 进行缩放反向传播
#             scaler.scale(loss).backward() 
#             scaler.step(opt)
#             scaler.update()

#             # 即刻清理显存碎片
#             del m2f, flow_m2f, moving_feats, f128, f64, f32, data, gray
            
#         if (i % 10 == 0):
#             # Save model checkpoint
#             writer.add_scalar("loss",loss,i)
#             # sim
#             writer.add_scalar("sim_loss",sim_loss,i)
#             # grad
#             writer.add_scalar("grad_loss",grad_loss,i)
        
#             save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
#             torch.save(model.state_dict(), save_file_name)
            
#             # 轮次清空缓存
#             torch.cuda.empty_cache()
            
#     f.close()
#     writer.close()

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, help="gpu id",
#                     dest="gpu", default='1')
#     parser.add_argument("--lr", type=float, help="learning rate",
#                     dest="lr", default=4e-4)
#     parser.add_argument("--n_iter", type=int, help="number of iterations",
#                     dest="n_iter", default=800)
#     # 🌟 调整默认的 batch_size 为 1（模板配准的常规大小）🌟
#     parser.add_argument("--batch_size", type=int, help="batch_size",
#                     dest="batch_size", default=1)
#     parser.add_argument("--alpha", type=float, help="regularization parameter",
#                     dest="alpha", default=1.0)

#     parser.add_argument("--train_dir", type=str, help="data folder with training vols",
#                     dest="train_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/")
    
#     # OASIS1 预提取大特征存储目录
#     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features",
#                     dest="feature_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/OASIS1_Inference_Results/")
                    
#     # 🌟 修改点 4：重新规划模型与日志存储路径，与两两配对版本物理隔离，避免发生覆盖覆盖 🌟
#     parser.add_argument("--model_dir", type=str, help="data folder with training vols",
#                     dest="model_dir", default="model/OASIS1_with_SAM/OASIS1_Atlas")
#     parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
#                     dest="Log_dir", default="logs/OASIS1_with_SAM/OASIS1_Atlas")
#     parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
#                     dest="sim_loss", default='ncc')
    
#     # 🌟 新增参数：指定固定模板文件名（如需要更改为您实际想对齐的文件名，通过命令行传参即可）
#     parser.add_argument("--atlas_name", type=str, help="filename of the fixed atlas template inside train_dir",
#                     dest="atlas_name", default="OASIS_OAS1_0001_MR1.nii.gz")
#     args = parser.parse_args()
#     train(args)

# # python imports
# import os
# import glob
# import warnings
# # external imports
# import torch
# import numpy as np
# import SimpleITK as sitk
# from torch.optim import Adam
# import torch.utils.data as Data
# import tensorboard
# from torch.utils.tensorboard import SummaryWriter
# # internal imports
# import argparse
# from utils import losses

# from Models.STN import SpatialTransformer
# from generators import Dataset1
# from Models.TransMatch import TransMatch

# def count_parameters(model):
#     model_parameters = filter(lambda p: p.requires_grad, model.parameters())
#     params = sum([np.prod(p.size()) for p in model_parameters])
#     return params

# def make_dirs():
#     if not os.path.exists(args.model_dir):
#         os.makedirs(args.model_dir)
#     if not os.path.exists(args.Log_dir):
#         os.makedirs(args.Log_dir)

# def train(args):
#     make_dirs()
#     writer = SummaryWriter(args.Log_dir)
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

#     # 日志文件
#     log_name = 'OASIS1-transmatch_atlas'
#     print("log_name: ", log_name)
#     f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加

#     # 🌟【高阶运行时动态闭包补丁：100%不修改上面任何导入行，动态注入 OASIS1 特征自动匹配载入】🌟
#     feature_dir = args.feature_dir
#     original_getitem = Dataset1.__getitem__

#     def patched_getitem(self, index):
#         # 1. 运行原版 Dataset1 获取影像和原始路径名
#         gray_img, name_str = original_getitem(self, index)
        
#         # 2. 从文件名提取出特征所需对应的干净名称 (去除 .nii.gz 后缀)
#         base_name_clean = os.path.basename(name_str).replace('.nii.gz', '')
        
#         # 3. 安全提取该 Moving 影像预提取的 128/64/32 多尺度大模型特征
#         try:
#             feat_128 = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_128.pt'), map_location='cpu')
#             feat_64  = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_64.pt'), map_location='cpu')
#             feat_32  = torch.load(os.path.join(feature_dir, base_name_clean + '_src_32.pt'), map_location='cpu')
#         except Exception:
#             # 保底全零占位尺寸：(80, 96, 80), (40, 48, 40), (20, 24, 20)
#             feat_128 = torch.zeros(1, 32, 80, 96, 80)
#             feat_64  = torch.zeros(1, 64, 40, 48, 40)
#             feat_32  = torch.zeros(1, 256, 20, 24, 20)
            
#         return gray_img, name_str, feat_128, feat_64, feat_32

#     # 内存动态替换，拦截注入
#     Dataset1.__getitem__ = patched_getitem
#     # ====================================================================================
     
#     img_size = (160, 192, 160)

#     # 一次性载入指定的固定 Atlas 模板影像
#     # 根据 OASIS1 数据集的实际情况，默认在训练目录下寻找指定的模板文件
#     fixed_path = os.path.join(args.train_dir, "train", args.atlas_name)
#     if not os.path.exists(fixed_path):
#         # 兼容性备用路径：如果模板没有放在 train 目录下，尝试在根目录寻找
#         fixed_path = os.path.join(args.train_dir, args.atlas_name)
        
#     print("Loading fixed atlas template: ", fixed_path)
#     f_img = sitk.ReadImage(fixed_path)
#     input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
#     input_fixed = np.repeat(input_fixed, args.batch_size, axis=0) 
#     input_fixed = torch.from_numpy(input_fixed).to(device).float()   # [Batch, 1, 160, 192, 160]

#     # 一次性载入固定模板影像的高分辨率 SAM 特征
#     print("Loading fixed atlas large-model features...")
#     fixed_sub_name = args.atlas_name.replace('.nii.gz', '')
#     fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
#     fixed_feat_64_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
#     fixed_feat_32_path = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

#     fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
#     fixed_feat_64 = torch.load(fixed_feat_64_path, map_location='cpu')
#     fixed_feat_32 = torch.load(fixed_feat_32_path, map_location='cpu')

#     # 将 Fixed 特征提升至 6 维，调整形状为 [Batch, 1, C, D, H, W]
#     fixed_feat_128 = fixed_feat_128.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
#     fixed_feat_64 = fixed_feat_64.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
#     fixed_feat_32 = fixed_feat_32.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
#     fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

#     model = TransMatch(args)
#     model.to(device)
#     model.train()
    
#     STN = SpatialTransformer(mode='bilinear')
#     STN.to(device)
#     STN.train()
    
#     opt = Adam(model.parameters(), lr=args.lr)

#     # 显存优化：初始化 GradScaler 缩放器
#     scaler = torch.cuda.amp.GradScaler()
    
#     train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
#     DS = Dataset1(files=train_files) # 定义Dataset
#     print("Number of training images: ", len(DS))
#     DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
#     sim_loss_fn = losses.ncc_loss if args.sim_loss == "ncc" else losses.mse_loss
#     grad_loss_fn = losses.gradient_loss
    
#     for i in range (1,args.n_iter + 1 ):
#         for data in DL:
#             # 解包图像、文件名，以及各自加载好的多分辨率特征
#             gray, name, f128, f64, f32 = data
            
#             # 不分离 Batch，读取影像整批作为 Moving 输入
#             input_moving = gray.to(device).float()

#             # 整理 Moving 对应的大特征并转换为 float32
#             moving_feats = (f128.to(device).float(), f64.to(device).float(), f32.to(device).float())

#             # 【显存优化】：仅将前向推理和自注意力包裹在 autocast 混合精度上下文中
#             with torch.cuda.amp.autocast():
#                 flow_m2f = model(input_moving, input_fixed, moving_feats=moving_feats, fixed_feats=fixed_feats)
#                 m2f = STN(input_moving, flow_m2f)
                
#             # 【高精度修复】：在外部强制转为 float32 高精度计算损失
#             sim_loss = sim_loss_fn(m2f.float(), input_fixed.float())
#             grad_loss = grad_loss_fn(flow_m2f.float())
            
#             # 🌟【修改点】：使用 utils/losses.py 内的直调版本接口计算 NJ_loss
#             NJ_loss = losses.NJ_loss(flow_m2f.permute(0, 2, 3, 4, 1))
#             loss = sim_loss + args.alpha * grad_loss + 0.000001 * NJ_loss
            
#             # 安全提取单个字符串名字，防止打印出元组
#             name_str = name[0] if isinstance(name, (list, tuple)) else name
#             base_name_str = os.path.basename(name_str)
            
#             # 【格式化输出】：对齐输出格式
#             print("i: %d name: %s loss: %f sim: %f grad: %f NJ: %f"
#                   % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJ_loss.item()), flush=True)                                                                                                         
#             print("%d,%s,%f,%f,%f,%f" % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJ_loss.item()), file=f)
            
#             opt.zero_grad() 
#             # 配合 AMP 进行缩放反向传播
#             scaler.scale(loss).backward() 
#             scaler.step(opt)
#             scaler.update()

#             # 即刻清理显存碎片
#             del m2f, flow_m2f, moving_feats, f128, f64, f32, data, gray
            
#         if (i % 10 == 0):
#             # Save model checkpoint
#             writer.add_scalar("loss", loss, i)
#             writer.add_scalar("sim_loss", sim_loss, i)
#             writer.add_scalar("grad_loss", grad_loss, i)
#             writer.add_scalar("NJ_loss", NJ_loss, i)
        
#             save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
#             torch.save(model.state_dict(), save_file_name)
            
#             # 轮次清空缓存
#             torch.cuda.empty_cache()
            
#     f.close()
#     writer.close()

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, help="gpu id",
#                     dest="gpu", default='1')
#     parser.add_argument("--lr", type=float, help="learning rate",
#                     dest="lr", default=4e-4)
#     parser.add_argument("--n_iter", type=int, help="number of iterations",
#                     dest="n_iter", default=800)
#     # 调整默认的 batch_size 为 1（模板配准的常规大小）
#     parser.add_argument("--batch_size", type=int, help="batch_size",
#                     dest="batch_size", default=1)
#     parser.add_argument("--alpha", type=float, help="regularization parameter",
#                     dest="alpha", default=1.0)

#     parser.add_argument("--train_dir", type=str, help="data folder with training vols",
#                     dest="train_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/")
    
#     # OASIS1 预提取大特征存储目录
#     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features",
#                     dest="feature_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/OASIS1_Inference_Results/")
                    
#     # 重新规划模型与日志存储路径，与两两配对版本物理隔离，避免发生覆盖覆盖
#     parser.add_argument("--model_dir", type=str, help="data folder with training vols",
#                     dest="model_dir", default="model/OASIS1_with_SAM/OASIS1_Atlas")
#     parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
#                     dest="Log_dir", default="logs/OASIS1_with_SAM/OASIS1_Atlas")
#     parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
#                     dest="sim_loss", default='ncc')
    
#     # 指定固定模板文件名
#     parser.add_argument("--atlas_name", type=str, help="filename of the fixed atlas template inside train_dir",
#                     dest="atlas_name", default="OASIS_OAS1_0001_MR1.nii.gz")
#     args = parser.parse_args()
#     train(args)



# python imports
import os
import glob
import warnings
# external imports
import torch
import numpy as np
import SimpleITK as sitk
from torch.optim import Adam
import torch.utils.data as Data
import tensorboard
from torch.utils.tensorboard import SummaryWriter
# internal imports
import argparse
from utils import losses

from Models.STN import SpatialTransformer
from generators import Dataset1
from Models.TransMatch import TransMatch

def count_parameters(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    return params

def make_dirs():
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
    if not os.path.exists(args.Log_dir):
        os.makedirs(args.Log_dir)

def train(args):
    make_dirs()
    writer = SummaryWriter(args.Log_dir)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 日志文件
    log_name = 'OASIS1-transmatch_atlas'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加

    # 🌟【高阶运行时动态闭包补丁：100%不修改上面任何导入行，动态注入 OASIS1 特征自动匹配载入】🌟
    feature_dir = args.feature_dir
    original_getitem = Dataset1.__getitem__

    def patched_getitem(self, index):
        # 1. 运行原版 Dataset1 获取影像和原始路径名
        gray_img, name_str = original_getitem(self, index)
        
        # 2. 从文件名提取出特征所需对应的干净名称 (去除 .nii.gz 后缀)
        base_name_clean = os.path.basename(name_str).replace('.nii.gz', '')
        
        # 3. 安全提取该 Moving 影像预提取的 128/64/32 多尺度大模型特征
        try:
            feat_128 = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_128.pt'), map_location='cpu')
            feat_64  = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_64.pt'), map_location='cpu')
            feat_32  = torch.load(os.path.join(feature_dir, base_name_clean + '_src_32.pt'), map_location='cpu')
        except Exception:
            # 保底全零占位尺寸：(80, 96, 80), (40, 48, 40), (20, 24, 20)
            feat_128 = torch.zeros(1, 32, 80, 96, 80)
            feat_64  = torch.zeros(1, 64, 40, 48, 40)
            feat_32  = torch.zeros(1, 256, 20, 24, 20)
            
        return gray_img, name_str, feat_128, feat_64, feat_32

    # 内存动态替换，拦截注入
    Dataset1.__getitem__ = patched_getitem
    # ====================================================================================
     
    img_size = (160, 192, 160)

    # 一次性载入指定的固定 Atlas 模板影像
    # 根据 OASIS1 数据集的实际情况，默认在训练目录下寻找指定的模板文件
    fixed_path = os.path.join(args.train_dir, "train", args.atlas_name)
    if not os.path.exists(fixed_path):
        # 兼容性备用路径：如果模板没有放在 train 目录下，尝试在根目录寻找
        fixed_path = os.path.join(args.train_dir, args.atlas_name)
        
    print("Loading fixed atlas template: ", fixed_path)
    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
    input_fixed = np.repeat(input_fixed, args.batch_size, axis=0) 
    input_fixed = torch.from_numpy(input_fixed).to(device).float()   # [Batch, 1, 160, 192, 160]

    # 一次性载入固定模板影像的高分辨率 SAM 特征
    print("Loading fixed atlas large-model features...")
    fixed_sub_name = args.atlas_name.replace('.nii.gz', '')
    fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
    fixed_feat_64_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
    fixed_feat_32_path = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

    fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
    fixed_feat_64 = torch.load(fixed_feat_64_path, map_location='cpu')
    fixed_feat_32 = torch.load(fixed_feat_32_path, map_location='cpu')

    # 将 Fixed 特征提升至 6 维，调整形状为 [Batch, 1, C, D, H, W]
    fixed_feat_128 = fixed_feat_128.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
    fixed_feat_64 = fixed_feat_64.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
    fixed_feat_32 = fixed_feat_32.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
    fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

    model = TransMatch(args)
    model.to(device)
    model.train()
    
    STN = SpatialTransformer(mode='bilinear')
    STN.to(device)
    STN.train()
    
    opt = Adam(model.parameters(), lr=args.lr)

    # 显存优化：初始化 GradScaler 缩放器
    scaler = torch.cuda.amp.GradScaler()
    
    train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
    DS = Dataset1(files=train_files) # 定义Dataset
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    sim_loss_fn = losses.ncc_loss if args.sim_loss == "ncc" else losses.mse_loss
    grad_loss_fn = losses.gradient_loss
    
    for i in range (1,args.n_iter + 1 ):
        for data in DL:
            # 解包图像、文件名，以及各自加载好的多分辨率特征
            gray, name, f128, f64, f32 = data
            
            # 不分离 Batch，读取影像整批作为 Moving 输入
            input_moving = gray.to(device).float()

            # 整理 Moving 对应的大特征并转换为 float32
            moving_feats = (f128.to(device).float(), f64.to(device).float(), f32.to(device).float())

            # 【显存优化】：仅将前向推理和自注意力包裹在 autocast 混合精度上下文中
            with torch.cuda.amp.autocast():
                flow_m2f = model(input_moving, input_fixed, moving_feats=moving_feats, fixed_feats=fixed_feats)
                m2f = STN(input_moving, flow_m2f)
                
            # 【高精度修复】：在外部强制转为 float32 高精度计算损失
            sim_loss = sim_loss_fn(m2f.float(), input_fixed.float())
            grad_loss = grad_loss_fn(flow_m2f.float())
            
            # 🌟【完全对照您的 SingleStage 逻辑进行 NJloss 计算与日志记录】🌟
            NJ_loss_raw = losses.NJ_loss(flow_m2f.permute(0, 2, 3, 4, 1))
            NJloss = 0.0000005 * NJ_loss_raw
            loss = sim_loss + args.alpha * grad_loss + NJloss
            
            # 安全提取单个字符串名字，防止打印出元组
            name_str = name[0] if isinstance(name, (list, tuple)) else name
            base_name_str = os.path.basename(name_str)
            
            # 控制台输出和写入文本文件使用缩放后的 NJloss（高精度打印）
            print("i: %d name: %s loss: %.5f sim: %.4f grad: %.4f NJ: %.8f"
                  % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), flush=True)                                                                                                         
            print("%d,%s,%f,%f,%f,%f" % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), file=f)
            
            opt.zero_grad() 
            # 配合 AMP 进行缩放反向传播
            scaler.scale(loss).backward() 
            scaler.step(opt)
            scaler.update()

            # 即刻清理显存碎片
            del m2f, flow_m2f, moving_feats, f128, f64, f32, data, gray
            
        if (i % 10 == 0):
            # Save model checkpoint
            writer.add_scalar("loss", loss, i)
            # sim
            writer.add_scalar("sim_loss", sim_loss, i)
            # grad
            writer.add_scalar("grad_loss", grad_loss, i)
            # Tensorboard 日志监控原始的未缩放的雅可比损失 NJ_loss_raw
            writer.add_scalar("NJ_loss", NJ_loss_raw, i)
        
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
            
            # 轮次清空缓存
            torch.cuda.empty_cache()
            
    f.close()
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id",
                    dest="gpu", default='1')
    parser.add_argument("--lr", type=float, help="learning rate",
                    dest="lr", default=1e-4)
    parser.add_argument("--n_iter", type=int, help="number of iterations",
                    dest="n_iter", default=500)
    # 调整默认的 batch_size 为 1（模板配准的常规大小）
    parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=1)
    parser.add_argument("--alpha", type=float, help="regularization parameter",
                    dest="alpha", default=1.0)

    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/")
    
    # OASIS1 预提取大特征存储目录
    parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features",
                    dest="feature_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/OASIS1_Inference_Results/")
                    
    # 重新规划模型与日志存储路径，与两两配对版本物理隔离，避免发生覆盖覆盖
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                    dest="model_dir", default="model/OASIS1_with_SAM/OASIS1_Atlas2")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                    dest="Log_dir", default="logs/OASIS1_with_SAM/OASIS1_Atlas2")
    parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
                    dest="sim_loss", default='ncc')
    
    # 指定固定模板文件名
    parser.add_argument("--atlas_name", type=str, help="filename of the fixed atlas template inside train_dir",
                    dest="atlas_name", default="OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
    args = parser.parse_args()
    train(args)