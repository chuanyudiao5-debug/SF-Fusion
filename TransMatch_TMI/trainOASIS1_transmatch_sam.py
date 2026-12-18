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
            
#             # 🌟【修改 1：特征维度纠偏】：如果磁盘上加载出的特征是 6 维，必须将其 squeeze 成 5 维 [D, S, C, H, W]
#             # 这样经 DataLoader 包装后才会重新变成正确的 6 维，防止 FeatureAdapter3D 解包崩溃
#             if feat_128.dim() == 6: feat_128 = feat_128.squeeze(0)
#             if feat_64.dim() == 6:  feat_64  = feat_64.squeeze(0)
#             if feat_32.dim() == 6:  feat_32  = feat_32.squeeze(0)
#         except Exception as e:
#             # 🌟【修改 2：备用全零特征维度修正】：修改为 5 维结构 [D, S, C, H, W]，避免升为 7 维导致崩溃
#             feat_128 = torch.zeros(160, 3, 32, 128, 128)
#             feat_64  = torch.zeros(160, 3, 64, 64, 64)
#             feat_32  = torch.zeros(160, 3, 256, 32, 32)
#             print(f"Warning: Failed to load SAM feature for {base_name_clean}, using zero padding. Error: {e}")
            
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

#     # 🌟【修改 3：固定大特征维度纠偏】：如果大特征本身是 6 维，先 squeeze 降回 5 维 [D, S, C, H, W]
#     if fixed_feat_128.dim() == 6: fixed_feat_128 = fixed_feat_128.squeeze(0)
#     if fixed_feat_64.dim() == 6:  fixed_feat_64  = fixed_feat_64.squeeze(0)
#     if fixed_feat_32.dim() == 6:  fixed_feat_32  = fixed_feat_32.squeeze(0)

#     # 将 Fixed 特征提升至 6 维，调整形状为 [Batch, D, S, C, H, W]（采用 6 维 repeat 防止 PyTorch 报错）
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
#     # 🌟【修改 4：正确实例化 NJ_loss 类，避开调用类名引发的 TypeError】🌟
#     njd_loss_fn = losses.NJ_loss()
    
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
            
#             # 🌟【修改 5：调用刚刚实例化的 njd_loss_fn 计算雅可比损失】🌟
#             NJ_loss_raw = njd_loss_fn(flow_m2f.permute(0, 2, 3, 4, 1))
#             NJloss = 0.0000005 * NJ_loss_raw
#             loss = sim_loss + args.alpha * grad_loss + NJloss
            
#             # 安全提取单个字符串名字，防止打印出元组
#             name_str = name[0] if isinstance(name, (list, tuple)) else name
#             base_name_str = os.path.basename(name_str)
            
#             # 控制台输出和写入文本文件使用缩放后的 NJloss（高精度打印）
#             print("i: %d name: %s loss: %.5f sim: %.4f grad: %.4f NJ: %.8f"
#                   % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), flush=True)                                                                                                         
#             print("%d,%s,%f,%f,%f,%f" % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), file=f)
            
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
#             # sim
#             writer.add_scalar("sim_loss", sim_loss, i)
#             # grad
#             writer.add_scalar("grad_loss", grad_loss, i)
#             # Tensorboard 日志监控原始的未缩放的雅可比损失 NJ_loss_raw
#             writer.add_scalar("NJ_loss", NJ_loss_raw, i)
        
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
#                     dest="lr", default=1e-4)
#     parser.add_argument("--n_iter", type=int, help="number of iterations",
#                     dest="n_iter", default=500)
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
#                     dest="model_dir", default="model/OASIS1_with_SAM/OASIS1_Atlas2_duibi")
#     parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
#                     dest="Log_dir", default="logs/OASIS1_with_SAM/OASIS1_Atlas2_duibi")
#     parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
#                     dest="sim_loss", default='ncc')
    
#     # 指定固定模板文件名
#     parser.add_argument("--atlas_name", type=str, help="filename of the fixed atlas template inside train_dir",
#                     dest="atlas_name", default="OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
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
from Models.TransMatch_sam import TransMatch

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
    log_name = 'OASIS1-transmatch_sam_atlas'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加

    # 🌟【动态闭包补丁】：适配 Dataset1 动态加载 SAM 离线多级特征
    feature_dir = args.feature_dir
    original_getitem = Dataset1.__getitem__

    def patched_getitem(self, index):
        # 1. 运行原版 Dataset1 获取图像与文件名路径
        gray_img, name_str = original_getitem(self, index)
        base_name_clean = os.path.basename(name_str).replace('.nii.gz', '').replace('.nii', '')
        
        # 2. 安全加载对应的 128、64、32 尺度 SAM 多级大特征
        try:
            feat_128 = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_128.pt'), map_location='cpu')
            feat_64  = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_64.pt'), map_location='cpu')
            feat_32  = torch.load(os.path.join(feature_dir, base_name_clean + '_src_32.pt'), map_location='cpu')
            
            # 维度纠偏：如果存储的是 6 维，squeeze 降回 5 维 [D, S, C, H, W]
            if feat_128.dim() == 6: feat_128 = feat_128.squeeze(0)
            if feat_64.dim() == 6:  feat_64  = feat_64.squeeze(0)
            if feat_32.dim() == 6:  feat_32  = feat_32.squeeze(0)
        except Exception as e:
            # 备用全零特征
            feat_128 = torch.zeros(160, 3, 32, 128, 128)
            feat_64  = torch.zeros(160, 3, 64, 64, 64)
            feat_32  = torch.zeros(160, 3, 256, 32, 32)
            print(f"Warning: Failed to load SAM feature for {base_name_clean}, using zero padding. Error: {e}")
            
        return gray_img, name_str, feat_128, feat_64, feat_32

    # 内存代理动态替换
    Dataset1.__getitem__ = patched_getitem
    # ====================================================================================
     
    img_size = (160, 192, 160)

    # 🌟【修改 1：对齐截图路径】一次性载入 OASIS1 标杆固定 Atlas 模板（OAS1_0001）
    fixed_path = os.path.join(args.train_dir, "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
    print("Loading fixed atlas template: ", fixed_path)
    
    if not os.path.exists(fixed_path):
        raise FileNotFoundError(f"未找到固定模板文件: {fixed_path}，请检查路径。")

    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
    input_fixed = np.repeat(input_fixed, args.batch_size, axis=0) 
    input_fixed = torch.from_numpy(input_fixed).to(device).float()   # [Batch, 1, 160, 192, 160]

    # 🌟【修改 2：对齐截图文件名】一次性载入 OASIS1 标杆固定模板的高分辨率 SAM 特征
    print("Loading fixed atlas large-model features...")
    fixed_sub_name = "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc" 
    fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
    fixed_feat_64_path  = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
    fixed_feat_32_path  = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

    fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
    fixed_feat_64  = torch.load(fixed_feat_64_path, map_location='cpu')
    fixed_feat_32  = torch.load(fixed_feat_32_path, map_location='cpu')

    # 维度纠偏：如果大特征本身是 6 维，降回 5 维 [D, S, C, H, W]
    if fixed_feat_128.dim() == 6: fixed_feat_128 = fixed_feat_128.squeeze(0)
    if fixed_feat_64.dim() == 6:  fixed_feat_64  = fixed_feat_64.squeeze(0)
    if fixed_feat_32.dim() == 6:  fixed_feat_32  = fixed_feat_32.squeeze(0)

    # 提升至 6 维 [Batch, D, S, C, H, W]
    fixed_feat_128 = fixed_feat_128.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
    fixed_feat_64  = fixed_feat_64.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()
    fixed_feat_32  = fixed_feat_32.unsqueeze(0).repeat(args.batch_size, 1, 1, 1, 1, 1).to(device).float()

    fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

    # 实例化带 SAM 融合的 TransMatch
    model = TransMatch(args)
    model.to(device)
    model.train()
    
    STN = SpatialTransformer(mode='bilinear')
    STN.to(device)
    STN.train()
    
    opt = Adam(model.parameters(), lr=args.lr)

    # 初始化混合精度 GradScaler
    scaler = torch.cuda.amp.GradScaler()
    
    # 🌟【修改 3】：读取 OASIS1 train 文件夹下的样本
    train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
    DS = Dataset1(files=train_files)
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    sim_loss_fn = losses.ncc_loss if args.sim_loss == "ncc" else losses.mse_loss
    grad_loss_fn = losses.gradient_loss
    njd_loss_fn = losses.NJ_loss()
    
    for i in range(1, args.n_iter + 1):
        for data in DL:
            gray, name, f128, f64, f32 = data
            
            input_moving = gray.to(device).float()

            # 整理 Moving 对应的大特征并转换为 float32
            moving_feats = (f128.to(device).float(), f64.to(device).float(), f32.to(device).float())

            # 前向建模计算包裹在混合精度中
            with torch.cuda.amp.autocast():
                flow_m2f = model(input_moving, input_fixed, moving_feats=moving_feats, fixed_feats=fixed_feats)
            m2f = STN(input_moving.float(), flow_m2f.float())
                
            # 损失函数计算
            sim_loss = sim_loss_fn(m2f.float(), input_fixed.float())
            grad_loss = grad_loss_fn(flow_m2f.float())
            
            NJ_loss_raw = njd_loss_fn(flow_m2f.float().permute(0, 2, 3, 4, 1))
            NJloss = 0.0000005 * NJ_loss_raw
            loss = sim_loss + args.alpha * grad_loss + NJloss
            
            name_str = name[0] if isinstance(name, (list, tuple)) else name
            base_name_str = os.path.basename(name_str)
            
            print("i: %d name: %s loss: %.5f sim: %.4f grad: %.4f NJ: %.8f"
                  % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), flush=True)                                                                                                         
            print("%d,%s,%f,%f,%f,%f" % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), file=f)
            
            opt.zero_grad() 
            scaler.scale(loss).backward() 
            scaler.step(opt)
            scaler.update()

            # 及时释放计算图缓存，防止显存积压
            del m2f, flow_m2f, moving_feats, f128, f64, f32, data, gray
            
        if (i % 10 == 0):
            writer.add_scalar("loss", loss.item(), i)
            writer.add_scalar("sim_loss", sim_loss.item(), i)
            writer.add_scalar("grad_loss", grad_loss.item(), i)
            writer.add_scalar("NJ_loss", NJ_loss_raw.item(), i)
        
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
            
            torch.cuda.empty_cache()
            
    f.close()
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='0')
    parser.add_argument("--lr", type=float, help="learning rate", dest="lr", default=1e-4)
    parser.add_argument("--n_iter", type=int, help="number of iterations", dest="n_iter", default=400)
    parser.add_argument("--batch_size", type=int, help="batch_size", dest="batch_size", default=1)
    parser.add_argument("--alpha", type=float, help="regularization parameter", dest="alpha", default=1.0)
    
    # 🌟【修改 4】：对应截图的 OASIS1 根目录
    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                        dest="train_dir", default="/dcydata/data/OASIS1/")
    
    # 🌟【修改 5】：对应截图中的 OASIS1 SAM 离线特征保存目录
    parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features",
                        dest="feature_dir", default="/home/chaosuan/dcy/data/OASIS1/OASIS1_Inference_Results/")
                    
    # 🌟【修改 6】：重定向模型与日志输出目录为 OASIS1 专属文件夹，隔离权重
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                        dest="model_dir", default="model/TransMatch_with_SAM/OASIS1_Atlas")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                        dest="Log_dir", default="logs/TransMatch_with_SAM/OASIS1_Atlas")
    parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
                        dest="sim_loss", default='ncc')
    
    args = parser.parse_args()
    train(args)