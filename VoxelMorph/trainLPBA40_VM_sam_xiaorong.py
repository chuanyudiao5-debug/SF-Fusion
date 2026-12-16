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
import loss1
from generators import Dataset1
from models import VxmDense_2


def make_dirs():
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
    if not os.path.exists(args.Log_dir):
        os.makedirs(args.Log_dir)

def train(args):
    make_dirs()
    writer = SummaryWriter(args.Log_dir)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    log_name = 'LPBA40-VM_with_njdloss'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")

    feature_dir = args.feature_dir
    original_getitem = Dataset1.__getitem__

    def patched_getitem(self, index):
        gray_img, name_str = original_getitem(self, index)
        base_name_clean = os.path.basename(name_str).replace('.nii.gz', '')
        
        try:
            feat_128 = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_128.pt'), map_location='cpu')
            feat_64  = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_64.pt'), map_location='cpu')
            feat_32  = torch.load(os.path.join(feature_dir, base_name_clean + '_src_32.pt'), map_location='cpu')
            
            if feat_128.dim() == 6: feat_128 = feat_128.squeeze(0)
            if feat_64.dim() == 6:  feat_64  = feat_64.squeeze(0)
            if feat_32.dim() == 6:  feat_32  = feat_32.squeeze(0)
        except Exception:
            feat_128 = torch.zeros(160, 3, 32, 128, 128)
            feat_64  = torch.zeros(160, 3, 64, 64, 64)
            feat_32  = torch.zeros(160, 3, 256, 32, 32)
            
        return gray_img, name_str, feat_128, feat_64, feat_32

    Dataset1.__getitem__ = patched_getitem

    img_size = (160, 192, 160)
    
    fixed_path = os.path.join(args.train_dir, "S01.delineation.skullstripped.nii.gz")
    print("Loading fixed atlas template: ", fixed_path)
    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = np.repeat(input_fixed, args.batch_size, axis=0) 
    input_fixed = torch.from_numpy(input_fixed).to(device).float()

    print("Loading fixed image large-model features...")
    fixed_sub_name = "S01.delineation.skullstripped" 
    fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
    fixed_feat_64_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
    fixed_feat_32_path = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

    try:
        fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
        fixed_feat_64 = torch.load(fixed_feat_64_path, map_location='cpu')
        fixed_feat_32 = torch.load(fixed_feat_32_path, map_location='cpu')

        if fixed_feat_128.dim() == 6: fixed_feat_128 = fixed_feat_128.squeeze(0)
        if fixed_feat_64.dim() == 6:  fixed_feat_64  = fixed_feat_64.squeeze(0)
        if fixed_feat_32.dim() == 6:  fixed_feat_32  = fixed_feat_32.squeeze(0)
    except Exception as e:
        print(f"Warning: Fixed template features load failed ({e}). Using zeros fallback.")
        fixed_feat_128 = torch.zeros(160, 3, 32, 128, 128)
        fixed_feat_64  = torch.zeros(160, 3, 64, 64, 64)
        fixed_feat_32  = torch.zeros(160, 3, 256, 32, 32)

    # 保持 FP32 float 精度
    fixed_feat_128 = fixed_feat_128.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
    fixed_feat_64 = fixed_feat_64.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
    fixed_feat_32 = fixed_feat_32.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
    fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)
    # model = VxmDense_2(
    #     img_size,
    #     wo_FeatureAdapter3D=True,
    #     wo_CSRM=args.wo_CSRM,
    #     wo_APLB=args.wo_APLB
    # )
    model = VxmDense_2(
    img_size,
    wo_FeatureAdapter3D=True,
    wo_CSRM0=args.wo_CSRM0,  
    wo_CSRM1=args.wo_CSRM1,  
    # wo_APLB=args.wo_APLB,
    wo_APLB=True,
    )
    #==================== 检查消融状态 ====================
    print("\n" + "=" * 60)
    print(" 🚀 [消融实验配置检查卡片]")
    print("  - FeatureAdapter3D 模块 : ❌ 已去掉 (固定禁用)")
    print(
        f"  - CSRM0 模块(通道注意力): {'❌ 已去掉 (Ablated)' if args.wo_CSRM0 else '✅ 已启用 (Active)'}"
    )
    print(
        f"  - CSRM1 模块(空间注意力): {'❌ 已去掉 (Ablated)' if args.wo_CSRM1 else '✅ 已启用 (Active)'}"
    )
    print("  - APLB 模块             : ❌ 已去掉 (固定禁用)")
    print("=" * 60 + "\n")
    # =====================================================
    model.to(device)
    
    opt = Adam(model.parameters(), lr=args.lr)
    
    start_epoch = 1
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            print("=> Loading checkpoint '{}'".format(args.checkpoint))
            checkpoint = torch.load(args.checkpoint, map_location=device)
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
                opt.load_state_dict(checkpoint['optimizer'])
                start_epoch = checkpoint['epoch'] + 1
                print("=> Loaded successfully. Resuming from epoch {}".format(start_epoch))
            else:
                model.load_state_dict(checkpoint)
                try:
                    epoch_num = int(os.path.splitext(os.path.basename(args.checkpoint))[0])
                    start_epoch = epoch_num + 1
                except ValueError:
                    start_epoch = 1
                print("=> Loaded weight-only checkpoint. Starting from epoch {}".format(start_epoch))
        else:
            print("=> No checkpoint found at '{}'. Training from scratch.".format(args.checkpoint))

    model.train()
    train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
    DS = Dataset1(files=train_files)
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    for i in range (start_epoch, args.epoch + 1):
        for data in DL:
            gray, name, f128, f64, f32 = data
            
            input_moving = gray.to(device).float()
            moving_feats = (f128.to(device).float(), f64.to(device).float(), f32.to(device).float())
            
            x_in = torch.cat((input_moving, input_fixed), dim=1)
            
            warped, flow = model(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
                
            # 计算损失（全程 FP32 精度）
            sim_loss = loss1.ncc_loss0(warped, input_fixed)
            grad_loss1 = loss1.gradient_loss(flow)
            
            NJ_loss_raw = loss1.NJ_loss()(flow.permute(0, 2, 3, 4, 1))
            NJ_loss = 0.0000005 * NJ_loss_raw
            
            loss = sim_loss + grad_loss1 + NJ_loss
            
            name_str = name[0] if isinstance(name, (list, tuple)) else name
            base_name_str = os.path.basename(name_str)
            
            print("i: %d name: %s loss: %f sim: %f grad: %f NJ_loss: %.8f"
                % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss1.item(), NJ_loss.item()), flush=True)                                                                                                         
            print("%d,%s,%f,%f,%f,%f"
                % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss1.item(), NJ_loss.item()), file=f)
        
            opt.zero_grad() 
            loss.backward() 
            opt.step()
            
            del x_in, warped, flow, moving_feats, f128, f64, f32, data, gray
            
        if (i % 10 == 0):
            writer.add_scalar("loss", loss.item(), i)
            writer.add_scalar("sim_loss1", sim_loss.item(), i)
            writer.add_scalar("grad_loss1", grad_loss1.item(), i)
            writer.add_scalar("NJ_loss1", NJ_loss_raw.item(), i)
        
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            checkpoint_state = {
                'epoch': i,
                'state_dict': model.state_dict(),
                'optimizer': opt.state_dict()
            }
            torch.save(checkpoint_state, save_file_name)
            
            torch.cuda.empty_cache()
            
    f.close()
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='1')
    parser.add_argument("--lr", type=float, help="learning rate", dest="lr", default=1e-4)
    parser.add_argument("--epoch", type=int, help="number of iterations", dest="epoch", default=800)
    parser.add_argument("--batch_size", type=int, help="batch_size", dest="batch_size", default=1)
    parser.add_argument("--alpha", type=float, help="regularization parameter", dest="alpha", default=1.0)
    parser.add_argument("--train_dir", type=str, help="data folder with training vols", dest="train_dir", default="/data_10T/dcy/data/LPBA/")
    parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features", dest="feature_dir", default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result30/")
    
    parser.add_argument("--model_dir", type=str, dest="model_dir", default="model/VoxelMorph_with_SAM/LPBA40_Atlas_FullModel_FP32")
    parser.add_argument("--Log_dir", type=str, dest="Log_dir", default="logs/VoxelMorph_with_SAM/LPBA40_Atlas_FullModel_FP32")
    
    parser.add_argument("--wo_FeatureAdapter3D", action="store_true", help="Ablation: without FeatureAdapter3D")
    # parser.add_argument("--wo_CSRM", action="store_true", help="Ablation: without CSRM")
    parser.add_argument("--wo_CSRM0", action="store_true", help="Ablation: without CSRM0 (通道注意力)")
    parser.add_argument("--wo_CSRM1", action="store_true", help="Ablation: without CSRM1 (空间注意力)")
    parser.add_argument("--wo_APLB", action="store_true", help="Ablation: without APLB")

    parser.add_argument("--checkpoint", type=str, help="path to latest checkpoint (default: none)", dest="checkpoint", default="")

    args = parser.parse_args()
    train(args)









# # python imports
# import os
# import glob
# import warnings
# import sys
# import argparse
# # external imports
# import torch
# import numpy as np
# import SimpleITK as sitk
# from torch.optim import Adam
# import torch.utils.data as Data
# import torch.nn.functional as F
# from torch.utils.tensorboard import SummaryWriter

# # internal imports
# import loss1
# from generators import Dataset1
# from models import VxmDense_2  # 确保是从你存放模型的 models.py 导入


# def make_dirs():
#     if not os.path.exists(args.model_dir):
#         os.makedirs(args.model_dir)
#     if not os.path.exists(args.Log_dir):
#         os.makedirs(args.Log_dir)

# def train(args):
#     args.wo_FeatureAdapter3D = True
#     make_dirs()
#     writer = SummaryWriter(args.Log_dir)
#     device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

#     # 日志文件
#     log_name = 'LPBA40-VM_with_njdloss'
#     print("log_name: ", log_name)
#     f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加 

#     # ====================================================================================
#     # 运行时动态闭包补丁（修正了兜底维度）
#     # ====================================================================================
#     feature_dir = args.feature_dir
#     original_getitem = Dataset1.__getitem__

#     def patched_getitem(self, index):
#         # 1. 运行原版的 Dataset1.__getitem__，获取图像和原始文件名
#         gray_img, name_str = original_getitem(self, index)
        
#         # 2. 从原版文件名提取出对应的特征名称
#         base_name_clean = os.path.basename(name_str).replace('.nii.gz', '')
        
#         # 3. 安全加载对应的 128、64、32 尺度 SAM 预提取特征
#         try:
#             feat_128 = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_128.pt'), map_location='cpu')
#             feat_64  = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_64.pt'), map_location='cpu')
#             feat_32  = torch.load(os.path.join(feature_dir, base_name_clean + '_src_32.pt'), map_location='cpu')
            
#             # 维度纠偏
#             if feat_128.dim() == 6: feat_128 = feat_128.squeeze(0)
#             if feat_64.dim() == 6:  feat_64  = feat_64.squeeze(0)
#             if feat_32.dim() == 6:  feat_32  = feat_32.squeeze(0)
#         except Exception:
#             # 兜底：防止 Adapter reshape 崩溃
#             feat_128 = torch.zeros(160, 3, 32, 128, 128)
#             feat_64  = torch.zeros(160, 3, 64, 64, 64)
#             feat_32  = torch.zeros(160, 3, 256, 32, 32)
            
#         return gray_img, name_str, feat_128, feat_64, feat_32

#     # 运行时内存代理替换，无侵入式注入
#     Dataset1.__getitem__ = patched_getitem
#     # ====================================================================================

#     img_size = (160, 192, 160)
    
#     fixed_path = os.path.join(args.train_dir, "S01.delineation.skullstripped.nii.gz")
#     print("Loading fixed atlas template: ", fixed_path)
#     f_img = sitk.ReadImage(fixed_path)
#     input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
#     # 根据 batch_size 复制 Fixed 模板维度
#     input_fixed = np.repeat(input_fixed, args.batch_size, axis=0) 
#     input_fixed = torch.from_numpy(input_fixed).to(device).float()   # [Batch, 1, 160, 192, 160]

#     # 🌟【修改：增加异常保护的固定模板影像大特征载入】🌟
#     print("Loading fixed image large-model features...")
#     fixed_sub_name = "S01.delineation.skullstripped" 
#     fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
#     fixed_feat_64_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
#     fixed_feat_32_path = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

#     try:
#         fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
#         fixed_feat_64 = torch.load(fixed_feat_64_path, map_location='cpu')
#         fixed_feat_32 = torch.load(fixed_feat_32_path, map_location='cpu')

#         # 维度纠偏
#         if fixed_feat_128.dim() == 6: fixed_feat_128 = fixed_feat_128.squeeze(0)
#         if fixed_feat_64.dim() == 6:  fixed_feat_64  = fixed_feat_64.squeeze(0)
#         if fixed_feat_32.dim() == 6:  fixed_feat_32  = fixed_feat_32.squeeze(0)
#     except Exception as e:
#         print(f"⚠️ Warning: Fixed template features load failed ({e}). Using zeros fallback.")
#         fixed_feat_128 = torch.zeros(160, 3, 32, 128, 128)
#         fixed_feat_64  = torch.zeros(160, 3, 64, 64, 64)
#         fixed_feat_32  = torch.zeros(160, 3, 256, 32, 32)

#     # 优化：采用 .float() 送入设备，让 autocast 机制在内部自动、安全地完成 FP16 动态转换，避免因手动强转 .half() 造成的类型错误
#     fixed_feat_128 = fixed_feat_128.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
#     fixed_feat_64 = fixed_feat_64.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
#     fixed_feat_32 = fixed_feat_32.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
#     fixed_feats = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

#     # 🌟【修改：将消融控制开关传入 VxmDense_2 中】🌟
#     model = VxmDense_2(
#         img_size,
#         wo_FeatureAdapter3D=args.wo_FeatureAdapter3D,
#         wo_CSRM=args.wo_CSRM,
#         wo_APLB=args.wo_APLB
#     )
#     model.to(device)
    
#     opt = Adam(model.parameters(), lr=args.lr)
    
#     # 🌟【修改：断点续训加载逻辑】🌟
#     start_epoch = 1
#     if args.checkpoint:
#         if os.path.exists(args.checkpoint):
#             print("=> Loading checkpoint '{}'".format(args.checkpoint))
#             checkpoint = torch.load(args.checkpoint, map_location=device)
#             if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
#                 model.load_state_dict(checkpoint['state_dict'])
#                 opt.load_state_dict(checkpoint['optimizer'])
#                 start_epoch = checkpoint['epoch'] + 1
#                 print("=> Loaded successfully. Resuming from epoch {}".format(start_epoch))
#             else:
#                 model.load_state_dict(checkpoint)
#                 try:
#                     epoch_num = int(os.path.splitext(os.path.basename(args.checkpoint))[0])
#                     start_epoch = epoch_num + 1
#                 except ValueError:
#                     start_epoch = 1
#                 print("=> Loaded weight-only checkpoint. Starting from epoch {}".format(start_epoch))
#         else:
#             print("=> No checkpoint found at '{}'. Training from scratch.".format(args.checkpoint))

#     model.train()
    
#     # 初始化混合精度 GradScaler
#     scaler = torch.cuda.amp.GradScaler()
    
#     # 扫入训练集
#     train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
#     DS = Dataset1(files=train_files) # 定义Dataset
#     print("Number of training images: ", len(DS))
#     DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
#     # 🌟 起始 epoch 改为自适应的 start_epoch
#     for i in range (start_epoch, args.epoch + 1):
#         for data in DL:
#             # 解包获取 Moving 影像、文件名以及对应的多级大特征
#             gray, name, f128, f64, f32 = data
            
#             # 将整批数据作为 input_moving 实施配准
#             input_moving = gray.to(device).float()
            
#             # 优化：采用 .float() 送入设备，让 autocast 内部自动管理高低精度转换，提升鲁棒性
#             moving_feats = (f128.to(device).float(), f64.to(device).float(), f32.to(device).float())
            
#             # 拼接输入对 [Moving, 固定模板]
#             x_in = torch.cat((input_moving, input_fixed), dim=1)
            
#             # 【显存优化】：仅将前向计算包裹在混合精度中
#             with torch.cuda.amp.autocast():
#                 warped, flow = model(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
                
#             # 【高精度计算】：外部强制强转为 float32 高精度计算损失
#             sim_loss = loss1.ncc_loss0(warped.float(), input_fixed.float())
#             grad_loss1 = loss1.gradient_loss(flow.float())
            
#             # 1. 改变流的维度为 [Batch, H, W, D, 3] 计算雅可比
#             NJ_loss_raw = loss1.NJ_loss()(flow.float().permute(0, 2, 3, 4, 1))
#             # 2. 乘上调节权重系数
#             NJ_loss = 0.0000005 * NJ_loss_raw
            
#             # 3. 汇总整体联合损失
#             loss = sim_loss + grad_loss1 + NJ_loss
            
#             # 安全提取单个样本文件名
#             name_str = name[0] if isinstance(name, (list, tuple)) else name
#             base_name_str = os.path.basename(name_str)
            
#             # 打印与记录，将 NJ_loss 的精度输出定为 %.8f 防止被舍入截断
#             print("i: %d name: %s loss: %f sim: %f grad: %f NJ_loss: %.8f"
#                   % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss1.item(), NJ_loss.item()), flush=True)                                                                                                         
#             print("%d,%s,%f,%f,%f,%f"
#                   % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss1.item(), NJ_loss.item()), file=f)
         
#             opt.zero_grad() 
#             # 配合 AMP，进行缩放反向传播与梯度更新
#             scaler.scale(loss).backward() 
#             scaler.step(opt)
#             scaler.update()
            
#             # 即刻释放 GPU 大张量缓存，保障显存纯净
#             del x_in, warped, flow, moving_feats, f128, f64, f32, data, gray
            
#         if (i % 10 == 0):
#             writer.add_scalar("loss", loss.item(), i)
#             writer.add_scalar("sim_loss1", sim_loss.item(), i)
#             writer.add_scalar("grad_loss1", grad_loss1.item(), i)
#             # 在 TensorBoard 中记录原始的折叠损失
#             writer.add_scalar("NJ_loss1", NJ_loss_raw.item(), i)
        
#             save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
#             # 🌟【修改：采用更安全的断点打包保存结构】🌟
#             checkpoint_state = {
#                 'epoch': i,
#                 'state_dict': model.state_dict(),
#                 'optimizer': opt.state_dict()
#             }
#             torch.save(checkpoint_state, save_file_name)
            
#             # 主动清空碎片
#             torch.cuda.empty_cache()
            
#     f.close()
#     writer.close()

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, help="gpu id",
#                     dest="gpu", default='1')
#     parser.add_argument("--lr", type=float, help="learning rate",
#                     dest="lr", default=1e-4)
#     parser.add_argument("--epoch", type=int, help="number of iterations",
#                     dest="epoch", default=800)
#     parser.add_argument("--batch_size", type=int, help="batch_size",
#                     dest="batch_size", default=1)
#     parser.add_argument("--alpha", type=float, help="regularization parameter",
#                     dest="alpha", default=1.0)
#     parser.add_argument("--train_dir", type=str, help="data folder with training vols",
#                     dest="train_dir", default="/data_10T/dcy/data/LPBA/")
    
#     # LPBA40 预提取大特征存储目录
#     parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features",
#                     dest="feature_dir", default="/data_10T/dcy/data/LPBA/LPBA_Inference_Result3/")
    
#     # 划分到独立的 VoxelMorph_with_SAM/LPBA40_Atlas 文件夹下，隔离不交叉
#     parser.add_argument("--model_dir", type=str, help="data folder with training vols",
#                     dest="model_dir", default="model/VoxelMorph_with_SAM/LPBA40_Atlaswo_FeatureAdapter3D")
#     parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
#                     dest="Log_dir", default="logs/VoxelMorph_with_SAM/LPBA40_Atlaswo_FeatureAdapter3D")
    
#     # 🌟【新增：消融实验控制命令行参数】🌟
#     parser.add_argument("--wo_FeatureAdapter3D", action="store_true", help="Ablation: without FeatureAdapter3D")
#     parser.add_argument("--wo_CSRM", action="store_true", help="Ablation: without CSRM")
#     parser.add_argument("--wo_APLB", action="store_true", help="Ablation: without APLB")

#     # 🌟【新增：接续训练断点权重参数（默认空，即从头开始）】🌟
#     parser.add_argument("--checkpoint", type=str, help="path to latest checkpoint (default: none)",
#                     dest="checkpoint", default="")

#     args = parser.parse_args()
#     train(args)