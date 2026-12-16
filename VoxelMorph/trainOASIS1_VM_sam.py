# python imports
import os
import glob
import warnings
import sys
import argparse
import re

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

warnings.filterwarnings("ignore", category=UserWarning)


def make_dirs():
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir, exist_ok=True)
    if not os.path.exists(args.Log_dir):
        os.makedirs(args.Log_dir, exist_ok=True)


def train(args):
    make_dirs()
    writer = SummaryWriter(args.Log_dir)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')

    # 日志文件名对齐 OASIS1
    log_name = 'OASIS1-VM_with_njdloss_Atlas_0001'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")

    # ====================================================================================
    # 🌟【高阶动态闭包补丁：双重兼容 .nii.gz/.nii 与维度纠偏】🌟
    # ====================================================================================
    feature_dir = args.feature_dir
    original_getitem = Dataset1.__getitem__

    def patched_getitem(self, index):
        gray_img, name_str = original_getitem(self, index)
        base_name_clean = os.path.basename(name_str).replace('.nii.gz', '').replace('.nii', '')
        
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
    # ====================================================================================

    img_size = (160, 192, 160)
    
    # 🌟 1. 载入指定的固定 Atlas 模板影像（OAS1_0457）
    fixed_path = os.path.join(args.train_dir, "train", args.atlas_name)
    if not os.path.exists(fixed_path):
        fixed_path = os.path.join(args.train_dir, args.atlas_name)
        
    print("Loading fixed atlas template: ", fixed_path)
    f_img = sitk.ReadImage(fixed_path)
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
    input_fixed = np.repeat(input_fixed, args.batch_size, axis=0) 
    input_fixed = torch.from_numpy(input_fixed).to(device).float()

    # 🌟 2. 动态载入 OAS1_0457 模板影像的大模型特征
    print("Loading fixed image large-model features...")
    fixed_sub_name = args.atlas_name.replace('.nii.gz', '').replace('.nii', '')
    fixed_feat_128_path = os.path.join(args.feature_dir, fixed_sub_name + '_fused_128.pt')
    fixed_feat_64_path  = os.path.join(args.feature_dir, fixed_sub_name + '_fused_64.pt')
    fixed_feat_32_path  = os.path.join(args.feature_dir, fixed_sub_name + '_src_32.pt')

    try:
        fixed_feat_128 = torch.load(fixed_feat_128_path, map_location='cpu')
        fixed_feat_64  = torch.load(fixed_feat_64_path, map_location='cpu')
        fixed_feat_32  = torch.load(fixed_feat_32_path, map_location='cpu')

        if fixed_feat_128.dim() == 6: fixed_feat_128 = fixed_feat_128.squeeze(0)
        if fixed_feat_64.dim() == 6:  fixed_feat_64  = fixed_feat_64.squeeze(0)
        if fixed_feat_32.dim() == 6:  fixed_feat_32  = fixed_feat_32.squeeze(0)
    except Exception as e:
        print(f"⚠️ Warning: Fixed template features load failed ({e}). Using zeros fallback.")
        fixed_feat_128 = torch.zeros(160, 3, 32, 128, 128)
        fixed_feat_64  = torch.zeros(160, 3, 64, 64, 64)
        fixed_feat_32  = torch.zeros(160, 3, 256, 32, 32)

    fixed_feat_128 = fixed_feat_128.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
    fixed_feat_64  = fixed_feat_64.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
    fixed_feat_32  = fixed_feat_32.unsqueeze(0).expand(args.batch_size, -1, -1, -1, -1, -1).to(device).float()
    fixed_feats    = (fixed_feat_128, fixed_feat_64, fixed_feat_32)

    # 🌟 3. 模型实例化（支持消融命令行参数控制，默认全开启）
    model = VxmDense_2(
        img_size,
        wo_FeatureAdapter3D=args.wo_FeatureAdapter3D,
        wo_CSRM0=args.wo_CSRM0,  
        wo_CSRM1=args.wo_CSRM1,  
        wo_APLB=args.wo_APLB,
    )

    #==================== 检查模型配置状态 ====================
    print("\n" + "=" * 60)
    print(" 🚀 [模型配置状态卡片]")
    print(f"  - FeatureAdapter3D 模块 : {'❌ 已去掉 (Ablated)' if args.wo_FeatureAdapter3D else '✅ 已启用 (Active)'}")
    print(f"  - CSRM0 模块(通道注意力): {'❌ 已去掉 (Ablated)' if args.wo_CSRM0 else '✅ 已启用 (Active)'}")
    print(f"  - CSRM1 模块(空间注意力): {'❌ 已去掉 (Ablated)' if args.wo_CSRM1 else '✅ 已启用 (Active)'}")
    print(f"  - APLB 模块 (双通道加权): {'❌ 已去掉 (Ablated)' if args.wo_APLB else '✅ 已启用 (Active)'}")
    print("=" * 60 + "\n")
    # =====================================================
    model.to(device)
    
    opt = Adam(model.parameters(), lr=args.lr)
    
    # 🌟 4. 断点恢复机制（修复了优化器状态加载）
    start_epoch = 1
    if args.checkpoint and args.checkpoint.lower() != "false" and os.path.exists(args.checkpoint):
        print("=> Loading checkpoint '{}'".format(args.checkpoint))
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
            if 'optimizer' in checkpoint:
                opt.load_state_dict(checkpoint['optimizer'])
                print("=> Optimizer state loaded successfully.")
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

    model.train()

    # 🌟 5. 读取 OASIS1 训练文件（兼容 .nii.gz 和 .nii）
    train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii.gz'))
    if len(train_files) == 0:
        train_files = glob.glob(os.path.join(args.train_dir, 'train', '*.nii'))

    DS = Dataset1(files=train_files)
    print("Number of OASIS1 training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    # 🌟 6. 训练主循环
    for i in range(start_epoch, args.epoch + 1):
        running_loss = 0.0
        running_sim = 0.0
        running_grad = 0.0
        running_njd = 0.0
        steps = 0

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
            NJ_loss = 0.0000005 * NJ_loss_raw  # 论文设定平衡权重 5e-7
            
            loss = sim_loss + args.alpha * grad_loss1 + NJ_loss
            
            opt.zero_grad() 
            loss.backward() 
            opt.step()

            # 统计指标
            l_val = loss.item()
            s_val = sim_loss.item()
            g_val = grad_loss1.item()
            nj_val = NJ_loss_raw.item()

            running_loss += l_val
            running_sim += s_val
            running_grad += g_val
            running_njd += nj_val
            steps += 1

            name_str = name[0] if isinstance(name, (list, tuple)) else name
            base_name_str = os.path.basename(name_str)
            
            print("i: %d name: %s loss: %f sim: %f grad: %f NJ_loss: %.8f"
                % (i, base_name_str, l_val, s_val, g_val, NJ_loss.item()), flush=True)                                                                                                         
            print("%d,%s,%f,%f,%f,%f"
                % (i, base_name_str, l_val, s_val, g_val, NJ_loss.item()), file=f)
            
            del x_in, warped, flow, moving_feats, f128, f64, f32, data, gray
            del loss, sim_loss, grad_loss1, NJ_loss, NJ_loss_raw
            
        # 🌟 7. TensorBoard 记录整个 Epoch 平均值并保存权重
        if (i % 10 == 0) and steps > 0:
            avg_loss = running_loss / steps
            avg_sim  = running_sim / steps
            avg_grad = running_grad / steps
            avg_njd  = running_njd / steps

            writer.add_scalar("loss", avg_loss, i)
            writer.add_scalar("sim_loss1", avg_sim, i)
            writer.add_scalar("grad_loss1", avg_grad, i)
            writer.add_scalar("NJ_loss1", avg_njd, i)
        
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
    parser = argparse.ArgumentParser(description="Train VoxelMorph with SAM on OASIS1 (Atlas 0457)")
    
    # 基础训练参数（完全对齐论文对 OASIS1 的设置）
    parser.add_argument("--gpu", type=str, help="gpu id", dest="gpu", default='0')
    parser.add_argument("--lr", type=float, help="learning rate", dest="lr", default=1e-4)
    parser.add_argument("--epoch", type=int, help="number of iterations for OASIS1", dest="epoch", default=300)
    parser.add_argument("--batch_size", type=int, help="batch_size", dest="batch_size", default=1)
    parser.add_argument("--alpha", type=float, help="regularization parameter", dest="alpha", default=1.0)
    
    # 🌟 OASIS1 真实路径设置
    parser.add_argument("--train_dir", type=str, help="OASIS1 data root folder", dest="train_dir", default="/data_10T/dcy/data/OASIS1_MY/")
    parser.add_argument("--feature_dir", type=str, help="OASIS1 SAM features folder", dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
    
    parser.add_argument("--model_dir", type=str, dest="model_dir", default="model/VoxelMorph_with_SAM/OASIS1_Atlas_0457_FullModel")
    parser.add_argument("--Log_dir", type=str, dest="Log_dir", default="logs/VoxelMorph_with_SAM/OASIS1_Atlas_0457_FullModel")
    
    # 🌟 指定的固定 Atlas 模板图像
    parser.add_argument("--atlas_name", type=str, help="fixed atlas template filename", dest="atlas_name", default="OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
    
    # 消融开关（默认全部为 False，即完整模型默认开启所有模块；如果要消融加上参数即可）
    parser.add_argument("--wo_FeatureAdapter3D", action="store_true", help="Ablation: without FeatureAdapter3D")
    parser.add_argument("--wo_CSRM0", action="store_true", help="Ablation: without CSRM0 (通道注意力)")
    parser.add_argument("--wo_CSRM1", action="store_true", help="Ablation: without CSRM1 (空间注意力)")
    parser.add_argument("--wo_APLB", action="store_true", help="Ablation: without APLB")

    parser.add_argument("--checkpoint", type=str, help="path to latest checkpoint (default: none)", dest="checkpoint", default="")

    args = parser.parse_args()
    train(args)









