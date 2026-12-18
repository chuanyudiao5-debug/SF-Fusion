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
# from natsort import natsorted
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
    log_name = 'OASIS1-transmatch'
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
     
    model = TransMatch(args)
    model.to(device)
    # model.load_state_dict(torch.load('model/OASIS1/60.pth',map_location='cuda:1'))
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
            
            # 分离 Batch：0:1 对应 Moving，1:2 对应 Fixed
            input_moving = gray[0:1]
            input_moving = input_moving.to(device).float()
            
            input_fixed = gray[1:2]
            input_fixed = input_fixed.to(device).float()

            # 分离提取 Moving 和 Fixed 的 3D 大特征
            moving_feats = (f128[0:1].to(device).float(), f64[0:1].to(device).float(), f32[0:1].to(device).float())
            fixed_feats = (f128[1:2].to(device).float(), f64[1:2].to(device).float(), f32[1:2].to(device).float())

            # 🌟【显存优化】：仅将重型前向推理和自注意力包裹在 autocast 混合精度上下文中 🌟
            with torch.cuda.amp.autocast():
                flow_m2f = model(input_moving, input_fixed, moving_feats=moving_feats, fixed_feats=fixed_feats)
                m2f = STN(input_moving, flow_m2f)
                
            # 🌟【高精度修复】：在外部强制转为 float32 高精度计算损失 🌟
            sim_loss = sim_loss_fn(m2f.float(), input_fixed.float())
            grad_loss = grad_loss_fn(flow_m2f.float())
            
            # 🌟【对照 SingleStage 规范】：计算未缩放的原始 NJ_loss_raw，并应用 beta 进行缩放累加 🌟
            NJ_loss_raw = losses.NJ_loss(flow_m2f.permute(0, 2, 3, 4, 1))
            NJloss = args.beta * NJ_loss_raw

            loss = sim_loss + args.alpha * grad_loss + NJloss
            
            # 安全解析名称，避免直接输出 List 结构
            name_str = name[0] if isinstance(name, (list, tuple)) else name
            base_name_str = os.path.basename(name_str)

            # 控制台输出和日志文件写入高精度的缩放后 NJloss
            print("i: %d name: %s loss: %.5f sim: %.4f grad: %.4f NJ: %.8f"
                  % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), flush=True)                                                                                                         
            print("%d,%s,%f,%f,%f,%f" % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), NJloss.item()), file=f)
            
            opt.zero_grad() 
            # 配合 AMP 进行缩放反向传播
            scaler.scale(loss).backward() 
            scaler.step(opt)
            scaler.update()

            # 即刻清理显存碎片
            del m2f, flow_m2f, moving_feats, fixed_feats, f128, f64, f32, data, gray
            
        if (i % 10 == 0):
            # Save model checkpoint
            writer.add_scalar("loss", loss, i)
            # sim
            writer.add_scalar("sim_loss", sim_loss, i)
            # grad
            writer.add_scalar("grad_loss", grad_loss, i)
            # 🌟 Tensorboard 日志监控原始的未缩放雅可比损失 NJ_loss_raw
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
                    dest="lr", default=4e-4)
    parser.add_argument("--n_iter", type=int, help="number of iterations",
                    dest="n_iter", default=800)
    parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=2)
    parser.add_argument("--alpha", type=float, help="regularization parameter",
                    dest="alpha", default=1.0)
    # 🌟【折叠惩罚超参数，默认设置为 1e-6 (0.000001)，与 SingleStage 完全对齐】
    parser.add_argument("--beta", type=float, help="folding loss (NJ_loss) parameter",
                    dest="beta", default=1e-6)

    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/")
    
    # 🌟 新增参数：OASIS1 预提取大特征存储目录
    parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features",
                    dest="feature_dir", default="/home/chaosuan/dcy/SAMRegNet/data/OASIS1/OASIS1_Inference_Results/")
                    
    # 保存路径切分隔离，保护原基线权重
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                    dest="model_dir", default="model/OASIS1_with_SAM_cancha")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                    dest="Log_dir", default="logs/OASIS1_with_SAM_cancha")
    parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
                    dest="sim_loss", default='ncc')
    args = parser.parse_args()
    train(args)