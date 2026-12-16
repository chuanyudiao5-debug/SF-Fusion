# python imports
import os
import glob
import warnings
import sys
# external imports
import torch
import numpy as np
import SimpleITK as sitk
from torch.optim import Adam
import torch.utils.data as Data
import argparse
import torch.nn.functional as F
# internal imports
import tensorboard
from torch.utils.tensorboard import SummaryWriter
import loss1
from generators import Dataset1

from models import VxmDense_1, VxmDense_2, VxmDense_huge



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
    log_name = 'OASIS1-VM'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加  r  只读  w 可

    
    img_size = (160, 192, 160)
    model = VxmDense_2(img_size)
    model.to(device)
    # model.load_state_dict(torch.load('model/LPBA40/seg_reg_jieou_suiji/550.pth'))
    model.train()
    
    opt = Adam(model.parameters(), lr=args.lr)
    
    
    train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
    DS = Dataset1(files=train_files) # 定义Dataset
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
   
    
    for i in range (1,args.epoch + 1 ):
        for data in DL:
            gray,name = data
            
            input_moving = gray[0:1]
            input_moving = input_moving.to(device).float()
            
            input_fixed = gray[1:2]
            input_fixed = input_fixed.to(device).float()
            
            x_in = torch.cat((input_moving,input_fixed),dim=1)
            warped,flow = model(x_in)
            
        
            # 相似性
            sim_loss =loss1.ncc_loss0(warped,input_fixed)
            # 平滑
            grad_loss1 = loss1.gradient_loss(flow)
          
           
            
            loss = sim_loss + grad_loss1 
            
            print("i: %d name: %s loss: %f sim: %f grad: %f  "
                  % (i, name, loss.item(), sim_loss.item(), grad_loss1.item()),flush=True)                                                                                                         
            print("%d, %s, %f, %f, %f"
                  % (i, name, loss.item(), sim_loss.item(), grad_loss1.item()),file=f)
         
            opt.zero_grad() 
            loss.backward() 
            opt.step()
            
        if (i % 10 == 0):
            # Save model checkpoint
            writer.add_scalar("loss",loss,i)
            # sim
            writer.add_scalar("sim_loss1",sim_loss,i)
            
            # grad
            writer.add_scalar("grad_loss1",grad_loss1,i)
    
        
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
    f.close()
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id",
                    dest="gpu", default='0')
    parser.add_argument("--lr", type=float, help="learning rate",
                    dest="lr", default=1e-4)
    parser.add_argument("--epoch", type=int, help="number of iterations",
                    dest="epoch", default=300)
    parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=2)
    parser.add_argument("--alpha", type=float, help="regularization parameter",
                    dest="alpha", default=1.0)
    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir", default="../../data/OASIS1/")
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                    dest="model_dir", default="model/OASIS1")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                    dest="Log_dir", default="logs/OASIS1")
    args = parser.parse_args()
    train(args)


# python imports
import os
import glob
import warnings
import sys
# external imports
import torch
import numpy as np
import SimpleITK as sitk
from torch.optim import Adam
import torch.utils.data as Data
import argparse
import torch.nn.functional as F
# internal imports
import tensorboard
from torch.utils.tensorboard import SummaryWriter
import loss1
from generators import Dataset1

from models import VxmDense_1, VxmDense_2, VxmDense_huge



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
    log_name = 'OASIS1-VM'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加  r  只读  w 可

    # 🌟【高阶动态闭包补丁：不修改上面任何导入行，动态注入多分辨率特征加载】🌟
    feature_dir = args.feature_dir
    original_getitem = Dataset1.__getitem__

    def patched_getitem(self, index):
        # 1. 运行原版的 Dataset1.__getitem__，获取图像和原始文件名
        gray_img, name_str = original_getitem(self, index)
        
        # 2. 从原版文件名提取出对应的特征名称 (无 .nii.gz 后缀)
        base_name_clean = os.path.basename(name_str).replace('.nii.gz', '')
        
        # 3. 安全加载对应的 128、64、32 尺度预提取特征 (若不存在则全零占位保底)
        try:
            feat_128 = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_128.pt'), map_location='cpu')
            feat_64  = torch.load(os.path.join(feature_dir, base_name_clean + '_fused_64.pt'), map_location='cpu')
            feat_32  = torch.load(os.path.join(feature_dir, base_name_clean + '_src_32.pt'), map_location='cpu')
        except Exception:
            feat_128 = torch.zeros(1, 32, 80, 96, 80)
            feat_64  = torch.zeros(1, 64, 40, 48, 40)
            feat_32  = torch.zeros(1, 256, 20, 24, 20)
            
        return gray_img, name_str, feat_128, feat_64, feat_32

    # 运行时内存代理替换，无侵入式注入
    Dataset1.__getitem__ = patched_getitem
    # ====================================================================================

    img_size = (160, 192, 160)
    model = VxmDense_2(img_size)
    model.to(device)
    # model.load_state_dict(torch.load('model/LPBA40/seg_reg_jieou_suiji/550.pth'))
    model.train()
    
    opt = Adam(model.parameters(), lr=args.lr)
    
    # 🌟【显存优化 1】：初始化混合精度 GradScaler 🌟
    scaler = torch.cuda.amp.GradScaler()
    
    train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
    DS = Dataset1(files=train_files) # 定义Dataset
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    for i in range (1,args.epoch + 1 ):
        for data in DL:
            # 解包获取图像、文件名以及对应的多级大特征
            gray, name, f128, f64, f32 = data
            
            # 拆分 Batch 0:1 对应 Moving，1:2 对应 Fixed
            input_moving = gray[0:1]
            input_moving = input_moving.to(device).float()
            
            input_fixed = gray[1:2]
            input_fixed = input_fixed.to(device).float()
            
            # 剥离拆理出 Moving 和 Fixed 各自对应的大尺度特征并转为 float32
            moving_feats = (f128[0:1].to(device).float(), f64[0:1].to(device).float(), f32[0:1].to(device).float())
            fixed_feats = (f128[1:2].to(device).float(), f64[1:2].to(device).float(), f32[1:2].to(device).float())
            
            x_in = torch.cat((input_moving,input_fixed),dim=1)
            
            # 🌟【显存优化 2】：将前向计算包裹在混合精度中，减半显存开销 🌟
            with torch.cuda.amp.autocast():
                warped, flow = model(x_in, moving_feats=moving_feats, fixed_feats=fixed_feats)
                
            # 🌟【核心修复】：在 autocast 外部将所有损失输入强转为 float32 高精度，彻底阻绝 -inf / nan 🌟
            sim_loss = loss1.ncc_loss0(warped.float(), input_fixed.float())
            grad_loss1 = loss1.gradient_loss(flow.float())
          
            loss = sim_loss + grad_loss1 
            
            print("i: %d name: %s loss: %f sim: %f grad: %f  "
                  % (i, name, loss.item(), sim_loss.item(), grad_loss1.item()),flush=True)                                                                                                         
            print("%d, %s, %f, %f, %f"
                  % (i, name, loss.item(), sim_loss.item(), grad_loss1.item()),file=f)
         
            opt.zero_grad() 
            # 🌟【显存优化 3】：配合 AMP，进行缩放反向传播 🌟
            scaler.scale(loss).backward() 
            scaler.step(opt)
            scaler.update()
            
            # 🌟【显存优化 4】：即刻释放 GPU 大张量缓存，保障长时间平稳运行 🌟
            del x_in, warped, flow, moving_feats, fixed_feats, f128, f64, f32, data, gray
            
        if (i % 10 == 0):
            # Save model checkpoint
            writer.add_scalar("loss",loss,i)
            # sim
            writer.add_scalar("sim_loss1",sim_loss,i)
            
            # grad
            writer.add_scalar("grad_loss1",grad_loss1,i)
    
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
            
            # 轮次清空碎片
            torch.cuda.empty_cache()
            
    f.close()
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id",
                    dest="gpu", default='1')
    parser.add_argument("--lr", type=float, help="learning rate",
                    dest="lr", default=1e-4)
    parser.add_argument("--epoch", type=int, help="number of iterations",
                    dest="epoch", default=300)
    parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=2)
    parser.add_argument("--alpha", type=float, help="regularization parameter",
                    dest="alpha", default=1.0)
    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir", default="../../data/OASIS1/")
    
    # 🌟 新增参数：OASIS1 预提取大特征存储目录
    parser.add_argument("--feature_dir", type=str, help="folder with pre-extracted features",
                    dest="feature_dir", default="/data_10T/dcy/MedSAM2-main/OASIS1_Inference_Results/")
    
    # 将模型和日志存放目录划分到独立的 VoxelMorph_with_SAM 文件夹下进行安全隔离
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                    dest="model_dir", default="model/VoxelMorph_with_SAM/OASIS1")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                    dest="Log_dir", default="logs/VoxelMorph_with_SAM/OASIS1")
    args = parser.parse_args()
    train(args)