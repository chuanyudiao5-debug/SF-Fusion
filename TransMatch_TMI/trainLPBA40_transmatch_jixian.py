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

    # 日志文件 ( 修改日志名称以作区分)
    log_name = 'LPBA40-transmatch_fixed_atlas'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加
     
    model = TransMatch(args)
    model.to(device)
    
    # 🌟 提示：由于训练任务从“两两配对”变为了“固定模板配准”，强烈建议从头训练。
    # 如果从头训练，请注释掉下面这行加载 370.pth 旧两两配对权重的代码。
    # model.load_state_dict(torch.load('model/LPBA40_1l2/370.pth'))
    model.train()
    
    STN = SpatialTransformer(mode='bilinear')
    STN.to(device)
    STN.train()
    
    opt = Adam(model.parameters(), lr=args.lr)

    # 【修改 1：在循环外部，一次性加载固定的 Atlas 模板影像（如 S01）】
    fixed_path = os.path.join(args.train_dir, "S01.delineation.skullstripped.nii.gz")
    print("Loading fixed atlas template: ", fixed_path)
    f_img = sitk.ReadImage(fixed_path)
    input_fixed_np = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
    # 根据 batch_size 复制固定模板的 Batch 维度并转换为 Tensor
    input_fixed_np = np.repeat(input_fixed_np, args.batch_size, axis=0) 
    input_fixed = torch.from_numpy(input_fixed_np).to(device).float()   # [Batch, 1, 160, 192, 160]
    
    train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
    DS = Dataset1(files=train_files) # 定义Dataset
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    sim_loss_fn = losses.ncc_loss if args.sim_loss == "ncc" else losses.mse_loss
    grad_loss_fn = losses.gradient_loss
    
    # 【新增修改 2：正确实例化 NJ_loss 类，避开调用类名引发的 TypeError】
    njd_loss_fn = losses.NJ_loss()
    
    # 【修改 3：如果从头训练固定模板配准，循环起点建议设置为 1】
    for i in range(1, args.n_iter + 1):
        for data in DL:
            gray, name = data
            
            # 【修改 4：在固定模板模式下，整批读入的 gray 直接就是 input_moving】
            input_moving = gray.to(device).float()

            flow_m2f = model(input_moving, input_fixed)  #  传入固定的 input_fixed 模板
            m2f = STN(input_moving, flow_m2f)
            
            sim_loss = sim_loss_fn(m2f, input_fixed)
            grad_loss = grad_loss_fn(flow_m2f)
            
            #【新增修改 5：计算雅可比行列式正则（NJ_loss），并应用 5e-7 约束强度】
            njd_loss_raw = njd_loss_fn(flow_m2f.permute(0, 2, 3, 4, 1))
            njd_loss = 0.0000005 * njd_loss_raw

            # 汇总总损失
            loss = sim_loss + args.alpha * grad_loss + njd_loss
            
            # 安全提取单个样本文件名
            name_str = name[0] if isinstance(name, (list, tuple)) else name
            base_name_str = os.path.basename(name_str)
            
            # 【新增修改 6：在日志与控制台中同步打印与记录 NJ_loss，并保留 8 位小数】
            print("i: %d name: %s loss: %f sim: %f grad: %f NJ_loss: %.8f"
                  % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), njd_loss.item()), flush=True)                                                                                                         
            print("%d, %s, %f, %f, %f, %f" 
                  % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), njd_loss.item()), file=f)
            
            opt.zero_grad() 
            loss.backward() 
            opt.step()
            
        if (i % 10 == 0):
            # Save model checkpoint
            writer.add_scalar("loss", loss, i)
            writer.add_scalar("sim_loss", sim_loss, i)
            writer.add_scalar("grad_loss", grad_loss, i)
            writer.add_scalar("NJ_loss1", njd_loss_raw, i)
        
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
    f.close()
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id",
                    dest="gpu", default='1')
    parser.add_argument("--lr", type=float, help="learning rate",
                    dest="lr", default=1e-4)
    parser.add_argument("--n_iter", type=int, help="number of iterations",
                    dest="n_iter", default=800)
    parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=1)
    parser.add_argument("--alpha", type=float, help="regularization parameter",
                    dest="alpha", default=1.0)
    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir", default="/home/chaosuan/dcy/data/LPBA/")
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                    dest="model_dir", default="model/LPBA40_fixed_atlas_jiixan")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                    dest="Log_dir", default="logs/LPBA40_fixed_atlas_jixian")
    parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
                    dest="sim_loss", default='ncc')
    args = parser.parse_args()
    train(args)