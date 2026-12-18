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
# # from natsort import natsorted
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
#     log_name = 'OASIS1-transmatch'
#     print("log_name: ", log_name)
#     f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加  r  只读  w 可
     
#     model = TransMatch(args)
#     model.to(device)
#     model.load_state_dict(torch.load('model/OASIS1/60.pth',map_location='cuda:1'))
#     model.train()
    
#     STN = SpatialTransformer(mode='bilinear')
#     STN.to(device)
#     STN.train()
    
#     opt = Adam(model.parameters(), lr=args.lr)

    
#     train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
#     DS = Dataset1(files=train_files) # 定义Dataset
#     print("Number of training images: ", len(DS))
#     DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
#     sim_loss_fn = losses.ncc_loss if args.sim_loss == "ncc" else losses.mse_loss
#     grad_loss_fn = losses.gradient_loss
   
    
#     for i in range (61,args.n_iter + 1 ):
#         for data in DL:
#             gray,name = data
            
#             input_moving = gray[0:1]
#             input_moving = input_moving.to(device).float()
            
#             input_fixed = gray[1:2]
#             input_fixed = input_fixed.to(device).float()

#             flow_m2f = model(input_moving, input_fixed)
#             m2f = STN(input_moving, flow_m2f)
            
#             sim_loss = sim_loss_fn(m2f, input_fixed)
#             grad_loss = grad_loss_fn(flow_m2f)
          

#             loss = sim_loss + args.alpha * grad_loss 
            
#             print("i: %d name: %s loss: %f sim: %f grad: %f"
#                   % (i, name, loss.item(), sim_loss.item(), grad_loss.item()),flush=True)                                                                                                         
#             print("%d, %s, %f, %f, %f" % (i, name, loss.item(), sim_loss.item(), grad_loss.item()), file=f)
            
#             opt.zero_grad() 
#             loss.backward() 
#             opt.step()
            
#         if (i % 10 == 0):
#             # Save model checkpoint
#             writer.add_scalar("loss",loss,i)
#             # sim
#             writer.add_scalar("sim_loss",sim_loss,i)
#             # grad
#             writer.add_scalar("grad_loss",grad_loss,i)
          
        
#             save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
#             torch.save(model.state_dict(), save_file_name)
#     f.close()
#     writer.close()

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--gpu", type=str, help="gpu id",
#                     dest="gpu", default='1')
#     parser.add_argument("--lr", type=float, help="learning rate",
#                     dest="lr", default=4e-4)
#     parser.add_argument("--n_iter", type=int, help="number of iterations",
#                     dest="n_iter", default=300)
#     parser.add_argument("--batch_size", type=int, help="batch_size",
#                     dest="batch_size", default=2)
#     parser.add_argument("--alpha", type=float, help="regularization parameter",
#                     dest="alpha", default=1.0)

#     parser.add_argument("--train_dir", type=str, help="data folder with training vols",
#                     dest="train_dir", default="../../data/OASIS1/")
#     parser.add_argument("--model_dir", type=str, help="data folder with training vols",
#                     dest="model_dir", default="model/OASIS1")
#     parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
#                     dest="Log_dir", default="logs/OASIS1")
#     parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
#                     dest="sim_loss", default='ncc')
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
    log_name = 'OASIS1-transmatch_fixed_njd'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")   # a 可追加  r  只读  w 可
     
    model = TransMatch(args)
    model.to(device)
    # 🌟🌟🌟【优化：将 map_location 设为自适应的 device，避免设备写死报错】🌟🌟🌟
    # model.load_state_dict(torch.load('model/OASIS1/60.pth', map_location=device))
    model.train()
    
    STN = SpatialTransformer(mode='bilinear')
    STN.to(device)
    STN.train()
    
    opt = Adam(model.parameters(), lr=args.lr)

    # 🌟🌟🌟【修改 1：载入 OASIS1 固定的标杆模板影像】🌟🌟🌟
    fixed_path = os.path.join(args.train_dir, "OAS1_0001_MR1_mpr_n4_anon_111_t88_masked_gfc.nii.gz")
    print("Loading fixed atlas template: ", fixed_path)
    f_img = sitk.ReadImage(fixed_path)
    input_fixed_np = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]   # (1, 1, 160, 192, 160)
    # 根据 batch_size 复制 Fixed 维度并转为 Tensor
    input_fixed_np = np.repeat(input_fixed_np, args.batch_size, axis=0) 
    input_fixed = torch.from_numpy(input_fixed_np).to(device).float()   # [Batch, 1, 160, 192, 160]
    
    train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
    DS = Dataset1(files=train_files) # 定义Dataset
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    sim_loss_fn = losses.ncc_loss if args.sim_loss == "ncc" else losses.mse_loss
    grad_loss_fn = losses.gradient_loss
   
    # 保持断点续训：从第 61 轮继续
    for i in range (61,args.n_iter + 1 ):
        for data in DL:
            gray, name = data
            
            # 🌟🌟🌟【修改 2：在固定模板设置下，无需一拆为二，直接将整批数据作为 input_moving】🌟🌟🌟
            input_moving = gray.to(device).float()

            flow_m2f = model(input_moving, input_fixed)
            m2f = STN(input_moving, flow_m2f)
            
            sim_loss = sim_loss_fn(m2f, input_fixed)
            grad_loss = grad_loss_fn(flow_m2f)
          
            # 🌟🌟🌟【修改 3：直接进行函数式调用计算 NJD 损失，应用 5e-7 约束强度】🌟🌟🌟
            njd_loss_raw = losses.NJ_loss(flow_m2f.permute(0, 2, 3, 4, 1))
            njd_loss = 0.0000005 * njd_loss_raw

            # 汇总总损失
            loss = sim_loss + args.alpha * grad_loss + njd_loss
            
            # 安全提取单个样本文件名并处理
            name_str = name[0] if isinstance(name, (list, tuple)) else name
            base_name_str = os.path.basename(name_str)
            
            # 🌟🌟🌟【修改 4：在日志中同步打印与记录 NJ_loss，并保留 8 位小数】🌟🌟🌟
            print("i: %d name: %s loss: %f sim: %f grad: %f NJ_loss: %.8f"
                  % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), njd_loss.item()), flush=True)                                                                                                         
            print("%d, %s, %f, %f, %f, %f" 
                  % (i, base_name_str, loss.item(), sim_loss.item(), grad_loss.item(), njd_loss.item()), file=f)
            
            opt.zero_grad() 
            loss.backward() 
            opt.step()
            
        if (i % 10 == 0):
            # Save model checkpoint
            writer.add_scalar("loss",loss,i)
            writer.add_scalar("sim_loss",sim_loss,i)
            writer.add_scalar("grad_loss",grad_loss,i)
            # 🌟🌟🌟【修改 5：在 TensorBoard 中记录原始（未进行 5e-7 缩放）的折叠损失】🌟🌟🌟
            writer.add_scalar("NJ_loss1", njd_loss_raw, i)
        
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
    parser.add_argument("--n_iter", type=int, help="number of iterations",
                    dest="n_iter", default=300)
    # 🌟🌟🌟【修改 6：固定模板配准通常将默认 batch_size 设为 1，保持显存纯净并对齐其他基线】🌟🌟🌟
    parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=1)
    parser.add_argument("--alpha", type=float, help="regularization parameter",
                    dest="alpha", default=1.0)

    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir", default="/dcydata/data/OASIS1/")
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                    dest="model_dir", default="model/OASIS1_TransMatch_jixain")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                    dest="Log_dir", default="logs/OASIS1_TransMatch_jixain")
    parser.add_argument("--sim_loss", type=str, help="image similarity loss: mse or ncc",
                    dest="sim_loss", default='ncc')
    args = parser.parse_args()
    train(args)