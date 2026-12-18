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
# import tensorboard
# from torch.utils.tensorboard import SummaryWriter
import losses
from generators import Dataset

from Networks import final_uns_net



def make_dirs():
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)
    if not os.path.exists(args.Log_dir):
        os.makedirs(args.Log_dir)
    # if not os.path.exists(args.test_result):
    #     os.makedirs(args.test_result)
            
def save_image(img, ref_img, name):
    img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
    # img = sitk.GetImageFromArray(img)
    img.SetOrigin(ref_img.GetOrigin())
    img.SetDirection(ref_img.GetDirection())
    img.SetSpacing(ref_img.GetSpacing())
    sitk.WriteImage(img, os.path.join(args.test_result, name))
    
def train(args):
    make_dirs()
    # writer = SummaryWriter(args.Log_dir)
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    # f_img = sitk.ReadImage("../data/LPBA/test/S01.delineation.skullstripped.nii.gz")
    log_name = 'LPBA40-uns_'
    print("log_name: ", log_name)
    f = open(os.path.join(args.Log_dir, log_name + ".txt"), "a")  
    
     
    # model = final_uns_net.Net(for_train=True,use_checkpoint=True)
    model = final_uns_net.Nets(for_train=True,use_checkpoint=True)
    # model = final_uns_net.TransFusionNet(for_train=True,use_global=False,use_checkpoint=True)
    model.to(device)
    # model.load_state_dict(torch.load('/model/newexperiments/LPBA40_uns/760.pth'))
    model.train()
    
    opt = Adam(model.parameters(), lr=args.lr)

    train_files = glob.glob(os.path.join(args.train_dir,'train', '*.nii.gz'))
    DS = Dataset(files=train_files) 
    print("Number of training images: ", len(DS))
    DL = Data.DataLoader(DS, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"total parameters: {total_params}")
    
    
    for i in range (1,args.epoch + 1 ):
        for data in DL:
            gray, feat_list, name = data
            
            input_moving = gray[0:1]
            input_moving = input_moving.to(device).float()
       
            input_fixed = gray[1:2]
            input_fixed = input_fixed.to(device).float()

            feat_m = [feat_list[0][0:1].to(device).float(), 
                      feat_list[1][0:1].to(device).float(), 
                      feat_list[2][0:1].to(device).float()
                      ]
            
            feat_f = [feat_list[0][1:2].to(device).float(), 
                      feat_list[1][1:2].to(device).float(), 
                      feat_list[2][1:2].to(device).float()
                      ]
            # print(f"SAM feature dtype: {feat_list[0].dtype}")
            
            flow_1,warped1= model(input_moving,input_fixed,feat_m, feat_f)

            sim_loss1 =losses.ncc_loss(warped1,input_fixed)
            grad_loss1 = losses.gradient_loss(flow_1)
            NJ_loss1 = losses.NJ_loss()(flow_1.permute(0, 2, 3, 4, 1))

            loss = sim_loss1 + grad_loss1 + 0.00001 * NJ_loss1 
            
            print("i: %d name: %s loss: %f sim: %f L2: %f njd: %f "
                  % (i, name, loss.item(), sim_loss1.item(), grad_loss1.item(),NJ_loss1.item()),flush=True)                                                                                                         
            print("%d, %s, %f, %f, %f,%f"
                  % (i, name, loss.item(), sim_loss1.item(), grad_loss1.item() ,NJ_loss1.item()),file=f)
           
            opt.zero_grad() 
            loss.backward() 
            opt.step()
            
        if (i % 10 == 0):
            save_file_name = os.path.join(args.model_dir, '%d.pth' % i)
            torch.save(model.state_dict(), save_file_name)
    f.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, help="gpu id",
                    dest="gpu", default='1')
    parser.add_argument("--lr", type=float, help="learning rate",
                    dest="lr", default=1e-4)
    parser.add_argument("--epoch", type=int, help="number of iterations",
                    dest="epoch", default=800)
    parser.add_argument("--batch_size", type=int, help="batch_size",
                    dest="batch_size", default=2)
    parser.add_argument("--alpha", type=float, help="regularization parameter",
                    dest="alpha", default=1.0)
    parser.add_argument("--train_dir", type=str, help="data folder with training vols",
                    dest="train_dir", default="../data/LPBA/")
    parser.add_argument("--model_dir", type=str, help="data folder with training vols",
                    dest="model_dir", default="/model/newexperiments/LPBA40_uns_2")
    parser.add_argument("--Log_dir", type=str, help="data folder with training vols",
                    dest="Log_dir", default="logs/newexperiments/LPBA40_uns_2")
    args = parser.parse_args()
    train(args)
