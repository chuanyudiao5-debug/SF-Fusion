
# python imports
import os
import glob
# external imports
import torch
import numpy as np
import time
import SimpleITK as sitk
# internal imports
from write_excel import *
import argparse
import losses
import re
from Networks import final_semi_net





def dice_gpu(vol1, vol2, labels=None, nargout=1):
    if labels is None:
        vol1_np = vol1.cpu().numpy()
        vol2_np = vol2.cpu().numpy()
        labels = np.unique(np.concatenate((vol1_np, vol2_np)))
        labels = np.delete(labels, np.where(labels == 0))  # remove background

    if len(labels) == 0:
        return torch.tensor(0.0, device=vol1.device)

    labels = torch.tensor(labels, device=vol1.device)
    dicem = torch.zeros(len(labels), device=vol1.device, dtype=torch.float)

    epsilon = torch.finfo(torch.float32).eps

    for idx, lab in enumerate(labels):
        vol1l = (vol1 == lab)
        vol2l = (vol2 == lab)
        top = 2 * torch.sum(vol1l & vol2l, dtype=torch.float)
        bottom = torch.sum(vol1l, dtype=torch.float) + torch.sum(vol2l, dtype=torch.float)
        bottom = torch.max(bottom, torch.tensor(epsilon, device=vol1.device))
        dicem[idx] = top / bottom

    if nargout == 1:
        return dicem
    else:
        return (dicem, labels)


def Dice(vol1, vol2, labels=None, nargout=1):
    
    if labels is None:
        labels = np.unique(np.concatenate((vol1, vol2)))
        labels = np.delete(labels, np.where(labels == 0))  # remove background

    if len(labels)==0:
        return 0.0
        
    dicem = np.zeros(len(labels))
    for idx, lab in enumerate(labels):
        vol1l = vol1 == lab
        vol2l = vol2 == lab
        top = 2 * np.sum(np.logical_and(vol1l, vol2l))
        bottom = np.sum(vol1l) + np.sum(vol2l)
        bottom = np.maximum(bottom, np.finfo(float).eps)  # add epsilon.
        dicem[idx] = top / bottom

    if nargout == 1:
        # return np.mean(dicem)
        return dicem
    else:
        return (dicem, labels)




def NJD(flow):

    D_y = (flow[:, 1:, :-1, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_x = (flow[:, :-1, 1:, :-1, :] - flow[:, :-1, :-1, :-1, :])
    D_z = (flow[:, :-1, :-1, 1:, :] - flow[:, :-1, :-1, :-1, :])
    D1 = (D_x[..., 0] + 1) * ((D_y[..., 1] + 1) * (D_z[..., 2] + 1) - D_z[..., 1] * D_y[..., 2])
    D2 = (D_x[..., 1]) * (D_y[..., 0] * (D_z[..., 2] + 1) - D_y[..., 2] * D_x[..., 0])
    D3 = (D_x[..., 2]) * (D_y[..., 0] * D_z[..., 1] - (D_y[..., 1] + 1) * D_z[..., 0])
    Ja_value = D1-D2+D3
    
    return np.sum(Ja_value<0)

def make_dirs():
    if not os.path.exists(args.test_result):
        os.makedirs(args.test_result)
    

def save_image(img, ref_img, name):
    img = sitk.GetImageFromArray(img[0, 0, ...].cpu().detach().numpy())
    # img = sitk.GetImageFromArray(img)
    img.SetOrigin(ref_img.GetOrigin())
    img.SetDirection(ref_img.GetDirection())
    img.SetSpacing(ref_img.GetSpacing())
    sitk.WriteImage(img, os.path.join(args.test_result, name))

model_dir = 'model/newexperiments/OASIS3_semi/'

def test(model_name,args):
    
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    f_img = sitk.ReadImage("../data/OASIS3/133/OAS30981_MR_d0074-reorient-n3-stripped-n3.nii.gz")
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
    f_seg = sitk.ReadImage(os.path.join('../data/OASIS3/133', "OAS30981_MR_d0074-iBEAT-parcellation.nii.gz"))
    fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
    fixed_label = torch.from_numpy(fixed_label).to(device).float()

    
    test_file_lst = glob.glob(os.path.join('../data/OASIS3/133/image_49', "*.nii.gz"))
    print("The number of test data: ", len(test_file_lst))
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
    for a in range(0,model_num):
        current_model = sorted_models[a]
        print('current model and i: ', current_model)
        
         # prepare model
        model = final_semi_net.Net(for_train=False)
        model.load_state_dict(torch.load(current_model,map_location='cuda:1'))
        model.to(device)
        model.eval()
        
        # transfer model
        STN_img = final_semi_net.SpatialTransformer_block(mode='bilinear')  
        STN_img.to(device)
        STN_img.eval()
        
        STN_label = final_semi_net.SpatialTransformer_block(mode='nearest')  
        STN_label.to(device)
        STN_label.eval()
        
        Dice_result = [] 
        csf_result = []
        gm_result = []
        wm_result = []
        NJD_result = []
        Runtime_result = []
        
        for file in test_file_lst:
            name = os.path.split(file)[1]
            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()
            
            label_file = glob.glob(os.path.join('../data/OASIS3/133/28label_49', name[:17] + "*"))[0]
            input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()   
            
            t = time.time()
            with torch.no_grad():
                flow_1,pre_mov,pre_fix = model(input_moving,input_fixed,torch.zeros(1).to(device))
            Runtime_val = time.time() - t
            
            warp_label = STN_label(input_label, flow_1)
            warp_seg = warp_label.detach().cpu().numpy().squeeze()
            fix_seg = fixed_label.detach().cpu().numpy().squeeze()
            
            Dice_val = Dice(warp_seg, fix_seg)
            Dice_result.append(Dice_val)    
            print('mov:',name)
            
            b = [np.mean(Dice_result,axis=0)]           
            write_excel_xls_append('excel/OAS3-28label-DAFF-Net.xlsx',b)
            print('111')
            
        
if __name__ == "__main__":
    
        get_models = glob.glob(model_dir + '140.pth')
        parser = argparse.ArgumentParser()
        parser.add_argument("--gpu", type=str, help="gpu id",
                        dest="gpu", default='1')
        parser.add_argument("--test_result", type=str, help="test_result",
                         dest="test_result", default="img/")
        args = parser.parse_args()
        test(get_models,args)