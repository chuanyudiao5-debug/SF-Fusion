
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
import re
from STN import SpatialTransformer
from models import VxmDense_1, VxmDense_2, VxmDense_huge
import loss_my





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
    D = D1 - D2 + D3
    a = np.minimum(D, 0)
    b = len(a.nonzero()[0]) 
    return b/(1*160*192*160)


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

model_dir = 'model/LPBA40/'

def test(model_name,args):
    
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    f_img = sitk.ReadImage("../../data/LPBA/test/S01.delineation.skullstripped.nii.gz")
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    
    f_seg = sitk.ReadImage(os.path.join('../../data/LPBA/test', "S01.delineation.skullstripped_seg.nii.gz"))
    fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
    fixed_label = torch.from_numpy(fixed_label).to(device).float()

    
    test_file_lst = glob.glob(os.path.join('../../data/LPBA/test/image1', "*.nii.gz"))
    print("The number of test data: ", len(test_file_lst))
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
    for a in range(0,model_num):
        current_model = sorted_models[a]
        print('current model and i: ', current_model)
        img_size = (160, 192, 160)
         # prepare model
        model = VxmDense_2(img_size)
        model.load_state_dict(torch.load(current_model))
        model.to(device)
        model.eval()
        
        
        # transfer model
        STN_img = SpatialTransformer(mode='bilinear')  
        STN_img.to(device)
        STN_img.eval()
        
        STN_label = SpatialTransformer(mode='nearest')  
        STN_label.to(device)
        STN_label.eval()
        
        Dice_result = [] 
        csf_result = []
        gm_result = []
        wm_result = []
        NJD_result = []
        
        
        hcsf = []
        hgm = []
        hwm = []
        Runtime_result = []
        
        for file in test_file_lst:
            name = os.path.split(file)[1]
            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()
            
            label_file = glob.glob(os.path.join('../../data/LPBA/test/label1', name[:3] + "*"))[0]
            input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()   
            
            x_in = torch.cat((input_moving,input_fixed),dim=1)
            t = time.time()
            with torch.no_grad():
                warped,flow = model(x_in)
            Runtime_val = time.time() - t
            
            warp_seg = STN_label(input_label, flow)
            # warp_seg11 = warp_seg
            # warp_seg = warp_seg.detach().cpu().numpy().squeeze()
            fix_seg = fixed_label.detach().cpu().numpy().squeeze()

            Dice_val = dice_gpu(fixed_label[0,0,...],warp_seg[0,0,...])
            
           
            Dice_result.append(Dice_val.detach().cpu().numpy().astype(np.float64))
            csf_result.append(Dice_val[0].detach().cpu().numpy().astype(np.float64))
            gm_result.append(Dice_val[1].detach().cpu().numpy().astype(np.float64))
            wm_result.append(Dice_val[2].detach().cpu().numpy().astype(np.float64))
            
            h = compute_assd(warp_seg[0,0, ...].cpu().detach().numpy(),fix_seg)
            # h = loss_my.mutil_ASSD(warp_seg[0,0, ...].cpu().detach().numpy(),fix_seg)
            hcsf.append(h[0][0])
            hgm.append(h[0][1])
            hwm.append(h[0][2])
            
            
            flow1 = flow.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = NJD(flow1)
            NJD_result.append(NJD_val)
        
            
            Runtime_result.append(Runtime_val)
            
            print('name:',name)
            print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
            print('NJD: {:.3f}'.format(NJD_val))
            print('Runtime: {:.3f}'.format(Runtime_val))
            
            
            # if '07' in file:  
            #         save_image(flow.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "LPBA40_VM_flow.nii.gz")
            #         save_image(warped, f_img, "LPBA40_VM_warped.nii.gz")       
            #         save_image(warp_seg, f_img, "LPBA40_VM_warpedlabel.nii.gz") 
            # del flow,warped  
                
        # b = [[current_model,np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
        #         np.mean(NJD_result),np.std(NJD_result)]]
        b = [[current_model,np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
                np.mean(NJD_result),np.std(NJD_result),np.mean(hcsf),np.std(hcsf),np.mean(hgm),np.std(hgm),np.mean(hwm),np.std(hwm)]]            
        
        write_excel_xls_append('excel/LPBA40_VM.xlsx',b)
        
        Dice_result = np.array(Dice_result)
        print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
        csf_result = np.array(csf_result)
        print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
        gm_result = np.array(gm_result)
        print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
        wm_result = np.array(wm_result)
        print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
        NJD_result = np.array(NJD_result)
        print('Average NJD: {:.3f} ({:.3f})'.format(np.mean(NJD_result), np.std(NJD_result)))
        Runtime_result = np.array(Runtime_result)
        print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        
        
if __name__ == "__main__":
    
        get_models = glob.glob(model_dir + '800.pth')
        parser = argparse.ArgumentParser()
        parser.add_argument("--gpu", type=str, help="gpu id",
                        dest="gpu", default='0')
        parser.add_argument("--test_result", type=str, help="test_result",
                         dest="test_result", default="img/LPBA40_VM/")
        args = parser.parse_args()
        test(get_models,args)