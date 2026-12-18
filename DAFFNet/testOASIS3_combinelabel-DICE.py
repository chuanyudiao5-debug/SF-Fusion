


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
import Networks.final_semi_net as final_semi_net
import losses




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

model_dir = 'model/newexperiments/OASIS3_semi/'

def test(model_name,args):
    
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
   

   
    test_file_lst = glob.glob(os.path.join('../data/OASIS3/test50/newimage50', "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    print("The number of test data: ", len(test_file_lst))
    # test_seg_lst = '../../data/LPBA/test/label1/'
    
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
       
        
        for file_i in test_file_lst:
            fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
            fix_name = os.path.split(file_i)[1]
            fix_seg_lst  = glob.glob(os.path.join('../data/OASIS3/test50/combinelabel50', fix_name[:17] + "*"))[0]
            fix_label = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
            
 
            for file_j in test_file_lst:
                
                if file_i != file_j:
                    mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
                    mov_name = os.path.split(file_j)[1]
                    mov_seg_lst = glob.glob(os.path.join('../data/OASIS3/test50/combinelabel50', mov_name[:17] + "*"))[0]
                    mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
                    
                   
                    t = time.time()
                    with torch.no_grad():
                        flow_1,pre_mov,pre_fix = model(mov_img,fix_img,torch.zeros(1).to(device))
                    Runtime_val = time.time() - t
                    
                    
                    warp_label = STN_label(mov_seg, flow_1)
                    warp_seg = warp_label.detach().cpu().numpy().squeeze()
                    fix_seg = fix_label.detach().cpu().numpy().squeeze()
                    
                    Dice_val = Dice(warp_seg, fix_seg)
                    Dice_result.append(Dice_val)
                    
                    
                    print('fix:',fix_name,'mov:',mov_name)
                   
                    
            b = [[current_model],np.mean(Dice_result,axis=0)]           
            write_excel_xls_append('excel/newexperiments/combinelabel/oursemi.xlsx',b)
            print('111')
        # Dice_result = np.array(Dice_result)
        # print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
        # csf_result = np.array(csf_result)
        # print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
        # gm_result = np.array(gm_result)
        # print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
        # wm_result = np.array(wm_result)
        # print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
        # NJD_result = np.array(NJD_result)
        # print('Average NJD: {:.3f} ({:.3f})'.format(np.mean(NJD_result), np.std(NJD_result)))
        # Runtime_result = np.array(Runtime_result)
        # print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        
                   

        
      
if __name__ == "__main__":
    
        get_models = glob.glob(model_dir + '140.pth')
        parser = argparse.ArgumentParser()
        parser.add_argument("--gpu", type=str, help="gpu id",
                        dest="gpu", default='1')
        parser.add_argument("--test_result", type=str, help="test_result",
                         dest="test_result", default="img/")
        args = parser.parse_args()
        test(get_models,args)