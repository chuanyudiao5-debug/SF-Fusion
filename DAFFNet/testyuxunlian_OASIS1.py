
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
from learn2reg_Network import final_uns_autocontext








def compute_label_dice(gt, pred):
    # 需要计算的标签类别，不包括背景和图像中不存在的区域
    cls_lst = [1,2,3]   # 1 脑积液  2脑灰质    3脑白质   
    dice_lst = []
    for cls in cls_lst:
        # 判断等于标签值的像素位置为True，否为Fasle，得到两个矩阵内元素为True或Fasle
        # gt = [True,True,Fasle,..., True
        #       Fasle,False,True,...,Fasle
        #       Fasle,True,True,...,Fasle]
        dice = losses.DSC(gt == cls, pred == cls)
        dice_lst.append(dice)
    return dice_lst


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


def Dice1(vol1, vol2, labels=None, nargout=1):
    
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
        return np.mean(dicem)
        # return dicem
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

model_dir = 'model/learn2reg/LUMR_uns_autocontext_wonjd_6/'

def test(model_name,args):
    
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    f_img = sitk.ReadImage("../data/OASIS1_35label/test/OAS1_0001_norm.nii.gz")
    input_fixed = sitk.GetArrayFromImage(f_img)[np.newaxis, np.newaxis, ...]
    input_fixed = torch.from_numpy(input_fixed).to(device).float()
    # input_fixed = F.pad(input_fixed,(0,0,16,16,16,16,0,0,0,0))
    
    f_seg = sitk.ReadImage(os.path.join('../data/OASIS1_35label/test', "OAS1_0001_fseg.nii.gz"))
    fixed_label = sitk.GetArrayFromImage(f_seg)[np.newaxis, np.newaxis, ...]
    fixed_label = torch.from_numpy(fixed_label).to(device).float()
    # fixed_label = F.pad(fixed_label,(0,0,16,16,16,16,0,0,0,0))
    
    test_file_lst = glob.glob(os.path.join('../data/OASIS1_35label/test/image', "*.nii.gz"))
    print("The number of test data: ", len(test_file_lst))
    model_num = len(get_models)
    sorted_models = sorted(get_models, key=lambda x: int(re.search(r'/(\d+)\.pth$', x).group(1)))
    
    for a in range(2,model_num):
        current_model = sorted_models[a]
        print('current model and i: ', current_model)
        
         # prepare model
        model = final_uns_autocontext.Net(for_train=False)
        model.load_state_dict(torch.load(current_model,map_location='cuda:1'))
        model.to(device)
        model.eval()
        
        # transfer model
        STN_img = final_uns_autocontext.SpatialTransformer_block(mode='bilinear')  
        STN_img.to(device)
        STN_img.eval()
        
        STN_label = final_uns_autocontext.SpatialTransformer_block(mode='nearest')  
        STN_label.to(device)
        STN_label.eval()
        
        Dice_result = [] 
        # csf_result = []
        # gm_result = []
        # wm_result = []
        NJD_result = []
        Runtime_result = []
        
        for file in test_file_lst:
            name = os.path.split(file)[1]
            input_moving = sitk.GetArrayFromImage(sitk.ReadImage(file))[np.newaxis, np.newaxis, ...]
            input_moving = torch.from_numpy(input_moving).to(device).float()
            
            label_file = glob.glob(os.path.join('../data/OASIS1_35label/test/35label', name[:9] + "*"))[0]
            input_label = sitk.GetArrayFromImage(sitk.ReadImage(label_file))[np.newaxis, np.newaxis, ...]
            input_label = torch.from_numpy(input_label).to(device).float()   
            
            t = time.time()
            with torch.no_grad():
                flow_1= model(input_moving,input_fixed)
            Runtime_val = time.time() - t
            
            # warped = STN_img(input_moving,flow_1)
            
            
            
            warp_seg = STN_label(input_label, flow_1)
            warp_seg = warp_seg.detach().cpu().numpy().squeeze()
            fix_seg = fixed_label.detach().cpu().numpy().squeeze()
           
            
            Dice_val = Dice(warp_seg, fix_seg)
            Dice_result.append(Dice_val)
            # csf_result.append(Dice_val[0])
            # gm_result.append(Dice_val[1])
            # wm_result.append(Dice_val[2])
            
            
            flow = flow_1.detach().cpu().permute(0, 2, 3, 4, 1).numpy()
            NJD_val = losses.Get_Ja(flow)
            NJD_result.append(NJD_val)
           
            Runtime_result.append(Runtime_val)
            
            print('name:',name)
            print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
            print('NJD: {:.3f}'.format(NJD_val))
            # print('Seg Dice: {:.3f}'.format(np.mean(Dice_mov)))
            print('Runtime: {:.3f}'.format(Runtime_val))
            
           
         
            # mov_seg_out = torch.argmax(pre_mov_seg, dim=1, keepdim=True).float()
            # fix_seg_out = torch.argmax(pre_fix_seg, dim=1, keepdim=True).float()
         
            
            # if '07' in file:  
            #     save_image(fix_seg_out, f_img, "LPBA40_pre_fixseg_arg.nii.gz")    
            #     save_image(mov_seg_out, f_img, "LPBA40_pre_movseg_arg.nii.gz")   
            #     save_image(flow_1.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "LPBA40_flow.nii.gz")
            #     save_image(pre_mov_seg.permute(0, 2, 3, 4, 1)[np.newaxis, ...],f_img,"pre_mov_seg.nii.gz")
            #     save_image(pre_fix_seg.permute(0, 2, 3, 4, 1)[np.newaxis, ...],f_img,"pre_fix_seg.nii.gz")
            #     # save_image(low_frequency_out.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "low_frequency_out.nii.gz")
            #     # save_image(low_frequency.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "low_frequency.nii.gz")
            #     # save_image(low_map, f_img, "low_map.nii.gz")
                
            #     # save_image(high_frequency_out.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "high_frequency_out.nii.gz")
            #     # save_image(high_frequency.permute(0, 2, 3, 4, 1)[np.newaxis, ...], f_img, "high_frequency.nii.gz")
            #     # save_image(high_map, f_img, "high_map.nii.gz")
                
            #     save_image(warped, f_img, "LPBA40_warped.nii.gz")
                                       
            # del flow_1
          
        b = [[current_model,np.mean(Dice_result),np.std(Dice_result),           
            np.mean(NJD_result),np.std(NJD_result)]]  
       
        write_excel_xls_append('excel/learn2reg/OASIS1_35label.xlsx',b)
        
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
        # Seg_result = np.array(Seg_result)
        # print('Average Seg Dice: {:.3f} ({:.3f})'.format(np.mean(Seg_result), np.std(Seg_result)))
        # Runtime_result = np.array(Runtime_result)
        # print('Average Runtime mean: {:.3f} ({:.3f})'.format(np.mean(Runtime_result[1:]), np.std(Runtime_result[1:])))
        
        
if __name__ == "__main__":
    
        get_models = glob.glob(model_dir + '*.pth')
        parser = argparse.ArgumentParser()
        parser.add_argument("--gpu", type=str, help="gpu id",
                        dest="gpu", default='1')
        parser.add_argument("--test_result", type=str, help="test_result",
                         dest="test_result", default="img/learn2reg/new5")
        args = parser.parse_args()
        test(get_models,args)