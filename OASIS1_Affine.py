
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
import loss_my





# def compute_label_dice(gt, pred):
#     # 需要计算的标签类别，不包括背景和图像中不存在的区域
#     cls_lst = [1,2,3]   # 1 脑积液  2脑灰质    3脑白质   
#     dice_lst = []
#     for cls in cls_lst:
#         # 判断等于标签值的像素位置为True，否为Fasle，得到两个矩阵内元素为True或Fasle
#         # gt = [True,True,Fasle,..., True
#         #       Fasle,False,True,...,Fasle
#         #       Fasle,True,True,...,Fasle]
#         dice = losses.DSC(gt == cls, pred == cls)
#         dice_lst.append(dice)
#     return dice_lst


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


def test(args):
    
    make_dirs()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
   

    
    test_file_lst = glob.glob(os.path.join('../../data/OASIS1/test/image50', "*.nii.gz"))
    test_file_lst = sorted(test_file_lst)
    print("The number of test data: ", len(test_file_lst))
    # test_seg_lst = '../../data/LPBA/test/label1/'
    
   
    
    
        
    Dice_result = [] 
    csf_result = []
    gm_result = []
    wm_result = []
    
    
    hcsf = []
    hgm = []
    hwm = []
  
    
    for file_i in test_file_lst:
        fix_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_i))[np.newaxis, np.newaxis, ...]).to(device).float()
        fix_name = os.path.split(file_i)[1]
        fix_seg_lst  = glob.glob(os.path.join('../../data/OASIS1/test/label50', fix_name[:9] + "*"))[0]
        fix_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(fix_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
        
        for file_j in test_file_lst:
            
            if file_i != file_j:
                mov_img = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(file_j))[np.newaxis, np.newaxis, ...]).to(device).float()
                mov_name = os.path.split(file_j)[1]
                mov_seg_lst = glob.glob(os.path.join('../../data/OASIS1/test/label50', mov_name[:9] + "*"))[0]
                mov_seg = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(mov_seg_lst))[np.newaxis, np.newaxis, ...]).to(device).float()
                
                
                
               
                fix_label = fix_seg.detach().cpu().numpy().squeeze()
                mov_label = mov_seg.detach().cpu().numpy().squeeze()
                
                Dice_val = Dice(mov_label, fix_label)
                Dice_result.append(Dice_val)
                csf_result.append(Dice_val[0])
                gm_result.append(Dice_val[1])
                wm_result.append(Dice_val[2])
                
                h = loss_my.mutil_ASSD(mov_label,fix_label)
                hcsf.append(h[0][0])
                hgm.append(h[0][1])
                hwm.append(h[0][2])
                
                
                print('fix:',fix_name,'mov:',mov_name)
                print('Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_val), np.std(Dice_val)))
                
                
    b = [['OASIS1-Affine',np.mean(Dice_result),np.std(Dice_result),np.mean(csf_result),np.std(csf_result),np.mean(gm_result),np.std(gm_result),np.mean(wm_result),np.std(wm_result),                    
            np.mean(hcsf),np.std(hcsf),np.mean(hgm),np.std(hgm),np.mean(hwm),np.std(hwm)]]            
    
    write_excel_xls_append('excel/Dice-Assd-Njd.xlsx',b)
    
    Dice_result = np.array(Dice_result)
    print('Average Dice: {:.3f} ({:.3f})'.format(np.mean(Dice_result), np.std(Dice_result)))
    csf_result = np.array(csf_result)
    print('csf Dice: {:.3f} ({:.3f})'.format(np.mean(csf_result), np.std(csf_result)))
    gm_result = np.array(gm_result)
    print('gm Dice: {:.3f} ({:.3f})'.format(np.mean(gm_result), np.std(gm_result)))
    wm_result = np.array(wm_result)
    print('wm Dice: {:.3f} ({:.3f})'.format(np.mean(wm_result), np.std(wm_result)))
   
    
                
      
if __name__ == "__main__":
    
        # get_models = glob.glob(model_dir + '800.pth')
        parser = argparse.ArgumentParser()
        parser.add_argument("--gpu", type=str, help="gpu id",
                        dest="gpu", default='0')
        parser.add_argument("--test_result", type=str, help="test_result",
                         dest="test_result", default="img/LPBA40_VM/")
        args = parser.parse_args()
        test(args)